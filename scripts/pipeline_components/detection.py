# -*- coding: utf-8 -*-

"""
DETECTION

In-memory classification pipeline.

For each tile in the batch:
  1. Decode the full JP2 into a (3, H, W) uint8 array
  2. Build an InMemoryTileDataset and classify all patches in batches
  3. Save only positive patches as GeoTIFFs directly to temp/segmentation/
  4. Record results in raw_detection_results.json

JP2 decoding (config `decoder`):
  'gpu'  nvJPEG2000 through NVIDIA nvImageCodec: ~2-4 s per 25,000 x 25,000
         tile on the GPU, vs ~6 min of CPU per tile with OpenJPEG (measured on
         BD ORTHO 2023, pixels identical to GDAL within +-1 on 0.002% of them).
         The next tile is decoded in a background thread while the current
         one is classified. A tile whose GPU decode fails falls back to GDAL.
  'cpu'  GDAL/OpenJPEG in a pool of processes (one per ~2 CPUs), each writing
         an uncompressed GeoTIFF cache that the main process reads back.
  'auto' (default) 'gpu' when CUDA and nvImageCodec are available, else 'cpu'.
"""

import os
import json
import time
import shutil
import multiprocessing
import concurrent.futures
import numpy as np
import torch
import tqdm
import torchvision
from collections import deque
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from torch.nn import functional as F

from models import weights_path

try:
    from osgeo import gdal
except ImportError:
    import gdal


def _init_decode_worker():
    """
    Runs once per worker process when the decode pool starts.

    A single GDAL/OpenJPEG decode call only ever drives ~1.5-2 CPU cores for
    this JP2 profile, regardless of how many cores are available or how
    OPJ_NUM_THREADS / GDAL_NUM_THREADS are set (confirmed via mpstat: one
    thread pegged at ~97-98%, a second one partially loaded, everything else
    idle -- seen identically on a 48-core box and inside a 6-vCPU container).
    So instead of one decode trying and failing to spread across all cores,
    several decodes run concurrently as separate OS processes -- each capped
    to 1 internal thread here so N processes don't oversubscribe the CPU quota
    by each also trying to spawn their own internal thread pool.
    """
    os.environ['OPJ_NUM_THREADS']  = '1'
    os.environ['GDAL_NUM_THREADS'] = '1'


def _decode_tile_to_disk(jp2_path, out_path, bands=(1, 2, 3)):
    """
    Decodes one tile (JP2, GeoTIFF..., native GSD, see imagery.read_tile)
    and writes it back out as an uncompressed GeoTIFF.

    Runs in a separate OS process (see _init_decode_worker for why). Returns
    the cache file path rather than the decoded array: shipping a ~2GB array
    back through process IPC (pickling) would eat a meaningful chunk of the
    gain, whereas the path + small metadata is essentially free to pickle.
    """
    from imagery import read_tile
    t0 = time.perf_counter()
    tile_arr, geotransform, width, height = read_tile(jp2_path, bands)   # the expensive part
    decode_s = time.perf_counter() - t0

    t1     = time.perf_counter()
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(out_path, width, height, 3, gdal.GDT_Byte)
    out_ds.SetGeoTransform(geotransform)
    for b in range(3):
        out_ds.GetRasterBand(b + 1).WriteArray(tile_arr[b])
    out_ds.FlushCache()
    out_ds = None
    write_s = time.perf_counter() - t1

    return out_path, geotransform, width, height, decode_s, write_s


def gpu_decoder_available():
    """nvImageCodec importable and CUDA usable."""
    try:
        from nvidia import nvimgcodec  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available()


def _tile_header(jp2_path):
    """Geotransform and size from the JP2 header (no pixel decode)."""
    ds = gdal.Open(jp2_path)
    gt, w, h = ds.GetGeoTransform(), ds.RasterXSize, ds.RasterYSize
    ds = None
    return gt, w, h


def _as_chw(arr):
    """(H, W[, C]) uint8 -> (3, H, W) view (no copy for RGB input)."""
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr[..., :3].transpose(2, 0, 1)


def _decode_tile_gpu(jp2_path):
    """
    Decodes one JP2 tile with nvJPEG2000 (nvImageCodec) and copies it to host
    memory. A new Decoder per tile: measured faster than reusing one (2.3 s vs
    3.7 s per tile). Returns ((3, H, W) uint8 view, geotransform, w, h, decode_s).
    """
    from nvidia import nvimgcodec
    t0 = time.perf_counter()
    geotransform, width, height = _tile_header(jp2_path)
    img = nvimgcodec.Decoder().read(jp2_path)
    arr = np.asarray(img.cpu())          # waits for the GPU decode, (H, W, C)
    del img
    if arr.shape[0] != height or arr.shape[1] != width:
        raise RuntimeError('GPU decode returned {} for a {}x{} tile'.format(arr.shape, width, height))
    return _as_chw(arr), geotransform, width, height, time.perf_counter() - t0


def _decode_tile_gdal(jp2_path, bands=(1, 2, 3)):
    """In-process GDAL decode (fallback of the GPU path)."""
    from imagery import read_tile
    t0 = time.perf_counter()
    arr, geotransform, width, height = read_tile(jp2_path, bands)
    return arr, geotransform, width, height, time.perf_counter() - t0


def gpu_decodable(path, bands):
    """
    nvImageCodec decodes JP2 (nvJPEG2000) and JPEG-compressed GeoTIFF (nvTIFF +
    nvJPEG), RGB in bands 1-3: anything else (Deflate or uncompressed GeoTIFF,
    other bands) goes through GDAL. JPEG decoders differ by about one grey
    level (colour conversion, chroma upsampling), as allowed by the standard.
    """
    if list(bands) != [1, 2, 3]:
        return False
    if path.lower().endswith('.jp2'):
        return True
    if path.lower().endswith(('.tif', '.tiff')):
        import rasterio
        with rasterio.open(path) as ds:
            return ds.count == 3 and ds.compression is not None and ds.compression.name == 'jpeg'
    return False


def gpu_readable(path):
    """nvImageCodec parses the JP2 header (not so the NRW RGBI JP2: 4 components declared greyscale)."""
    try:
        from nvidia import nvimgcodec
        return nvimgcodec.CodeStream(path).width > 0      # lazy: the header is parsed here
    except Exception:
        return False


def _prepare_batch(dataset, idx_batch, pin_memory=False):
    """
    Builds one classification batch (stacked uint8 tensor + names + original
    indices). Float conversion and normalization happen later, on the device.

    Runs in a background thread so batch b+1's slicing work (pure CPU/numpy)
    overlaps with the GPU forward pass on batch b, instead of happening
    strictly before it (see Detection.run). pin_memory lets the host->GPU copy
    run asynchronously (non_blocking=True).
    """
    images, names, indices = [], [], []
    for idx in idx_batch:
        image, name, orig_idx = dataset[idx]
        images.append(image)
        names.append(name)
        indices.append(orig_idx)
    batch = torch.stack(images)
    if pin_memory:
        batch = batch.pin_memory()
    return batch, names, indices


def _build_patch_meta(width, height, patch_size):
    """Returns list of (xOffset, yOffset, xNN, yNN) for every patch in the tile."""
    x_shifts = int(width  / patch_size) + 1
    y_shifts = int(height / patch_size) + 1
    x_max    = width  - patch_size / 2
    y_max    = height - patch_size / 2

    meta = []
    row  = -1
    for i in range(x_shifts * y_shifts):
        if i % x_shifts == 0:
            row += 1
        xNN = min(patch_size / 2 + patch_size * (i % x_shifts), x_max)
        yNN = min(patch_size / 2 + patch_size * row, y_max)
        meta.append((int(xNN - patch_size / 2), int(yNN - patch_size / 2), xNN, yNN))
    return meta


class Detection:
    """In-memory tile classification."""

    def __init__(self, configuration):
        self.temp_dir       = configuration.get('temp_dir')
        self.configuration = configuration   # HF repo / revision of the weights
        self.device         = configuration.get('device')
        self.batch_size     = configuration.get('cls_batch_size')
        self.threshold      = configuration.get('cls_threshold')
        self.patch_size     = configuration.get('patch_size')
        self.model_name     = configuration.get('cls_model')
        # imagery contract of the region: RGB bands (imagery.py); tiles are
        # read at their native GSD, whatever the GSD the models were trained at
        from region import load_region
        region              = load_region(configuration)
        self.bands          = region.bands
        self.crs            = region.crs
        # Number of JP2 tiles decoded concurrently (separate processes, see
        # _init_decode_worker). Size this to roughly match the CPU quota you
        # actually have, not the core count of the underlying host -- on a
        # 6 vCPU container where one decode drives ~1.5-2 cores, 3 concurrent
        # decodes is the sweet spot, not 8-16.
        # 'auto' (default) resolves from the container's real CPU quota, see
        # runtime.resolve_decode_workers.
        from runtime import resolve_decode_workers
        self.decode_workers = resolve_decode_workers(configuration.get('decode_workers', 'auto'))
        # amp: fp16 autocast on CUDA (convolutions in fp16, softmax kept in
        # fp32 by autocast). Set amp: False in config.yml to reproduce the
        # historical fp32 numbers exactly.
        self.amp = bool(configuration.get('amp', True))
        # Gap (seconds) between the n_workers initial decode submissions.
        # Without this, all n_workers start at t=0, finish together (same
        # duration each), and -- because each consumed result is replaced
        # immediately -- stay locked in step for the whole run: one big
        # decode_wait every n_workers tiles instead of a small one on every
        # tile (confirmed in production logs: wait=59.5s then 0.0s x3, repeat).
        # Staggering the initial submissions ~evenly across one decode's
        # duration breaks that lockstep so completions arrive one at a time.
        # Default of 35s approximates decode_time / decode_workers from
        # observed runs (~113s / 3) -- if logs still show big bursty waits,
        # nudge this up towards that ratio; if tiles are slower to start for
        # no benefit, nudge it down.
        self.decode_stagger_s = configuration.get('decode_stagger_s', 35)
        # JP2 decoder: 'auto' | 'gpu' | 'cpu' (see module docstring)
        self.decoder = str(configuration.get('decoder', 'auto') or 'auto').lower()
        if self.decoder not in ('auto', 'gpu', 'cpu'):
            raise ValueError("decoder must be 'auto', 'gpu' or 'cpu', got {!r}".format(self.decoder))

    def initialization(self):
        from runtime import select_device
        device = select_device(self.device)
        model  = torch.load(
            weights_path(self.configuration, self.model_name),   # Hugging Face Hub
            map_location='cpu',      # load on CPU first to avoid CUDA/MPS mismatch
            weights_only=False,
        )
        model.to(device)
        model.eval()
        if device == 'cuda':
            # Fixed 299x299 input: let cuDNN benchmark and keep the fastest
            # convolution algorithms once, instead of heuristics every call.
            torch.backends.cudnn.benchmark = True
            # NHWC layout: what tensor cores want for fp16 convolutions.
            model = model.to(memory_format=torch.channels_last)
        return model, device

    def _resolve_decoder(self, device, first=None):
        available = device == 'cuda' and gpu_decoder_available()
        if self.decoder == 'gpu' and not available:
            raise RuntimeError("decoder: 'gpu' but nvImageCodec / CUDA is not available "
                               "(pip install 'nvidia-nvimgcodec-cu12[all]', or decoder: 'cpu')")
        if self.decoder == 'cpu' or not available:
            return 'cpu'
        if self.decoder != 'gpu' and first and gpu_decodable(first, self.bands) and not gpu_readable(first):
            # otherwise each tile would fall back to one in-process GDAL decode at a time
            print('nvImageCodec cannot read {}: CPU decode pool for the zone'.format(os.path.basename(first)))
            return 'cpu'
        return 'gpu'

    # ------------------------------------------------------------------
    # Tile sources: yield (tile_name, tile_arr (3,H,W) uint8, geotransform,
    # width, height, per-tile timing dict), in tile order.

    def _tiles_gpu(self, tile_names, jp2_paths):
        """GPU decode, one tile ahead in a background thread."""
        n = len(jp2_paths)

        def decode(path):
            if not gpu_decodable(path, self.bands):
                return _decode_tile_gdal(path, self.bands) + ('gdal',)
            try:
                return _decode_tile_gpu(path) + ('gpu',)
            except Exception as e:
                # a CUDA fault (illegal address...) would also break the model:
                # only recoverable decode errors land here in practice
                print('  [decoder] GPU decode failed for {} ({}), GDAL fallback'.format(
                    os.path.basename(path), e), flush=True)
                return _decode_tile_gdal(path, self.bands) + ('gdal-fallback',)

        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(decode, jp2_paths[0]) if n else None
            for i, name in enumerate(tile_names):
                t0 = time.perf_counter()
                arr, gt, w, h, decode_s, backend = fut.result()
                wait_s = time.perf_counter() - t0
                if i + 1 < n:
                    fut = ex.submit(decode, jp2_paths[i + 1])
                yield name, arr, gt, w, h, {'decoder': backend, 'decode_wait_s': wait_s,
                                            'worker_decode_s': decode_s}
                del arr

    def _tiles_cpu(self, tile_names, jp2_paths, cache_dir):
        """
        GDAL/OpenJPEG decode pool (processes), lookahead window of n_workers
        tiles. The n_workers initial submissions are staggered by
        decode_stagger_s (so the workers do not finish in lockstep), without
        blocking: the scheduled submissions are made while waiting for the
        first results, instead of sleeping before processing anything.
        """
        n         = len(jp2_paths)
        n_workers = max(1, min(self.decode_workers, n)) if n else 1
        # mp_context='spawn' (not the Linux default 'fork'): the model is
        # already on CUDA, and forking a process with an initialized CUDA
        # context is a known source of crashes/hangs.
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_decode_worker,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            pending, next_idx = deque(), 0
            start   = time.perf_counter()
            planned = [start + k * self.decode_stagger_s for k in range(n_workers)]

            def submit():
                nonlocal next_idx
                if next_idx < n:
                    cache_path = os.path.join(cache_dir, '{}.tif'.format(tile_names[next_idx]))
                    pending.append(pool.submit(_decode_tile_to_disk, jp2_paths[next_idx], cache_path,
                                               self.bands))
                    next_idx += 1

            def pump():
                while planned and time.perf_counter() >= planned[0]:
                    planned.pop(0)
                    submit()

            pump()
            for name in tile_names:
                t0 = time.perf_counter()
                if not pending:          # planned submission not due yet
                    planned.pop(0)
                    submit()
                fut = pending.popleft()
                while True:
                    try:
                        res = fut.result(timeout=1.0)
                        break
                    except concurrent.futures.TimeoutError:
                        pump()
                wait_s = time.perf_counter() - t0
                cache_path, gt, w, h, decode_s, write_s = res
                # keep n_workers tiles in flight or planned: the consumed slot
                # is refilled now, the staggered ones keep their schedule
                pump()
                if len(pending) + len(planned) < n_workers:
                    submit()
                t_read = time.perf_counter()
                ds  = gdal.Open(cache_path)
                arr = ds.ReadAsArray()
                ds  = None
                os.remove(cache_path)    # keep disk usage bounded to the window
                yield name, arr, gt, w, h, {
                    'decoder': 'cpu', 'decode_wait_s': wait_s, 'worker_decode_s': decode_s,
                    'worker_write_s': write_s, 'cache_read_s': time.perf_counter() - t_read}
                del arr

    # ------------------------------------------------------------------

    def run(self, tile_paths):
        """
        tile_paths : {tile_name: raster path} from PreProcessing.run()
        """
        from timing import TIMINGS
        with TIMINGS.stage('classification/model_load'):
            model, device = self.initialization()

        # Import here to stay consistent with sys.path setup in main.py
        from dataset       import InMemoryTileDataset
        from tiles_processing import save_geotiff

        seg_dir  = os.path.join(self.temp_dir, 'segmentation')
        os.makedirs(seg_dir, exist_ok=True)

        # Rolling cache of the CPU decoder (bounded to decode_workers files of
        # ~2 GB, each removed as soon as it is consumed); unused by the GPU decoder.
        cache_dir = os.path.join(self.temp_dir, 'tile_cache')
        shutil.rmtree(cache_dir, ignore_errors=True)
        os.makedirs(cache_dir, exist_ok=True)

        # ImageNet normalization applied on the device to the uint8 batch:
        # (x/255 - mean) / std  ==  (x - 255*mean) / (255*std)
        mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1) * 255.
        std  = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1) * 255.
        use_cuda = device == 'cuda'
        use_amp  = self.amp and use_cuda
        decoder  = self._resolve_decoder(device, next(iter(tile_paths.values()), None))
        print('Classification: device={}, fp16 autocast={}, decoder={}{}'.format(
            device, use_amp, decoder,
            ', decode_workers={}'.format(self.decode_workers) if decoder == 'cpu' else ''))

        model_outputs = {}
        print('Starting classification. {} tiles to process.'.format(len(tile_paths)))

        tile_names = list(tile_paths.keys())
        jp2_paths  = list(tile_paths.values())
        source = (self._tiles_gpu(tile_names, jp2_paths) if decoder == 'gpu'
                  else self._tiles_cpu(tile_names, jp2_paths, cache_dir))

        with ThreadPoolExecutor(max_workers=1) as batch_executor:
            for tile_name, tile_arr, geotransform, width, height, tstats in source:
                print('Processing tile {}...'.format(tile_name))

                patch_meta = _build_patch_meta(width, height, self.patch_size)
                dataset    = InMemoryTileDataset(
                    tile_arr, patch_meta, self.patch_size, geotransform, transform=None
                )

                n_patches      = len(dataset)
                batch_idx_list = [
                    list(range(b, min(b + self.batch_size, n_patches)))
                    for b in range(0, n_patches, self.batch_size)
                ]

                model_outputs[tile_name] = []

                # Prefetch: while the GPU classifies batch b, a background thread
                # slices batch b+1 (uint8) from tile_arr, so CPU prep overlaps
                # with GPU compute instead of happening strictly before it.
                pending_batch = (
                    batch_executor.submit(_prepare_batch, dataset, batch_idx_list[0], use_cuda)
                    if batch_idx_list else None
                )

                t1 = time.perf_counter()
                save_s = 0.0
                for b, idx_batch in enumerate(tqdm.tqdm(batch_idx_list, desc=tile_name)):
                    inputs, patch_names, indices = pending_batch.result()

                    if b + 1 < len(batch_idx_list):
                        pending_batch = batch_executor.submit(
                            _prepare_batch, dataset, batch_idx_list[b + 1], use_cuda
                        )

                    with torch.inference_mode(), \
                         torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                        inputs  = inputs.to(device, non_blocking=use_cuda).float()
                        inputs  = (inputs - mean) / std
                        if use_cuda:
                            inputs = inputs.contiguous(memory_format=torch.channels_last)
                        probs   = F.softmax(model(inputs).float(), dim=1)[:, 1]
                        # Single GPU->CPU sync for the whole batch, instead of one
                        # sync per positive patch.
                        pos_idx = torch.where(probs >= self.threshold)[0].cpu().tolist()

                    for j in pos_idx:
                        name     = patch_names[j]
                        orig_idx = indices[j]
                        xOffset, yOffset, xNN, yNN = patch_meta[orig_idx]

                        patch = tile_arr[:, yOffset:yOffset + self.patch_size,
                                          xOffset:xOffset + self.patch_size].copy()
                        # Pad if at tile boundary
                        ph = self.patch_size - patch.shape[1]
                        pw = self.patch_size - patch.shape[2]
                        if ph > 0 or pw > 0:
                            patch = np.pad(patch, [(0, 0), (0, ph), (0, pw)])

                        t_save = time.perf_counter()
                        save_geotiff(
                            patch[0], patch[1], patch[2],
                            xNN, yNN, self.patch_size, geotransform,
                            os.path.join(seg_dir, name), epsg=self.crs,
                        )
                        save_s += time.perf_counter() - t_save
                        model_outputs[tile_name].append(name)

                classify_s = time.perf_counter() - t1
                print('  decoder={}, decode={:.1f}s, decode_wait={:.1f}s, classify={:.1f}s'.format(
                    tstats['decoder'], tstats['worker_decode_s'], tstats['decode_wait_s'], classify_s))
                # Per-tile profile. worker_decode_s = pure decode time of the
                # tile (GPU incl. copy to host, or inside the CPU decode
                # process); decode_wait_s = the part of it NOT hidden behind
                # the classification of the previous tile.
                record = {'tile': tile_name}
                record.update({k: (round(v, 2) if isinstance(v, float) else v) for k, v in tstats.items()})
                record.update({
                    'classify_s'      : round(classify_s, 2),
                    'save_positives_s': round(save_s, 2),
                    'n_patches'       : n_patches,
                    'n_positives'     : len(model_outputs[tile_name]),
                })
                TIMINGS.tile(record)

                # Saved after every tile (not once per run): a crash only
                # loses the tile in progress, see TilesTracker.sync().
                self._save_results({tile_name: model_outputs[tile_name]})

                del tile_arr, dataset   # free memory before next tile

        shutil.rmtree(cache_dir, ignore_errors=True)
        print('Classification complete.')

    def _save_results(self, model_outputs):
        raw_path = os.path.join(self.temp_dir, 'raw_detection_results.json')
        if not os.path.isfile(raw_path):
            with open(raw_path, 'w') as f:
                json.dump(model_outputs, f, indent=2)
        else:
            existing = json.load(open(raw_path))
            existing.update(model_outputs)
            with open(raw_path, 'w') as f:
                json.dump(existing, f, indent=2)
