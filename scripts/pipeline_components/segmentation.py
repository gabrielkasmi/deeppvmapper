# -*- coding: utf-8 -*-

"""
SEGMENTATION

Runs the segmentation model on positive classification patches stored in
temp/segmentation/, converts binary masks to polygon coordinates (working CRS),
merges adjacent polygons into pseudo-arrays, and exports arrays_{dpt}_{year}.geojson.
"""

import sys
sys.path.append('../src')

import os
import glob
import json
import shutil

import numpy as np
import torch
import torch.nn as nn
import torchvision
import tqdm
from torch.utils.data import DataLoader

try:
    from osgeo import gdal
except ImportError:
    import gdal

import dataset
import tiles_processing
import data_handlers
from timing import TIMINGS
from models import weights_path


class Segmentation:

    def __init__(self, configuration, dpt):
        self.temp_dir          = configuration.get('temp_dir')
        self.configuration = configuration   # HF repo / revision of the weights
        self.outputs_dir       = configuration.get('outputs_dir')
        self.source_images_dir = configuration.get('source_images_dir')
        self.device            = configuration.get('device')
        self.batch_size        = configuration.get('seg_batch_size')
        self.threshold         = configuration.get('seg_threshold')
        self.num_gpu           = configuration.get('num_gpu', 1)
        self.model_name        = configuration.get('seg_model')
        self.amp               = bool(configuration.get('amp', True))
        self.dpt               = dpt
        self.output_tag        = configuration.get('output_tag') or dpt   # '{dpt}_{year}'
        from region import load_region
        import imagery
        self.region            = load_region(configuration)
        self.index             = imagery.make_index(configuration, self.region, dpt)

    # ------------------------------------------------------------------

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
            torch.backends.cudnn.benchmark = True   # fixed 299x299 input
        if self.num_gpu > 1:
            model = nn.DataParallel(model, device_ids=list(range(self.num_gpu)))
            model.to(device)
        return model, device

    # ------------------------------------------------------------------

    def inference(self, model, device):
        """Runs the segmentation model; returns (binary_masks, img_names)."""
        print('Segmenting positive thumbnails...')

        transforms = torchvision.transforms.Compose([
            torchvision.transforms.ToPILImage(),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std =(0.229, 0.224, 0.225),
            ),
        ])

        dataset_dir  = os.path.join(self.temp_dir, 'segmentation')
        data_source  = dataset.BDPVSegmentationNoLabels(dataset_dir, transform=transforms)
        # Thumbnails are read + converted by PIL on the CPU: spread that over
        # worker processes (bounded by the container's real CPU quota) so the
        # GPU is not waiting on a single-threaded loader. Order is preserved.
        from runtime import effective_cpu_count
        use_cuda    = device == 'cuda'
        use_amp     = self.amp and use_cuda
        num_workers = min(8, max(0, effective_cpu_count() - 1))
        loader      = DataLoader(data_source, batch_size=self.batch_size,
                                 num_workers=num_workers, pin_memory=use_cuda)
        print('Segmentation: device={}, fp16 autocast={}, loader workers={}'.format(
            device, use_amp, num_workers))

        outputs, img_names = [], []

        for images, names in tqdm.tqdm(loader):
            with torch.inference_mode(), \
                 torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                predicted   = model(images.to(device, non_blocking=use_cuda))
                # min-max + threshold in fp32 regardless of autocast
                predictions = predicted['out'].float()
                # min-max normalisation
                pmin, pmax = torch.min(predictions), torch.max(predictions)
                predictions = (predictions - pmin) / (pmax - pmin + 1e-9)
                # uint8, not int64: the masks of every positive patch of the
                # department are accumulated in RAM (8x smaller), and
                # masks_to_coordinates casts to uint8 anyway.
                binary      = (predictions >= self.threshold).to(torch.uint8).squeeze(1)
                outputs.append(binary.detach().cpu().numpy())
                img_names.append(names)

        # default_collate returns the names of a batch as a list (torch 2.x)
        # or a tuple (older): flatten either
        img_names = [n for names in img_names for n in names]
        return np.concatenate(outputs), img_names

    # ------------------------------------------------------------------

    def convert_to_coordinates(self, outputs, img_names):
        """Converts binary masks to polygon dicts (working CRS) sorted by tile."""
        with TIMINGS.stage('segmentation/masks_to_coordinates'):
            polygons = tiles_processing.masks_to_coordinates(
                outputs, img_names, os.path.join(self.temp_dir, 'segmentation')
            )
        with TIMINGS.stage('segmentation/sort_polygons'):
            coordinates = tiles_processing.sort_polygons(polygons, self.index)

        # Append to existing raw_segmentation_results.json
        raw_path = os.path.join(self.temp_dir, 'raw_segmentation_results.json')
        if not os.path.isfile(raw_path):
            with open(raw_path, 'w') as f:
                json.dump(coordinates, f, indent=2)
        else:
            existing = json.load(open(raw_path))
            existing.update(coordinates)
            with open(raw_path, 'w') as f:
                json.dump(existing, f, indent=2)

        return coordinates

    # ------------------------------------------------------------------

    def generate_pseudo_arrays(self, coordinates):
        """
        Merges adjacent detection polygons (within a tile, then across tile
        borders) and exports arrays_{dpt}_{year}.geojson.
        """
        print('Merging detection polygons...')
        merged = {}
        known = set(self.index.names())

        for tile in tqdm.tqdm(coordinates):
            merged[tile] = {}
            if tile not in known:
                continue
            merged_polys = data_handlers.aggregate_polygons(
                list(coordinates[tile].values()), self.index.grid(tile)
            )
            for idx, poly in enumerate(merged_polys):
                merged[tile][idx] = poly

        merged, n_merged = data_handlers.merge_across_tiles(merged)
        print('Polygons merged across tile borders: {}.'.format(n_merged))
        merged = self.clip_to_zone(merged)
        data_handlers.export_to_geojson(merged, self.output_tag, self.outputs_dir, self.region.crs)

    # ------------------------------------------------------------------

    def clip_to_zone(self, merged):
        """
        Keeps the polygons whose representative point lies in the zone polygon
        (no buffer). The imagery of a zone is downloaded with a margin and whole
        tiles, so without this a border zone (Geneva) would export detections
        of the neighbouring country, where its reference layers have no data.
        No-op when the region has no zone polygons (France: the BD ORTHO is
        cut by département) or the zone is not one of them (bbox run).
        """
        try:
            zone = self.region.zone_geometry(self.dpt)
        except ValueError:
            return merged
        import shapely, shapely.ops, shapely.prepared
        from pyproj import Transformer
        tr = Transformer.from_crs(4326, self.region.crs, always_xy=True)
        zone = shapely.prepared.prep(shapely.ops.transform(tr.transform, zone))
        kept, dropped = {}, 0
        for tile, polys in merged.items():
            kept[tile] = {}
            for idx, poly in polys.items():
                coords = poly.get('LAMB93') or []
                inside = len(coords) >= 3 and zone.contains(
                    shapely.Polygon(coords).buffer(0).representative_point())
                if inside:
                    kept[tile][len(kept[tile])] = poly
                else:
                    dropped += 1
        print('Polygons outside zone {}: {} dropped.'.format(self.dpt, dropped))
        return kept

    def run(self):
        # No positive patch left: either a resumed run whose segmentation already
        # finished (the patches are deleted at the end of it, the arrays file is
        # there) or a zone without any positive patch.
        seg_dir = os.path.join(self.temp_dir, 'segmentation')
        if not os.path.isdir(seg_dir) or not os.listdir(seg_dir):
            arrays = os.path.join(self.outputs_dir, 'arrays_{}.geojson'.format(self.output_tag))
            if os.path.isfile(arrays):
                print('No positive patch left: segmentation already done, reusing {}.'.format(arrays))
            else:
                print('No positive patch: writing an empty {}.'.format(arrays))
                data_handlers.export_to_geojson({}, self.output_tag, self.outputs_dir, self.region.crs)
            return
        with TIMINGS.stage('segmentation/model_load'):
            model, device = self.initialization()
        with TIMINGS.stage('segmentation/inference'):
            outputs, img_names = self.inference(model, device)
        coordinates = self.convert_to_coordinates(outputs, img_names)
        with TIMINGS.stage('segmentation/pseudo_arrays_and_export'):
            self.generate_pseudo_arrays(coordinates)
        # Clean up positive patches — no longer needed after segmentation
        shutil.rmtree(os.path.join(self.temp_dir, 'segmentation'))
