# -*- coding: utf-8 -*-
"""
The download loop shared by every imagery source: a catalogue lists the tiles
of the zone, fetch_all gets them, `workers` at a time.

A tile is kept as the source delivers it (format, compression, bands, pixels):
moved into the tile folder under its name, with its sidecar files (world
file, .aux.xml). Only two cases are rewritten, losslessly: a tile in another
CRS than the working one, reprojected at its native resolution (bilinear)
into a lossless JPEG 2000; an uncompressed GeoTIFF, compressed with Deflate
(same pixels, a few times smaller).
A downloaded zip holding one raster is unzipped. Tiles already in the folder
are not fetched again (a stopped download resumes).
"""

import os
import shutil
import urllib.parse
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import net
from imagery import RASTER_EXT   # single definition (scripts/src/imagery.py)


@dataclass
class Tile:
    name: str               # file stem of the tile in the folder
    url: str = None         # fetched with net.save (HTTP 404: no tile there) ...
    get: object = None      # ... or get(work_dir) -> path of the raw file, None if there is none
    year: int = None        # flight year and pixel (m), when the catalogue says them
    pixel: float = None
    geom: object = None     # footprint in the working CRS (selection by the catalogue)


def url_name(url):
    """File name of a URL: the last part of its path, or, for a download script
    (.../dop20_download?file=x.tif, index.php?...&f=x.zip), the query value
    naming a raster or a zip."""
    u = urllib.parse.urlparse(url)
    name = os.path.basename(urllib.parse.unquote(u.path))
    if not name.lower().endswith(RASTER_EXT + ('.zip',)):
        name = next((os.path.basename(v) for _, v in reversed(urllib.parse.parse_qsl(u.query))
                     if v.lower().endswith(RASTER_EXT + ('.zip',))), name)
    return name


def stem(name):
    return os.path.splitext(name)[0]


def _sidecars(path):
    """Files next to path sharing its stem: world file (.tfw, .j2w), .aux.xml..."""
    d, s = os.path.split(os.path.splitext(path)[0])
    return [os.path.join(d, f) for f in os.listdir(d) if f.startswith(s + '.') and os.path.join(d, f) != path]


def extract(zf, member, folder):
    """A member of an open zip (and the members sharing its stem) into folder; path of the member."""
    s = os.path.splitext(member)[0]
    for n in zf.namelist():
        if n == member or os.path.splitext(n)[0] == s or n.startswith(member + '.'):
            dst = os.path.join(folder, os.path.basename(n.replace('\\', '/')))
            with zf.open(n) as src, open(dst + '.part', 'wb') as f:
                shutil.copyfileobj(src, f, 1 << 22)
            os.replace(dst + '.part', dst)
    return os.path.join(folder, os.path.basename(member.replace('\\', '/')))


def unzip_raster(path):
    """The raster of a downloaded zip (with its sidecars), next to it; the zip removed."""
    with zipfile.ZipFile(path) as zf:
        ras = next((n for n in zf.namelist() if n.lower().endswith(RASTER_EXT)), None)
        if ras is None:
            raise RuntimeError('{}: no raster in the archive'.format(os.path.basename(path)))
        out = extract(zf, ras, os.path.dirname(path))
    os.remove(path)
    return out


def same_crs(tile_crs, crs):
    from pyproj import CRS
    if tile_crs.to_epsg() == int(crs):
        return True
    return CRS.from_wkt(tile_crs.to_wkt()).equals(CRS.from_epsg(int(crs)), ignore_axis_order=True)


def reproject(src_path, dst, crs):
    """src_path in EPSG:crs at its native resolution (bilinear), lossless JPEG 2000."""
    import rasterio
    import rasterio.shutil
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    tmp = dst + '.part.jp2'             # one per tile: the tiles are fetched in parallel
    with rasterio.open(src_path) as src, WarpedVRT(src, crs='EPSG:{}'.format(int(crs)),
                                                   resampling=Resampling.bilinear) as vrt:
        rasterio.shutil.copy(vrt, tmp, driver='JP2OpenJPEG', QUALITY=100, REVERSIBLE='YES', YCBCR420='NO')
    os.replace(tmp, dst)
    return dst


def deflate(path):
    """An uncompressed GeoTIFF rewritten with Deflate (lossless), in place."""
    import rasterio.shutil
    tmp = path + '.deflate.tif'
    rasterio.shutil.copy(path, tmp, driver='GTiff', COMPRESS='DEFLATE', PREDICTOR=2, TILED='YES',
                         BIGTIFF='IF_SAFER', NUM_THREADS='ALL_CPUS')
    os.replace(tmp, path)
    return path


def finish(raw, out, name, crs):
    """The raw tile into out as name.<its extension>, rewritten only in another CRS or uncompressed."""
    import rasterio
    with rasterio.open(raw) as ds:
        tile_crs, plain = ds.crs, ds.driver == 'GTiff' and ds.compression is None
    if tile_crs is not None and not same_crs(tile_crs, crs):
        dst = reproject(raw, os.path.join(out, name + '.jp2'), crs)
        for f in [raw] + _sidecars(raw):
            os.remove(f)
        return dst
    if plain:
        deflate(raw)
    raw_stem = os.path.splitext(raw)[0]
    for side in _sidecars(raw):         # no CRS: the world file and the working CRS
        os.replace(side, os.path.join(out, name + side[len(raw_stem):]))
    dst = os.path.join(out, name + os.path.splitext(raw)[1].lower())
    os.replace(raw, dst)
    return dst


class PartialDownloadError(RuntimeError):
    """Some tiles failed to download. The partial download is KEPT: the caller
    marks it (.partial sidecar) and the zone can run on the available tiles.
    errors: list of (tile name, url, error text)."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__('{} of the tiles failed to download'.format(len(self.errors)))


def fetch_all(tiles, zone, workers=4):
    """Every tile of the catalogue into zone.out. A tile that fails does not abort
    the download: the partial is kept and PartialDownloadError is raised at the
    end, after a WARNING listing the failed tiles. Raises RuntimeError when the
    zone has no tile at all."""
    os.makedirs(zone.out, exist_ok=True)
    have = {stem(f): os.path.join(zone.out, f) for f in os.listdir(zone.out) if f.lower().endswith(RASTER_EXT)}
    work = zone.scratch('raw')

    errors = []

    def one(t):
        if t.name in have:
            return have[t.name]
        try:
            raw = t.get(work) if t.get else net.save(t.url, os.path.join(work, url_name(t.url)))
            if raw is None:
                return None
            if raw.lower().endswith('.zip'):
                raw = unzip_raster(raw)
            return finish(raw, zone.out, t.name, zone.crs)
        except Exception as e:
            # A failed tile must not abort the whole download: keep going; the
            # partial download is kept and reported at the end.
            errors.append((t.name, t.url or '', '{}: {}'.format(type(e).__name__, str(e)[:160])))
            return None

    n, got, flights = len(tiles), 0, Counter()
    print('{} tiles to fetch ({} already there).'.format(n, sum(t.name in have for t in tiles)), flush=True)
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        for i, (t, path) in enumerate(zip(tiles, ex.map(one, tiles)), 1):
            if path:
                got += 1
                flights[(t.year, t.pixel)] += 1
            if path and (n <= 200 or i % (n // 100) == 0):
                print('  [{}/{}] {}'.format(i, n, os.path.basename(path)), flush=True)
    known = {'{} ({} m)'.format(y, p) if p else str(y): c for (y, p), c in sorted(flights.items(), key=str) if y}
    print('{} tiles in the folder, {} failed, {} without a tile at the source{}.'.format(
        got, len(errors), n - got - len(errors),
        ', by flight year (pixel): {}'.format(known) if known else ''), flush=True)
    if errors:
        print('WARNING: {} of {} tiles FAILED to download; the partial download is kept.'.format(
            len(errors), n), flush=True)
        for name, url, err in errors[:25]:
            print('  FAILED {}: {}'.format(name, err), flush=True)
        if len(errors) > 25:
            print('  ... and {} more failed tiles'.format(len(errors) - 25), flush=True)
    if not got:
        # _work is kept: it holds the .part files of the failed tiles, which a
        # rerun adopts and resumes (net.save) instead of restarting from zero.
        raise RuntimeError('no imagery tile for the zone')
    if errors:
        raise PartialDownloadError(errors)
    # Full success only: the raw work folder (and its .part files) is garbage.
    shutil.rmtree(os.path.join(zone.out, '_work'), ignore_errors=True)
