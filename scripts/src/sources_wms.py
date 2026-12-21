# -*- coding: utf-8 -*-
"""
Imagery source 'wms': GeoTIFF tiles cut from an OGC WMS (GetMap, image/tiff)
on a regular grid of the working CRS, for countries whose open orthophoto is
served by a WMS but not as downloadable tiles (Spain: the PNOA mosaic of the
IGN; the CNIG distributes the sheets as ECW only).

The mosaic mixes flights of several resolutions (PNOA: 25 cm, 15 cm in
part): when the profile names a footprint layer (native: layer, field,
date), each cell is asked at the resolution of the flight under its centre
(WMS GetFeatureInfo), else (or when it does not answer) at spec gsd,
printed as date None. Tiles are rewritten as deflate
GeoTIFFs. The year of the run is a label: the mosaic holds the newest flight
of each area; the flight dates used are printed.

spec (imagery.download): url, layer, size_m (cell, metres: size_m / gsd must
stay under the WMS MaxWidth), gsd, native {layer, field, date}, workers.
"""
import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from sources import _download_stream, _get, grid_cells


def _query(url, params):
    return url + ('&' if '?' in url else '?') + urllib.parse.urlencode(params)


def _retry(fn, url, retries=5):
    """fn(url), retried with backoff. The IGN front caches error answers (HTTP 502)
    per URL: a retry adds a parameter the WMS ignores (try=n) to get past it."""
    for attempt in range(retries + 1):
        try:
            return fn(url if not attempt else '{}&try={}'.format(url, attempt))
        except RuntimeError:
            if attempt == retries:
                raise
            time.sleep(2 * 2 ** attempt)


def native(spec, crs, x, y):
    """(resolution m, date) of the flight at (x, y) from the footprint layer, (None, None) if unknown."""
    n = spec.get('native') or {}
    if not n:
        return None, None
    p = {'SERVICE': 'WMS', 'VERSION': '1.3.0', 'REQUEST': 'GetFeatureInfo', 'LAYERS': n['layer'],
         'QUERY_LAYERS': n['layer'], 'STYLES': '', 'CRS': 'EPSG:{}'.format(crs),
         'BBOX': '{},{},{},{}'.format(x - 50, y - 50, x + 50, y + 50), 'WIDTH': 100, 'HEIGHT': 100,
         'I': 50, 'J': 50, 'INFO_FORMAT': 'text/plain'}
    try:
        _, body = _retry(lambda u: _get(u, retries=0), _query(spec['url'], p), retries=3)
    except RuntimeError:     # the footprint layer down: spec gsd
        return None, None
    return parse_info(body.decode('utf-8', 'replace'), n.get('field'), n.get('date'))


def parse_info(text, field, date=None):
    """(float field, date) from a MapServer text/plain GetFeatureInfo answer."""
    def val(k):
        m = re.search(r"\b{}\s*=\s*'([^']*)'".format(re.escape(k)), text) if k else None
        return m.group(1) if m else None
    r = val(field)
    return (float(r) if r else None), val(date)


def _cell(spec, crs, x, y, size, output_dir):
    import rasterio
    path = os.path.join(output_dir, '{}_{}.tif'.format(x, y))
    if os.path.isfile(path):
        return None
    res, date = native(spec, crs, x + size / 2, y + size / 2)
    res = res or float(spec['gsd'])
    px = int(round(size / res))
    p = {'SERVICE': 'WMS', 'VERSION': '1.3.0', 'REQUEST': 'GetMap', 'LAYERS': spec['layer'], 'STYLES': '',
         'CRS': 'EPSG:{}'.format(crs), 'BBOX': '{},{},{},{}'.format(x, y, x + size, y + size),
         'WIDTH': px, 'HEIGHT': px, 'FORMAT': 'image/tiff'}
    raw = path + '.wms'
    if not _retry(lambda u: _download_stream(u, raw, retries=0), _query(spec['url'], p)):
        return None
    with rasterio.open(raw) as src:
        if src.crs is None or src.crs.to_epsg() != int(crs):
            raise RuntimeError('{}: not a GeoTIFF in EPSG:{} (WMS answer: {})'.format(path, crs, src.crs))
        prof = dict(src.profile, driver='GTiff', compress='deflate', predictor=2, tiled=True,
                    blockxsize=512, blockysize=512)
        with rasterio.open(path + '.part', 'w', **prof) as dst:
            dst.write(src.read())
    os.replace(path + '.part', path)
    os.remove(raw)
    return res, date


def download(spec, crs, year, geom, output_dir):
    size = int(spec.get('size_m', 600))
    cells = grid_cells(geom, crs, size)
    print('{} grid cells of {} m.'.format(len(cells), size), flush=True)
    flights = {}
    with ThreadPoolExecutor(int(spec.get('workers', 4))) as ex:
        futures = [ex.submit(_cell, spec, crs, x, y, size, output_dir) for x, y in cells]
        for i, f in enumerate(futures, 1):
            got = f.result()
            if got:
                flights[got] = flights.get(got, 0) + 1
            if i % 50 == 0 or i == len(cells):
                print('  [{}/{}] tiles'.format(i, len(cells)), flush=True)
    print('Tiles by (resolution m, flight date): {}'.format(dict(sorted(flights.items(), key=str))), flush=True)
    if not any(f.endswith('.tif') for f in os.listdir(output_dir)):
        raise RuntimeError('no tile from {}'.format(spec['url']))
