# -*- coding: utf-8 -*-
"""
Imagery source 'arcgis-export': an orthophoto served by an ArcGIS REST
MapServer, read through its `export` operation on a regular grid of cells in
the working CRS, one JPEG per cell at the native GSD (no resampling when the
cells are aligned on the pixel grid), written as a georeferenced GeoTIFF.

First used for Wallonia (SPW orthophotos): the tiles are only downloadable as
one zip per province (13 to 41 GB, no HTTP range requests), while the
MapServer renders a 1 km, 4000 px cell in ~5 s.

spec (imagery.download): urls ({year: .../MapServer}), size_m (cell size,
default 1000; at most the service's maxImageWidth pixels), workers (cells
fetched at a time, default 4).
"""
import os
import time
import urllib.parse
import urllib.request

USER_AGENT = 'deeppvmapper'


def _get(url, timeout=300, retries=4):
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body, ctype = r.read(), r.headers.get('Content-Type', '')
            if not ctype.startswith('image/'):
                raise RuntimeError('not an image ({}): {!r}'.format(ctype, body[:200]))
            return body
        except Exception as e:
            if attempt == retries:
                raise RuntimeError('{} unavailable: {!r}'.format(url, e))
            time.sleep(2 * 2 ** attempt)


def export_url(service, crs, x, y, size_m, px):
    q = {'bbox': '{},{},{},{}'.format(x, y, x + size_m, y + size_m), 'bboxSR': crs, 'imageSR': crs,
         'size': '{},{}'.format(px, px), 'format': 'jpg', 'transparent': 'false', 'f': 'image'}
    return '{}/export?{}'.format(service.rstrip('/'), urllib.parse.urlencode(q))


def to_geotiff(jpeg, path, crs, x, y, size_m):
    """JPEG bytes of the cell (x, y, size_m) as a GeoTIFF in EPSG:crs."""
    from osgeo import gdal
    gdal.UseExceptions()
    mem = '/vsimem/{}.jpg'.format(os.path.basename(path))
    gdal.FileFromMemBuffer(mem, jpeg)
    try:
        gdal.Translate(path + '.part.tif', mem, format='GTiff', outputSRS='EPSG:{}'.format(int(crs)),
                       outputBounds=[x, y + size_m, x + size_m, y],
                       creationOptions=['COMPRESS=JPEG', 'PHOTOMETRIC=YCBCR', 'JPEG_QUALITY=90', 'TILED=YES'])
    finally:
        gdal.Unlink(mem)
    os.replace(path + '.part.tif', path)
    return path


def download(spec, crs, gsd, year, geom, output_dir):
    from concurrent.futures import ThreadPoolExecutor
    from sources import grid_cells
    urls = spec.get('urls') or {}
    service = urls.get(int(year)) or urls.get(str(year))
    if not service:
        raise RuntimeError('no MapServer for {} (imagery.download.urls: {})'.format(year, sorted(urls)))
    size = int(spec.get('size_m', 1000))
    px = int(round(size / float(gsd)))
    cells = grid_cells(geom, crs, size)
    print('{} grid cells of {} m ({} px), from {}.'.format(len(cells), size, px, service), flush=True)

    def one(cell):
        x, y = cell
        path = os.path.join(output_dir, '{}_{}_{}.tif'.format(year, x, y))
        if not os.path.isfile(path):
            to_geotiff(_get(export_url(service, crs, x, y, size, px)), path, crs, x, y, size)
        return path

    with ThreadPoolExecutor(int(spec.get('workers', 4))) as ex:
        for i, path in enumerate(ex.map(one, cells), 1):
            print('  [{}/{}] {}'.format(i, len(cells), os.path.basename(path)), flush=True)
    if not cells:
        raise RuntimeError('no grid cell in the zone')
