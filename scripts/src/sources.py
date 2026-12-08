# -*- coding: utf-8 -*-

"""
Imagery sources: download the orthophoto tiles of a zone to a local folder
(the pipeline always runs on local tiles), as set by imagery.download in the
region profile.

  ign-bdortho  IGN BD ORTHO archive of a department (sources_ign.py)
  stac         any STAC API serving the tiles as downloadable assets (COG /
               GeoTIFF / JP2), e.g. swisstopo SWISSIMAGE: stac_url,
               collection, asset_regex (which asset of an item), the zone's
               bbox (lon/lat) and the year (item datetime)
  wms          any WMS GetMap (most national geoportals serve their
               orthophotos this way, often JPEG only): url, layer ('{year}'
               substituted), format, tile_px; the zone's bbox is cut into
               tiles of tile_px pixels at the region GSD, requested in the
               working CRS and written as georeferenced GeoTIFFs
  none         tiles already in source_images_dir

Every source writes to the same layout, read by imagery.RasterFolderIndex
(or IGNDallesIndex for the BD ORTHO).
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request

USER_AGENT = 'deeppvmapper'


def _get(url, timeout=120, retries=3):
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.headers.get('Content-Type', ''), r.read()
        except Exception as e:
            if attempt == retries:
                raise RuntimeError('{} unavailable: {!r}'.format(url, e))
            time.sleep(2 * 2 ** attempt)


def _download(url, path):
    if os.path.isfile(path):
        return path
    _, body = _get(url)
    tmp = path + '.part'
    with open(tmp, 'wb') as f:
        f.write(body)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# STAC
# ---------------------------------------------------------------------------

def stac_items(stac_url, collection, bbox, year=None, limit=100):
    """Items of a collection intersecting bbox (lon/lat), optionally of one year."""
    q = {'bbox': ','.join(str(v) for v in bbox), 'limit': limit}
    if year:
        q['datetime'] = '{0}-01-01T00:00:00Z/{0}-12-31T23:59:59Z'.format(year)
    url = '{}/collections/{}/items?{}'.format(stac_url.rstrip('/'), collection, urllib.parse.urlencode(q))
    items = []
    while url:
        _, body = _get(url)
        page = json.loads(body)
        items += page.get('features', [])
        url = next((l['href'] for l in page.get('links', []) if l.get('rel') == 'next'), None)
    return items


def download_stac(spec, bbox, year, output_dir):
    rx = re.compile(spec.get('asset_regex') or r'\.tif$')
    items = stac_items(spec['stac_url'], spec['collection'], bbox, year)
    if not items:
        raise RuntimeError('no STAC item of {} for {} in {}'.format(spec['collection'], bbox, year))
    hrefs = sorted({a['href'] for it in items for k, a in it.get('assets', {}).items() if rx.search(k)})
    print('{} items, {} assets to download.'.format(len(items), len(hrefs)), flush=True)
    for i, h in enumerate(hrefs, 1):
        print('  [{}/{}] {}'.format(i, len(hrefs), os.path.basename(h)), flush=True)
        _download(h, os.path.join(output_dir, os.path.basename(urllib.parse.urlparse(h).path)))


# ---------------------------------------------------------------------------
# WMS
# ---------------------------------------------------------------------------

def wms_grid(bbox_xy, gsd, tile_px):
    """Tiles (minx, miny, maxx, maxy) of tile_px x tile_px pixels at gsd covering bbox_xy, snapped."""
    size = gsd * tile_px
    minx, miny, maxx, maxy = bbox_xy
    x0, y0 = (minx // size) * size, (miny // size) * size
    out, y = [], y0
    while y < maxy:
        x = x0
        while x < maxx:
            out.append((x, y, x + size, y + size))
            x += size
        y += size
    return out


def download_wms(spec, bbox, year, output_dir, crs, gsd):
    from osgeo import gdal, osr
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    tile_px = int(spec.get('tile_px', 4000))
    tiles = wms_grid((min(xs), min(ys), max(xs), max(ys)), gsd, tile_px)
    layer = str(spec['layer']).format(year=year)
    fmt = spec.get('format', 'image/jpeg')
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(int(crs))
    print('{} WMS tiles of {} px at {} m ({}).'.format(len(tiles), tile_px, gsd, layer), flush=True)
    for i, (x0, y0, x1, y1) in enumerate(tiles, 1):
        name = os.path.join(output_dir, '{}_{}.tif'.format(int(x0), int(y0)))
        if os.path.isfile(name):
            continue
        q = {'SERVICE': 'WMS', 'VERSION': '1.3.0', 'REQUEST': 'GetMap', 'LAYERS': layer, 'STYLES': '',
             'CRS': 'EPSG:{}'.format(crs), 'BBOX': '{},{},{},{}'.format(x0, y0, x1, y1),
             'WIDTH': tile_px, 'HEIGHT': tile_px, 'FORMAT': fmt}
        ctype, body = _get(spec['url'] + '?' + urllib.parse.urlencode(q))
        if not ctype.startswith('image/'):
            raise RuntimeError('WMS error on tile {}: {}'.format(name, body[:300]))
        mem = '/vsimem/wms_{}'.format(i)
        gdal.FileFromMemBuffer(mem, body)
        src = gdal.Open(mem)
        dst = gdal.GetDriverByName('GTiff').Create(name + '.part', tile_px, tile_px, 3, gdal.GDT_Byte,
                                                   options=['COMPRESS=DEFLATE', 'TILED=YES'])
        dst.SetGeoTransform((x0, gsd, 0, y1, 0, -gsd))
        dst.SetProjection(srs.ExportToWkt())
        for b in range(3):
            dst.GetRasterBand(b + 1).WriteArray(src.GetRasterBand(min(b + 1, src.RasterCount)).ReadAsArray())
        dst.FlushCache()
        dst = src = None
        gdal.Unlink(mem)
        os.replace(name + '.part', name)
        if i % 50 == 0:
            print('  {}/{}'.format(i, len(tiles)), flush=True)


# ---------------------------------------------------------------------------

def download(region, zone, year, output_dir, bbox=None):
    """Download the tiles of a zone into output_dir, as the region's imagery.download says."""
    spec = region.download or {'kind': 'none'}
    kind = spec.get('kind', 'none')
    os.makedirs(output_dir, exist_ok=True)
    if kind == 'ign-bdortho':
        from sources_ign import download_and_extract_bdortho
        return download_and_extract_bdortho(zone, year, output_dir)
    if kind == 'none':
        raise RuntimeError("region {}: no imagery download (imagery.download.kind 'none'): put the tiles "
                           "in source_images_dir".format(region.name))
    if bbox is None:
        raise RuntimeError("imagery source '{}' needs the zone's bbox (--bbox lon_min,lat_min,lon_max,lat_max)"
                           .format(kind))
    if kind == 'stac':
        return download_stac(spec, bbox, year, output_dir)
    if kind == 'wms':
        return download_wms(spec, bbox, year, output_dir, region.crs, region.gsd)
    raise ValueError('unknown imagery source {!r} (ign-bdortho, stac, wms, none)'.format(kind))
