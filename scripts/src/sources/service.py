# -*- coding: utf-8 -*-
"""
Imagery source 'service': an OGC map or coverage service cut into a regular
grid of the working CRS, one request per cell, for orthophotos served but
not published as files.

  protocol wms  GetMap (image/tiff) on `layer`, e.g. the Spanish PNOA mosaic.
                The mosaic mixes flights of several resolutions: with
                `native` {layer, field, date} (a footprint layer), each cell is
                asked at the resolution of the flight under its centre
                (GetFeatureInfo), else at `gsd`. The IGN front caches error
                answers per URL: a retry adds a parameter the WMS ignores.
  protocol wcs  WCS 2.0 GetCoverage of `coverages` {year: coverage id}
                (GeoServer), RGB range subset `bands` (default
                RED_BAND,GREEN_BAND,BLUE_BAND), subset axes `axes` (default X
                Y), compressed by the server with `compression` (default
                Deflate, lossless; JPEG is ~16 times smaller), e.g. UrbIS.

spec: url, size_m (cell: small enough for the server, size_m / pixel under the
WMS MaxWidth), workers. A cell outside the coverage (HTTP 404, or GeoServer's
HTTP 500 "Unable to read a coverage") has no tile. An uncompressed answer is
rewritten as a Deflate GeoTIFF (lossless).
"""

import os
import re
import time
import urllib.parse

import net
from .fetch import Tile

NO_DATA = b'Unable to read a coverage'


def _query(url, params, safe=''):
    return url + ('&' if '?' in url else '?') + urllib.parse.urlencode(params, safe=safe)


def parse_info(text, field, date=None):
    """(float field, date) from a MapServer text/plain GetFeatureInfo answer."""
    def val(k):
        m = re.search(r"\b{}\s*=\s*'([^']*)'".format(re.escape(k)), text) if k else None
        return m.group(1) if m else None
    r = val(field)
    return (float(r) if r else None), val(date)


def _ign_retry(fn, url, retries=5):
    for attempt in range(retries + 1):
        try:
            return fn(url if not attempt else '{}&try={}'.format(url, attempt))
        except net.HTTPError as e:
            if e.code < 500 or attempt == retries:
                raise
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
        body = _ign_retry(lambda u: net.get(u, retries=0), _query(spec['url'], p), retries=3)
    except RuntimeError:            # the footprint layer down: spec gsd
        return None, None
    return parse_info(body.decode('utf-8', 'replace'), n.get('field'), n.get('date'))


def _wms(spec, crs, t, x, y, size, path):
    res, date = native(spec, crs, x + size / 2, y + size / 2)
    t.pixel, t.year = res or float(spec['gsd']), int(date[:4]) if date else None
    px = int(round(size / t.pixel))
    p = {'SERVICE': 'WMS', 'VERSION': '1.3.0', 'REQUEST': 'GetMap', 'LAYERS': spec['layer'], 'STYLES': '',
         'CRS': 'EPSG:{}'.format(crs), 'BBOX': '{},{},{},{}'.format(x, y, x + size, y + size),
         'WIDTH': px, 'HEIGHT': px, 'FORMAT': 'image/tiff'}
    return _ign_retry(lambda u: net.save(u, path, retries=0), _query(spec['url'], p))


def _wcs(spec, coverage, t, x, y, size, path):
    ax, ay = spec.get('axes', ['X', 'Y'])
    q = [('service', 'WCS'), ('version', '2.0.1'), ('request', 'GetCoverage'), ('coverageId', coverage),
         ('format', 'image/tiff'), ('rangesubset', spec.get('bands', 'RED_BAND,GREEN_BAND,BLUE_BAND')),
         ('geotiff:compression', spec.get('compression', 'Deflate')),
         ('subset', '{}({},{})'.format(ax, x, x + size)), ('subset', '{}({},{})'.format(ay, y, y + size))]
    if spec.get('compression', 'Deflate').upper() == 'JPEG':
        q.append(('geotiff:jpeg_quality', '90'))
    try:
        return net.save(_query(spec['url'], q, safe='(),:'), path)
    except net.HTTPError as e:
        if e.code == 500 and NO_DATA in e.body:
            return None
        raise


def _checked(path, crs):
    """The answer is a GeoTIFF in the working CRS; an uncompressed one rewritten as Deflate."""
    import rasterio
    with open(path, 'rb') as f:
        if f.read(4) not in (b'II*\x00', b'MM\x00*'):       # a service exception answered with 200
            raise RuntimeError('{}: not a GeoTIFF'.format(path))
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != int(crs):
            raise RuntimeError('{}: not in EPSG:{} ({})'.format(path, crs, src.crs))
        if src.compression is not None:
            return path
        prof = dict(src.profile, compress='deflate', predictor=2, tiled=True, blockxsize=512, blockysize=512)
        with rasterio.open(path + '.deflate.tif', 'w', **prof) as dst:
            dst.write(src.read())
    os.replace(path + '.deflate.tif', path)
    return path


def tiles(spec, zone):
    proto = spec.get('protocol')
    if proto not in ('wms', 'wcs'):
        raise ValueError("imagery.download.protocol {!r}: 'wms' or 'wcs'".format(proto))
    size = int(spec.get('size_m', 600))
    coverage = zone.for_year(spec.get('coverages'), 'imagery.download.coverages') if proto == 'wcs' else None
    prefix = '{}_'.format(coverage.split(':')[-1]) if coverage else ''
    out = []
    for x, y in zone.cells(size):
        t = Tile('{}{}_{}'.format(prefix, x, y), year=None if proto == 'wms' else zone.year)

        def get(work, t=t, x=x, y=y):
            path = os.path.join(work, t.name + '.tif')
            got = (_wms(spec, zone.crs, t, x, y, size, path) if proto == 'wms' else
                   _wcs(spec, coverage, t, x, y, size, path))
            return _checked(got, zone.crs) if got else None
        t.get = get
        out.append(t)
    print('{} cells of {} m ({}).'.format(len(out), size, coverage or spec['layer']), flush=True)
    return out
