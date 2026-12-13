# -*- coding: utf-8 -*-

"""
Imagery sources: download the orthophoto tiles of a zone to a local folder
(the pipeline always runs on local tiles), as set by imagery.download in the
region profile.

  ign-bdortho  IGN BD ORTHO archive of a department (sources_ign.py)
  stac         any STAC API serving the tiles as downloadable assets (COG /
               GeoTIFF / JP2), e.g. swisstopo SWISSIMAGE: stac_url,
               collection, asset_regex (which asset of an item); the items
               intersecting the zone (region.zone_geometry) for the year
               (item datetime)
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
ZONE_BUFFER_M = 500     # the zone polygons are generalized (NUTS 1:1M): keep the border tiles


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


def download_stac(spec, bbox, year, output_dir, zone_geom=None):
    """Assets of the items intersecting bbox (lon/lat) and, when given, the zone polygon (lon/lat)."""
    rx = re.compile(spec.get('asset_regex') or r'\.tif$')
    items = stac_items(spec['stac_url'], spec['collection'], bbox, year)
    if zone_geom is not None:
        from shapely.geometry import shape
        items = [it for it in items if it.get('geometry') is None or shape(it['geometry']).intersects(zone_geom)]
    if not items:
        raise RuntimeError('no STAC item of {} for {} in {}'.format(spec['collection'], bbox, year))
    hrefs = sorted({a['href'] for it in items for k, a in it.get('assets', {}).items() if rx.search(k)})
    print('{} items, {} assets to download.'.format(len(items), len(hrefs)), flush=True)
    for i, h in enumerate(hrefs, 1):
        print('  [{}/{}] {}'.format(i, len(hrefs), os.path.basename(h)), flush=True)
        _download(h, os.path.join(output_dir, os.path.basename(urllib.parse.urlparse(h).path)))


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
    zone_geom = None
    if bbox is None:
        zone_geom = region.zone_geometry(zone, buffer_m=ZONE_BUFFER_M)
        bbox = zone_geom.bounds
    if kind == 'stac':
        return download_stac(spec, bbox, year, output_dir, zone_geom)
    raise ValueError('unknown imagery source {!r} (ign-bdortho, stac, none)'.format(kind))
