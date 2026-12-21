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
  grid         tiles of a regular grid in the profile CRS at templated URLs
               (url or urls per year, size_m), e.g. the Dutch Beeldmateriaal
               HR orthophoto (1 km GeoTIFFs): the cells intersecting the zone;
               a cell without a tile (404) is skipped
  ee-maaamet   Estonian orthophoto, 5 km map sheets, the newest flight of the
               year or before for each sheet (sources_ee.py)
  wms          GeoTIFF tiles cut from a WMS on a grid of the profile CRS, at the
               native resolution of each flight when a footprint layer says it
               (sources_wms.py), e.g. the Spanish PNOA mosaic
  vlaanderen   Flemish orthophoto mosaics, ordered per map sheet from the
               Digitaal Vlaanderen download application, cut into 1 km tiles
               (sources_vlaanderen.py)
  gugik-orto   Polish orthophotomap, 1:5000 map sheets listed by the GUGiK
               sheet index WFS, the newest RGB flight of the year or before
               for each place (sources_pl.py)
  file-list    one file per grid cell named in a folder listing, the year in
               the name, e.g. the NRW orthophotos (sources_listing.py)
  zip-index, tile-index
               tiles in a large zip (read remotely, or downloaded once), or a tile index (file
               or ArcGIS layer) with a link per tile; tiles in another CRS are
               reprojected to the working one (sources_tiles.py)
  wcs          an OGC WCS 2.0 coverage cut into a grid of tiles, one
               GetCoverage per cell (sources_wcs.py)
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
# Grid of tiles at templated URLs
# ---------------------------------------------------------------------------

def grid_cells(geom, crs, size_m):
    """(xmin, ymin) of the size_m grid cells (profile CRS) intersecting geom (lon/lat)."""
    import math
    import shapely, shapely.ops, shapely.prepared
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    g = shapely.ops.transform(tr.transform, geom)
    x0, y0, x1, y1 = g.bounds
    prep = shapely.prepared.prep(g)
    cells = []
    for x in range(int(math.floor(x0 / size_m)) * size_m, int(math.ceil(x1 / size_m)) * size_m, size_m):
        for y in range(int(math.floor(y0 / size_m)) * size_m, int(math.ceil(y1 / size_m)) * size_m, size_m):
            if prep.intersects(shapely.box(x, y, x + size_m, y + size_m)):
                cells.append((x, y))
    return cells


def _download_stream(url, path, timeout=300, retries=3):
    """Stream url to path; False on HTTP 404 (no tile there), raises on other failures."""
    import shutil
    import urllib.error
    if os.path.isfile(path):
        return True
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(path + '.part', 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(path + '.part', path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            err = e
        except Exception as e:
            err = e
        if attempt == retries:
            raise RuntimeError('{} unavailable: {!r}'.format(url, err))
        time.sleep(2 * 2 ** attempt)


def _tile_name(url):
    """File name of a tile URL: the last part of its path, or else the last query
    value naming a file (a download script, e.g. .../dop20_download?file=x.tif)."""
    u = urllib.parse.urlparse(url)
    name = os.path.basename(u.path)
    if '.' not in name:
        name = next((v for _, v in reversed(urllib.parse.parse_qsl(u.query)) if '.' in v), name)
    return name


def download_grid(spec, crs, year, geom, output_dir):
    """
    Tiles of a regular grid (profile CRS), one file per cell, at a URL built from
    a template: {year}, {x} {y} (lower-left corner of the cell, metres) and
    {x_km} {y_km}. spec: url (one template) or urls ({year: template}), size_m.
    Cells without a tile (HTTP 404: outside the coverage or not delivered yet)
    are skipped.
    """
    urls = spec.get('urls') or {}
    template = urls.get(int(year)) or urls.get(str(year)) or spec.get('url')
    if not template:
        raise RuntimeError('no tile URL for {} (imagery.download.urls: {})'.format(year, sorted(urls)))
    size = int(spec.get('size_m', 1000))
    cells = grid_cells(geom, crs, size)
    print('{} grid cells of {} m.'.format(len(cells), size), flush=True)
    got = missing = 0
    for i, (x, y) in enumerate(cells, 1):
        url = template.format(year=year, x=x, y=y, x_km=x // 1000, y_km=y // 1000)
        name = _tile_name(url)
        if _download_stream(url, os.path.join(output_dir, name)):
            got += 1
            print('  [{}/{}] {}'.format(i, len(cells), name), flush=True)
        else:
            missing += 1
    print('{} tiles downloaded, {} cells without a tile (404).'.format(got, missing), flush=True)
    if not got:
        raise RuntimeError('no tile for {} at {}'.format(year, template))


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
    if kind == 'grid':
        import shapely
        return download_grid(spec, region.crs, year, zone_geom if zone_geom is not None else shapely.box(*bbox),
                             output_dir)
    if kind == 'ee-maaamet':
        import shapely
        from sources_ee import download as download_ee
        return download_ee(spec, region.crs, year, zone_geom if zone_geom is not None else shapely.box(*bbox),
                           output_dir)
    if kind == 'wms':
        import shapely
        from sources_wms import download as download_wms
        return download_wms(spec, region.crs, year, zone_geom if zone_geom is not None else shapely.box(*bbox),
                            output_dir)
    if kind == 'vlaanderen':
        import shapely
        from sources_vlaanderen import download as download_vl
        return download_vl(spec, region.crs, year, zone_geom if zone_geom is not None else shapely.box(*bbox),
                           output_dir)
    if kind == 'gugik-orto':
        import shapely
        from sources_pl import download as download_pl
        return download_pl(spec, region.crs, year, zone_geom if zone_geom is not None else shapely.box(*bbox),
                           output_dir)
    if kind == 'file-list':
        import shapely
        from sources_listing import download as download_listing
        return download_listing(spec, region.crs, region.bands, year,
                                zone_geom if zone_geom is not None else shapely.box(*bbox), output_dir)
    if kind == 'wcs':
        import shapely
        from sources_wcs import download as download_wcs
        return download_wcs(spec, region.crs, year, zone_geom if zone_geom is not None else shapely.box(*bbox),
                            output_dir)
    if kind in ('zip-index', 'tile-index'):
        import shapely
        import sources_tiles as st
        geom = zone_geom if zone_geom is not None else shapely.box(*bbox)
        if kind == 'zip-index':
            return st.download_zip_index(spec, region.crs, region.bands, year, zone, geom, output_dir,
                                       region.downloads_dir)
        return st.download_tile_index(spec, region.crs, region.bands, year, geom, output_dir)
    raise ValueError('unknown imagery source {!r} (ign-bdortho, stac, grid, ee-maaamet, wms, wcs, vlaanderen, '
                     'gugik-orto, file-list, zip-index, tile-index, none)'.format(kind))
