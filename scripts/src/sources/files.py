# -*- coding: utf-8 -*-
"""
Imagery source 'files': one downloadable file per tile (GeoTIFF, COG, JPEG
2000, or a zip holding one), the files of the zone found by a catalogue:

  grid     a regular grid of the working CRS, a URL template per cell:
           url (or urls {year: url}) with {year}, {x} {y} (lower-left corner,
           m), {x_km} {y_km}; size_m. A cell without a file (HTTP 404) is
           skipped. E.g. the Dutch and Mecklenburg orthophotos.
  listing  a folder listing (HTML, XML or JSON page) naming every file, the
           cell (and the year) in the name: listing (url), pattern (regex with
           the groups x, y, lower-left corner in unit_m, and year), size_m,
           base_url (default the listing). E.g. the NRW orthophotos.
  index    a vector layer with one link per tile, read with layers.py: index
           (a layer spec: wfs, arcgis or download, '{year}' allowed in it, e.g.
           one WFS layer per year), url_field ('{year}' allowed), year_field,
           pixel_field. E.g. the GUGiK sheets, MassGIS, CT ECO.
  stac     a STAC API: stac_url, collection, asset_regex (which asset of an
           item); the items of the zone flown in the year. E.g. SWISSIMAGE.

With a flight year per file (listing, index with year_field), a year means:
per place, the newest file of that year or before, `lookback` years back at
most (sources.zone.newest). Files are fetched `workers` at a time.
"""

import json
import re
import urllib.parse

import shapely

import net
from .fetch import Tile, stem, url_name
from .zone import newest


def grid(spec, zone):
    template = zone.for_year(spec['urls']) if spec.get('urls') else spec['url']
    size = int(spec.get('size_m', 1000))
    out = []
    for x, y in zone.cells(size):
        url = template.format(year=zone.year, x=x, y=y, x_km=x // 1000, y_km=y // 1000)
        out.append(Tile(stem(url_name(url)), url))
    return out


def listing(spec, zone):
    text = net.get(spec['listing']).decode('utf-8', 'replace')
    unit, size = float(spec.get('unit_m', 1000)), float(spec.get('size_m', 1000))
    base = spec.get('base_url') or spec['listing']
    base = base if base.endswith('/') else base + '/'
    found = {}
    for m in re.finditer(spec['pattern'], text):
        g = m.groupdict()
        x, y = int(g['x']) * unit, int(g['y']) * unit
        cell = shapely.box(x, y, x + size, y + size)
        if cell.intersects(zone.area):
            found[m.group(0)] = Tile(stem(m.group(0)), urllib.parse.urljoin(base, m.group(0)),
                                     year=int(g['year']) if g.get('year') else None, geom=cell)
    return newest(list(found.values()), zone.area, zone.year, spec.get('lookback'))


def _with_year(v, year):
    """A profile value with '{year}' in its strings filled."""
    if isinstance(v, str):
        return v.replace('{year}', str(year))
    if isinstance(v, dict):
        return {k: _with_year(x, year) for k, x in v.items()}
    return v


def index(spec, zone):
    import layers
    per_year = '{year}' in json.dumps(spec['index'])
    lookback = int(spec.get('lookback', 1))
    years = [zone.year - k for k in range(lookback)] if per_year else [zone.year]
    url_field = spec['url_field'].replace('{year}', str(zone.year))
    pixel = spec.get('pixel_field')
    tiles, errors = {}, []
    for y in years:
        lspec = dict(_with_year(spec['index'], y), id=url_field, date=spec.get('year_field'),
                     fields=[pixel] if pixel else [])
        layer = layers.build(lspec, crs=zone.crs, role='tile index', downloads_dir=zone.downloads_dir)
        try:
            feats = layer.fetch(zone.area.bounds)
        except layers.LayerServiceError as e:
            if not per_year:
                raise RuntimeError('tile index {}: {} (no {} for {}?)'.format(
                    lspec.get('url'), e, url_field, zone.year))
            errors.append('{}: {}'.format(y, str(e)[:100]))
            continue
        for g, a in feats:
            url = a['id']
            if isinstance(url, str) and url.strip() and g.intersects(zone.area) and url not in tiles:
                tiles[url] = Tile(stem(url_name(url)), url, year=int(a['date'][:4]) if a.get('date') else None,
                                  pixel=float(a[pixel]) if pixel and a.get(pixel) else None, geom=g)
    if errors:
        print('tile index: no layer for {}.'.format('; '.join(errors)), flush=True)
    print('tile index: {} files intersecting the zone.'.format(len(tiles)), flush=True)
    tiles = list(tiles.values())
    return newest(tiles, zone.area, zone.year, spec.get('lookback')) if spec.get('year_field') else tiles


def stac(spec, zone):
    rx = re.compile(spec.get('asset_regex') or r'\.tif$')
    q = {'bbox': ','.join(str(v) for v in zone.geom.bounds), 'limit': 100,
         'datetime': '{0}-01-01T00:00:00Z/{0}-12-31T23:59:59Z'.format(zone.year)}
    url = '{}/collections/{}/items?{}'.format(spec['stac_url'].rstrip('/'), spec['collection'],
                                              urllib.parse.urlencode(q))
    items = []
    while url:
        page = net.get_json(url)
        items += page.get('features', [])
        url = next((l['href'] for l in page.get('links', []) if l.get('rel') == 'next'), None)
    from shapely.geometry import shape
    items = [it for it in items if it.get('geometry') is None or shape(it['geometry']).intersects(zone.geom)]
    hrefs = sorted({a['href'] for it in items for k, a in it.get('assets', {}).items() if rx.search(k)})
    print('{} STAC items of {} in {}.'.format(len(items), spec['collection'], zone.year), flush=True)
    return [Tile(stem(url_name(h)), h, year=zone.year) for h in hrefs]


def _item_year(item):
    """Flight year of a STAC item: properties.datetime (ISO 8601), then
    end_datetime/start_datetime (ranged items — the same items the datetime
    query filter of stac() matches by intersection), then date/acquired."""
    props = item.get('properties') or {}
    for key in ('datetime', 'end_datetime', 'start_datetime', 'date', 'acquired'):
        v = props.get(key)
        if isinstance(v, str) and re.match(r'\d{4}', v):
            return int(v[:4])
    return None


def stac_years(spec, geom):
    """Sorted flight years of the collection items intersecting geom (lon/lat).

    Same query as stac() but WITHOUT the datetime filter: every item of the
    collection intersecting the zone, so the latest year available can be
    resolved (run.py 'zone:latest'). Items without a geometry are kept, as in
    stac()."""
    q = {'bbox': ','.join(str(v) for v in geom.bounds), 'limit': 100}
    url = '{}/collections/{}/items?{}'.format(spec['stac_url'].rstrip('/'), spec['collection'],
                                              urllib.parse.urlencode(q))
    years = set()
    while url:
        page = net.get_json(url)
        for it in page.get('features', []):
            if it.get('geometry') is not None:
                from shapely.geometry import shape
                if not shape(it['geometry']).intersects(geom):
                    continue
            y = _item_year(it)
            if y is not None:
                years.add(y)
        url = next((l['href'] for l in page.get('links', []) if l.get('rel') == 'next'), None)
    return sorted(years)


def latest_year(spec, geom):
    """Latest imagery year available for a zone geometry (lon/lat).

    Supported catalogues: stac (items queried without a datetime filter, the
    newest item year intersecting the zone wins). grid/listing/index bake the
    year into URL templates or profile mappings ({year: ...}): resolving
    'latest' there needs per-catalogue probing, tracked in the GitHub issue
    'latest imagery year'. Raises RuntimeError when the catalogue does not
    support it or when no item intersects the zone."""
    catalog = spec.get('catalog')
    if catalog == 'stac':
        years = stac_years(spec, geom)
        if not years:
            raise RuntimeError('STAC collection {}: no item intersects the zone '
                               '(no imagery available)'.format(spec['collection']))
        return years[-1]
    raise RuntimeError("imagery catalog {!r}: a 'latest' year is not supported yet; "
                       "set the year explicitly (zone:year)".format(catalog))


CATALOGS = {'grid': grid, 'listing': listing, 'index': index, 'stac': stac}


def tiles(spec, zone):
    if spec.get('catalog') not in CATALOGS:
        raise ValueError('imagery.download.catalog {!r}: one of {}'.format(spec.get('catalog'), ', '.join(CATALOGS)))
    return CATALOGS[spec['catalog']](spec, zone)
