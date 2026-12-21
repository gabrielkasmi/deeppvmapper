# -*- coding: utf-8 -*-
"""
Imagery source 'gugik-orto' (region pl): the Polish orthophotomap of GUGiK
(ortofotomapa, open data), one GeoTIFF per map sheet of the 1:5000 grid
(PL-1992, EPSG:2180, ~2.3 x 2.2 km) and flight, listed by the sheet index
WFS of the Geoportal (one layer per year, SkorowidzOrtofomapy{year}, GML
only), each sheet with its download link (url_do_pobrania), year (akt_rok),
pixel size (piksel) and colour (kolor: RGB or CIR).

Poland is flown in parts, every two to three years, at 25 cm (the national
coverage) and the cities at 5 to 10 cm. A year means "the newest RGB sheet
of that year or before" for each place of the zone, looking back `lookback`
years; sheets whose pixel is finer than `min_pixel` (the city flights, ~1 GB
per sheet) can be skipped. The years and pixel sizes used are printed.

spec (imagery.download): index (WFS url), typename ('{year}' template),
lookback (years, default 6), min_pixel (m, default none), workers.
"""
import os
import urllib.parse
import xml.etree.ElementTree as ET

USER_AGENT = 'deeppvmapper'
PAGE = 1000


def parse_sheets(content):
    """GML page of the sheet index -> [(attributes, polygon in EPSG:2180, x = easting)]."""
    import shapely
    sheets = []
    for member in ET.fromstring(content).iter('{http://www.opengis.net/wfs/2.0}member'):
        feat = next(iter(member))
        attrs, rings = {}, []
        for el in feat:
            tag = el.tag.split('}')[1]
            if tag == 'msGeometry':
                for pl in el.iter('{http://www.opengis.net/gml/3.2}posList'):
                    v = [float(t) for t in pl.text.split()]
                    rings.append(list(zip(v[1::2], v[0::2])))    # URN axis order: northing first
            elif tag != 'boundedBy':
                attrs[tag] = (el.text or '').strip()
        if rings:
            sheets.append((attrs, shapely.Polygon(rings[0], rings[1:])))
    return sheets


def index(spec, years, bounds):
    """Sheets of the index layers of `years` intersecting bounds (EPSG:2180, x = easting)."""
    from sources import _get
    x0, y0, x1, y1 = bounds
    out = []
    for year in years:
        start = 0
        while True:
            q = {'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature',
                 'TYPENAMES': spec['typename'].format(year=year), 'COUNT': PAGE, 'STARTINDEX': start,
                 'BBOX': '{},{},{},{},urn:ogc:def:crs:EPSG::2180'.format(y0, x0, y1, x1)}
            _, body = _get(spec['index'] + '?' + urllib.parse.urlencode(q))
            if b'ExceptionReport' in body[:2000]:
                break        # no layer for that year
            page = parse_sheets(body)
            out += page
            if len(page) < PAGE:
                break
            start += PAGE
    return out


def select(sheets, zone, min_pixel=None):
    """
    RGB sheets covering zone (EPSG:2180), newest first (then finest pixel): a
    sheet is kept when it adds a part of the zone not covered by the sheets
    already kept (an older flight of the same place is dropped).
    """
    import shapely
    cand = [(a, g) for a, g in sheets if a.get('kolor') == 'RGB' and a.get('url_do_pobrania')
            and (min_pixel is None or float(a.get('piksel') or 0) >= float(min_pixel) - 1e-9)]
    cand.sort(key=lambda s: (-int(s[0]['akt_rok']), float(s[0]['piksel']), s[0]['url_do_pobrania']))
    kept, covered = [], shapely.Polygon()
    for a, g in cand:
        part = g.intersection(zone)
        if part.is_empty or part.difference(covered).area < 0.02 * g.area:
            continue
        kept.append((a, g))
        covered = covered.union(g)
    return kept


def download(spec, crs, year, geom, output_dir):
    import shapely.ops
    from concurrent.futures import ThreadPoolExecutor
    from pyproj import Transformer
    from sources import _download_stream
    from sources_tiles import conform
    zone = shapely.ops.transform(Transformer.from_crs(4326, 2180, always_xy=True).transform, geom)
    years = range(int(year), int(year) - int(spec.get('lookback', 6)), -1)
    kept = select(index(spec, years, zone.bounds), zone, spec.get('min_pixel'))
    used = {}
    for a, _ in kept:
        k = '{} ({} m)'.format(a['akt_rok'], a['piksel'])
        used[k] = used.get(k, 0) + 1
    print('{} sheets, by flight year (pixel): {}.'.format(len(kept), dict(sorted(used.items()))), flush=True)
    if not kept:
        raise RuntimeError('no RGB orthophoto sheet in {}-{}'.format(years[-1], years[0]))

    def one(a):
        url = a['url_do_pobrania']
        name = os.path.basename(urllib.parse.urlparse(url).path)
        final = os.path.join(output_dir, os.path.splitext(name)[0] + '.tif')
        if os.path.isfile(final):
            return final
        raw = os.path.join(output_dir, '_' + name)
        if not _download_stream(url, raw):
            raise RuntimeError('{}: not found'.format(url))
        conform(raw, final, crs)
        os.remove(raw)
        return final

    with ThreadPoolExecutor(int(spec.get('workers', 4))) as ex:
        for i, final in enumerate(ex.map(one, [a for a, _ in kept]), 1):
            print('  [{}/{}] {}'.format(i, len(kept), os.path.basename(final)), flush=True)
