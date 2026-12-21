# -*- coding: utf-8 -*-
"""
Imagery published as one file per grid cell in a folder whose listing (HTML,
XML or JSON page) names every file, the cell and the year being in the file
name, e.g. the North Rhine-Westphalia orthophotos (opengeodata.nrw.de,
dop10rgbi_32_280_5652_1_nw_2025.jp2: UTM zone 32, the lower-left corner of
the 1 km cell in km, the flight year). The year differs from cell to cell, so
the URL cannot be templated (see the 'grid' kind).

spec:
  listing  url of the folder listing
  pattern  regex matching a file name in the listing, with the named groups
           x and y (lower-left corner of the cell, in unit_m) and optionally
           year (then the newest file of each cell flown in the asked year
           or before is kept)
  base_url prefix of the file names (default: the listing url)
  unit_m   metres per unit of x and y (default 1000), size_m the cell size
           (default 1000), workers (parallel downloads, default 2)

The tiles are conformed (sources_tiles.conform) to RGB GeoTIFFs in the
working CRS.
"""

import os
import re
import urllib.parse

import sources_tiles as st


def files_in_listing(text, pattern, year=None):
    """{(x, y): (name, year)} of the files named in a listing, the newest per cell (year or before)."""
    rx = re.compile(pattern)
    cells = {}
    for m in rx.finditer(text):
        g = m.groupdict()
        y_ = int(g['year']) if g.get('year') else None
        if year is not None and y_ is not None and y_ > int(year):
            continue
        key = (int(g['x']), int(g['y']))
        if key not in cells or (y_ or 0) > (cells[key][1] or 0):
            cells[key] = (m.group(0), y_)
    return cells


def download(spec, crs, bands, year, geom, output_dir):
    import numpy as np
    import shapely
    from concurrent.futures import ThreadPoolExecutor
    from pyproj import Transformer
    with st._open(spec['listing']) as r:
        text = r.read().decode('utf-8', 'replace')
    files = files_in_listing(text, spec['pattern'], year)
    unit, size = float(spec.get('unit_m', 1000)), float(spec.get('size_m', 1000))
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    g = shapely.transform(geom, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
    hits = sorted(v for (x, y), v in files.items() if g.intersects(shapely.box(x * unit, y * unit,
                                                                               x * unit + size, y * unit + size)))
    years = {}
    for _, y_ in hits:
        years[y_] = years.get(y_, 0) + 1
    print('{} files in the listing, {} intersecting the zone (by year: {}).'.format(
        len(files), len(hits), dict(sorted(years.items(), key=lambda kv: kv[0] or 0))), flush=True)
    if not hits:
        raise RuntimeError('no file of {} intersects the zone (year {} or before)'.format(spec['listing'], year))
    base = spec.get('base_url') or spec['listing']
    base = base if base.endswith('/') else base + '/'

    def one(name):
        final = os.path.join(output_dir, os.path.splitext(name)[0] + '.tif')
        if not os.path.isfile(final):
            raw = st._save(urllib.parse.urljoin(base, name), os.path.join(output_dir, '_' + name))
            st.conform(raw, final, crs, bands)
            os.remove(raw)
        return final

    with ThreadPoolExecutor(int(spec.get('workers', 2))) as ex:
        for i, final in enumerate(ex.map(one, [n for n, _ in hits]), 1):
            print('  [{}/{}] {}'.format(i, len(hits), os.path.basename(final)), flush=True)
