# -*- coding: utf-8 -*-
"""
Imagery source 'ee-maaamet' (region ee): the Estonian orthophoto of Maa- ja
Ruumiamet (Land and Spatial Development Board), 5 x 5 km map sheets of the
1:10 000 Basic Map (L-EST97, EPSG:3301), one zipped GeoTIFF (YCbCr JPEG,
20 cm, 16 cm in towns) per sheet and flight.

The file name carries the flight dates (63843_OF_RGB_GeoTIFF_2025_05_10-05_11.zip)
and cannot be built: it is read from the sheet's listing page. Sheets are
flown every two to four years, so a year means "the newest flight of that
year or before" for each sheet; the years used are printed.

spec (imagery.download): index (zip of the 5 km sheet index, field NR),
listing and file (URL templates, {sheet} {product} {file}), product.
"""
import os
import re
import urllib.request
import zipfile

USER_AGENT = 'deeppvmapper'


def sheets(spec, crs, geom, cache_dir):
    """Numbers of the 5 km sheets intersecting geom (lon/lat)."""
    import geopandas as gpd
    import shapely.ops
    from pyproj import Transformer
    path = os.path.join(cache_dir, os.path.basename(spec['index']))
    if not os.path.isfile(path):
        req = urllib.request.Request(spec['index'], headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r, open(path + '.part', 'wb') as f:
            f.write(r.read())
        os.replace(path + '.part', path)
    idx = gpd.read_file('zip://' + path).to_crs(crs)
    g = shapely.ops.transform(Transformer.from_crs(4326, crs, always_xy=True).transform, geom)
    return sorted(str(n) for n in idx[idx.intersects(g)]['NR'])


def pick(names, sheet, year):
    """Newest GeoTIFF flight of the sheet in year or before: (file, year) or None."""
    rx = re.compile(r'^{}_OF_RGB_GeoTIFF_(\d{{4}})\S*\.zip$'.format(re.escape(sheet)))
    found = sorted((int(m.group(1)), n) for n in set(names) for m in [rx.match(n)] if m and int(m.group(1)) <= int(year))
    return (found[-1][1], found[-1][0]) if found else None


def _listing(spec, sheet):
    url = spec['listing'].format(sheet=sheet, product=spec['product'])
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        html = r.read().decode('utf-8', 'replace')
    return re.findall(r'>([0-9]+_OF_[^<>\s]+\.zip)<', html)


def download(spec, crs, year, geom, output_dir):
    from sources import _download_stream
    cells = sheets(spec, crs, geom, output_dir)
    print('{} map sheets of 5 km.'.format(len(cells)), flush=True)
    used, missing = {}, 0
    for i, sheet in enumerate(cells, 1):
        tif = os.path.join(output_dir, '{}.tif'.format(sheet))
        if os.path.isfile(tif):
            continue
        p = pick(_listing(spec, sheet), sheet, year)
        if p is None:
            missing += 1
            continue
        name, y = p
        used[y] = used.get(y, 0) + 1
        z = os.path.join(output_dir, name)
        if not _download_stream(spec['file'].format(sheet=sheet, product=spec['product'], file=name), z):
            missing += 1
            continue
        with zipfile.ZipFile(z) as zf:
            member = next((m for m in zf.namelist() if m.lower().endswith('.tif')), None)
            if member is None:
                raise RuntimeError('{}: no GeoTIFF in the archive'.format(name))
            with zf.open(member) as src, open(tif + '.part', 'wb') as dst:
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    dst.write(b)
        os.replace(tif + '.part', tif)
        os.remove(z)
        print('  [{}/{}] {} ({})'.format(i, len(cells), sheet, name), flush=True)
    print('Sheets by flight year: {}; {} sheets without a flight in {} or before.'.format(
        dict(sorted(used.items())), missing, year), flush=True)
    if not any(f.endswith('.tif') for f in os.listdir(output_dir)):
        raise RuntimeError('no orthophoto sheet for {} or before'.format(year))
