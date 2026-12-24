# -*- coding: utf-8 -*-
"""
Custom imagery source for Flanders (region be-vlg): the orthophoto mosaics of
Digitaal Vlaanderen, served by its download application
(download.vlaanderen.be), open data.

The mosaic of a year is one product of the application, delivered per NGI
1:50 000 map sheet (numeric series, 32 x 20 km): one zip (up to ~4.3 GB) per
sheet, holding one JPEG 2000 (Lambert 2008, EPSG:3812) per 1:10 000 sheet
(8 x 5 km), e.g. OMWRGB26VL_K22_LB08.zip > OMWRGB26VL_K221n.jp2 for sheet 22/1N.
Files are not linked directly: an order is created (anonymous, open data),
then downloaded. The 1:10 000 sheets of the zone are the tiles, kept as
delivered; the sheet zips are deleted at the end.

Profile spec (imagery.download):
    kind: custom
    module: be-vlg/source.py
    api: <...>/bff/v1
    products: {year: product id}
    index: {product, file, layer}  # NGI sheet cut, shapefile, 1:10 000 layer
    workers: <int>  # fetch_all parallelism, read by sources/__init__ (default 2);
                    # the sheet zips are ordered one at a time per 1:50 000 sheet
"""

import os
import re
import threading
import time
import zipfile

import net
from sources.fetch import Tile, extract


def fetch(api, product, file_id, path, poll_s=5, timeout_s=3600):
    """Order one file of a product, wait until it is ready, download it to path."""
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    order = net.get_json(api + '/Orders', {'productId': int(product), 'discreteVersionIds': [],
                                           'fileIds': [file_id], 'geographicalCrop': {'clip': False},
                                           'mailOnProcessed': False})
    oid = order['member'][0]['orderId']
    t0 = time.time()
    while True:
        o = net.get_json('{}/Orders/{}'.format(api, oid))
        if o.get('status') == 'Completed' and o.get('downloads'):
            break
        if o.get('status') in ('Failed', 'Cancelled') or time.time() - t0 > timeout_s:
            raise RuntimeError('order {} of {}: {}'.format(oid, file_id, o.get('status')))
        time.sleep(poll_s)
    import urllib.parse
    url = '{}/Orders/{}/download/{}'.format(api, oid, urllib.parse.quote(o['downloads'][0]['fileId']))
    if net.save(url, path, timeout=600) is None:
        raise RuntimeError('{}: not found (order {})'.format(file_id, oid))
    return path


def subsheets(index, zone):
    """1:10 000 sheets of the index (GeoDataFrame, CODE '22/1N') of the zone: {stem 'K221n': polygon, working CRS}."""
    hits = zone.intersecting(index).to_crs(zone.crs)
    out = {}
    for code, poly in zip(hits['CODE'], hits.geometry):
        sheet, sub = str(code).split('/')
        out['K{:02d}{}'.format(int(sheet), sub.lower())] = poly
    return out


def member(names, stem):
    """The JPEG 2000 of a 1:10 000 sheet (stem 'K221n') in a sheet zip, None if absent."""
    rx = re.compile(r'_(K\d{2}\d[nz])\.jp2$', re.I)
    return next((n for n in names for m in [rx.search(n)] if m and m.group(1)[:3].upper() + m.group(1)[3:].lower()
                 == stem), None)


def tiles(spec, zone):
    import geopandas as gpd
    api = spec['api'].rstrip('/')
    product = zone.for_year(spec.get('products'), 'imagery.download.products')
    ix = spec['index']
    ipath = fetch(api, ix['product'], '{}/{}'.format(ix['product'], ix['file']),
                  os.path.join(zone.downloads_dir or zone.scratch('index'), ix['file']))
    with zipfile.ZipFile(ipath) as zf:
        shp = next(n for n in zf.namelist() if n.lower().endswith('/{}.shp'.format(ix['layer'].lower())))
    stems = subsheets(gpd.read_file('zip://{}!{}'.format(ipath, shp)), zone)
    files = {f['name']: f['fileId'] for f in net.get_json('{}/Products/{}'.format(api, product))['files']}
    zips = {}
    for k in sorted({s[:3] for s in stems}):
        name = next((n for n in files if re.search(r'_{}_'.format(k), n)), None)
        print('  sheet {}: {}'.format(k, name or 'no file in product {}'.format(product)), flush=True)
        if name:
            zips[k] = name
    print('{} sheets of 1:10 000 in {} sheets of 1:50 000.'.format(len(stems), len(zips)), flush=True)
    locks = {k: threading.Lock() for k in zips}

    def get(work, s):
        k = s[:3]
        with locks[k]:          # each sheet zip ordered and downloaded once
            z = fetch(api, product, files[zips[k]], os.path.join(zone.scratch('zips'), zips[k]))
        with zipfile.ZipFile(z) as zf:
            m = member(zf.namelist(), s)
            return extract(zf, m, work) if m else None
    return [Tile('{}_{}'.format(zips[s[:3]].split('_')[0], s), get=lambda work, s=s: get(work, s), year=zone.year,
                 geom=g) for s, g in sorted(stems.items()) if s[:3] in zips]
