# -*- coding: utf-8 -*-
"""
Imagery source 'vlaanderen' (region be-vlg): the orthophoto mosaics of
Digitaal Vlaanderen, served by its download application
(download.vlaanderen.be), open data.

The mosaic of a year is one product of the application, delivered per NGI
1:50 000 map sheet (numeric series, 32 x 20 km): one zip (up to ~4.3 GB) per
sheet, holding one JPEG 2000 (Lambert 2008, EPSG:3812) per 1:10 000 sheet
(8 x 5 km), e.g. OMWRGB26VL_K22_LB08.zip > OMWRGB26VL_K221n.jp2 for sheet 22/1N.
Files are not linked directly: an order is created (anonymous, open data),
then downloaded. Zips cannot be read by range: the sheets of the zone are
downloaded whole, the 1:10 000 sheets of the zone read inside them (/vsizip/),
and cut into size_m tiles of the working CRS; the zips are deleted at the end.

spec (imagery.download): api (.../bff/v1), products ({year: product id}),
index ({product, file, layer}: the NGI sheet cut, shapefile, layer of the
1:10 000 sheets, field CODE '22/1N'), size_m (tile size, default 1000).
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request

USER_AGENT = 'deeppvmapper'


def _json(url, data=None, retries=4):
    body = json.dumps(data).encode() if data is not None else None
    h = {'User-Agent': USER_AGENT, 'Accept': 'application/json'}
    if body is not None:
        h['Content-Type'] = 'application/json'
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body, h), timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:
            if attempt == retries:
                raise RuntimeError('{} unavailable: {!r}'.format(url, e))
            time.sleep(2 * 2 ** attempt)


def fetch(api, product, file_id, path, poll_s=5, timeout_s=3600):
    """Order one file of a product, wait until it is ready, download it to path."""
    from sources import _download_stream
    if os.path.isfile(path):
        return path
    order = _json(api + '/Orders', {'productId': int(product), 'discreteVersionIds': [], 'fileIds': [file_id],
                                     'geographicalCrop': {'clip': False}, 'mailOnProcessed': False})
    oid = order['member'][0]['orderId']
    t0 = time.time()
    while True:
        o = _json('{}/Orders/{}'.format(api, oid))
        if o.get('status') == 'Completed' and o.get('downloads'):
            break
        if o.get('status') in ('Failed', 'Cancelled') or time.time() - t0 > timeout_s:
            raise RuntimeError('order {} of {}: {}'.format(oid, file_id, o.get('status')))
        time.sleep(poll_s)
    d = o['downloads'][0]
    if not _download_stream('{}/Orders/{}/download/{}'.format(api, oid, urllib.parse.quote(d['fileId'])), path,
                            timeout=600):
        raise RuntimeError('{}: not found (order {})'.format(file_id, oid))
    return path


def subsheets(index, crs, geom):
    """1:10 000 sheets of the index (GeoDataFrame, CODE '22/1N') intersecting geom (lon/lat): {stem: polygon in crs}."""
    import shapely.ops
    from pyproj import Transformer
    idx = index.to_crs(crs)
    g = shapely.ops.transform(Transformer.from_crs(4326, crs, always_xy=True).transform, geom)
    hits = idx[idx.intersects(g)]
    out = {}
    for code, poly in zip(hits['CODE'], hits.geometry):
        sheet, sub = str(code).split('/')
        out['K{:02d}{}'.format(int(sheet), sub.lower())] = poly
    return out


def members(names, stems):
    """JPEG 2000 members of a sheet zip that belong to the wanted 1:10 000 sheets (stems 'K221n')."""
    rx = re.compile(r'_(K\d{2}\d[nz])\.jp2$', re.I)
    return [n for n in names for m in [rx.search(n)] if m and m.group(1)[:3].upper() + m.group(1)[3:].lower() in stems]


def cut(sources, cells, size, crs, prefix, output_dir):
    """size_m tiles (lower-left corners in crs) cut from the rasters (GDAL paths); blank tiles dropped."""
    from osgeo import gdal
    gdal.UseExceptions()
    gdal.SetConfigOption('GDAL_NUM_THREADS', 'ALL_CPUS')
    vrt = gdal.BuildVRT('/vsimem/vlaanderen.vrt', sources)
    res = vrt.GetGeoTransform()[1]
    same = vrt.GetSpatialRef().GetAuthorityCode(None) == str(int(crs))
    co = ['COMPRESS=JPEG', 'PHOTOMETRIC=YCBCR', 'JPEG_QUALITY=90', 'TILED=YES']
    kept = 0
    for i, (x, y) in enumerate(cells, 1):
        dst = os.path.join(output_dir, '{}_{}_{}.tif'.format(prefix, x // 1000, y // 1000))
        if os.path.isfile(dst):
            kept += 1
            continue
        tmp = dst + '.part.tif'
        if same:
            ds = gdal.Translate(tmp, vrt, projWin=[x, y + size, x + size, y], creationOptions=co)
        else:
            ds = gdal.Warp(tmp, vrt, dstSRS='EPSG:{}'.format(int(crs)), outputBounds=[x, y, x + size, y + size],
                           xRes=res, yRes=res, resampleAlg='bilinear', creationOptions=co)
        a = ds.ReadAsArray(buf_xsize=256, buf_ysize=256)
        ds = None
        if ((a.min(0) >= 250) | (a.max(0) <= 5)).mean() > 0.99:     # outside the mosaic (white) or black
            os.remove(tmp)
            continue
        os.replace(tmp, dst)
        kept += 1
        print('  [{}/{}] {}'.format(i, len(cells), os.path.basename(dst)), flush=True)
    vrt = None
    gdal.Unlink('/vsimem/vlaanderen.vrt')
    return kept


def download(spec, crs, year, geom, output_dir):
    import zipfile
    import geopandas as gpd
    import shapely
    from sources import grid_cells
    api = spec['api'].rstrip('/')
    products = spec.get('products') or {}
    product = products.get(int(year)) or products.get(str(year))
    if not product:
        raise RuntimeError('no orthophoto product for {} (imagery.download.products: {})'.format(year, sorted(products)))
    work = os.path.join(output_dir, '_zips')
    os.makedirs(work, exist_ok=True)

    ix = spec['index']
    ipath = fetch(api, ix['product'], '{}/{}'.format(ix['product'], ix['file']), os.path.join(work, ix['file']))
    with zipfile.ZipFile(ipath) as zf:
        shp = next(n for n in zf.namelist() if n.lower().endswith('/{}.shp'.format(ix['layer'].lower())))
    stems = subsheets(gpd.read_file('zip://{}!{}'.format(ipath, shp)), crs, geom)
    sheets = sorted({s[:3] for s in stems})
    files = {f['name']: f['fileId'] for f in _json('{}/Products/{}'.format(api, product))['files']}
    print('{} sheets of 1:10 000 in {} sheets of 1:50 000 ({}).'.format(len(stems), len(sheets), ', '.join(sheets)),
          flush=True)

    size = int(spec.get('size_m', 1000))
    cover = shapely.union_all(list(stems.values()))
    cells = [(x, y) for x, y in grid_cells(geom, crs, size) if shapely.box(x, y, x + size, y + size).intersects(cover)]
    sources, prefix = [], None
    for k in sheets:
        name = next((n for n in files if re.search(r'_{}_'.format(k), n)), None)
        if name is None:
            print('  sheet {}: no file in product {}.'.format(k, product), flush=True)
            continue
        prefix = prefix or name.split('_')[0]
        print('  sheet {}: {}'.format(k, name), flush=True)
        z = fetch(api, product, files[name], os.path.join(work, name))
        with zipfile.ZipFile(z) as zf:
            sources += ['/vsizip/{}/{}'.format(z, m.replace('\\', '/'))       # GDAL reads '\\' as '/'
                        for m in members(zf.namelist(), stems)]
    if not sources:
        raise RuntimeError('no orthophoto of {} (product {}) on the zone'.format(year, product))
    kept = cut(sources, cells, size, crs, prefix, output_dir)
    print('{} tiles of {} m ({} cells, blank ones dropped).'.format(kept, size, len(cells)), flush=True)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
