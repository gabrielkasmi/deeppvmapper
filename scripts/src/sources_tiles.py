# -*- coding: utf-8 -*-
"""
Imagery sources published as tiles that are not in the working CRS, or not
as plain files (first used for the United States):

  zip-index     tiles inside a large zip, one zip per zone or per group of
                zones, e.g. the New York State orthoimagery (one zip per
                borough, 6.7 GB for Queens) or the Walloon orthophotos (one
                zip per province, up to 41 GB). The tiles intersecting the
                zone are read from the remote zip with HTTP range requests;
                with `whole: true` (servers without range requests) the zip is
                downloaded once into downloads_dir and read from there, so
                later zones of the same zip cost nothing. Tiles are picked
                with the tile index (shapefile) of the zip, or else by the
                extent of each raster (georeferenced or with a world file).
                spec: urls {year: {zone code or prefix: url}} (longest prefix
                wins: BE33 for the arrondissements BE33x), name_field (index
                field holding the tile name), suffix ('.jp2'), whole
  tile-index    a tile index with one download link per tile (a zip holding
                one raster, or the raster itself): a zipped shapefile, e.g.
                MassGIS 2025, or an ArcGIS layer queried by the zone extent,
                e.g. the CT ECO download grid (Connecticut, one 300 MB GeoTIFF
                zip per tile). Tiles are fetched `workers` at a time.
                spec: index (url of the file or of the .../MapServer/{layer}),
                url_field (may hold {year}: aerial_{year}_tif), workers

Every tile ends up as a GeoTIFF in the working CRS, RGB (bands 1-3 of the
source), JPEG-compressed: conform() reprojects (bilinear, at the native
resolution) the tiles whose CRS is another one, e.g. the State Plane in US
feet. Requires GDAL's Python bindings (osgeo), as the rest of the imagery.
"""

import io
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
import zipfile

USER_AGENT = 'deeppvmapper'


# ---------------------------------------------------------------------------
# Reprojection to the working CRS
# ---------------------------------------------------------------------------

def _gdal():
    from osgeo import gdal
    gdal.UseExceptions()
    return gdal


def _same_crs(ds, crs):
    from osgeo import osr
    want = osr.SpatialReference()
    want.ImportFromEPSG(int(crs))
    got = ds.GetSpatialRef()
    if got is None:
        return False
    if got.GetAuthorityName(None) == 'EPSG' and got.GetAuthorityCode(None) == str(int(crs)):
        return True     # e.g. EPSG:2180 tiles written easting first, which IsSame tells apart
    return got.IsSame(want, ['IGNORE_DATA_AXIS_TO_SRS_AXIS_MAPPING=YES']) == 1


def conform(src, dst, crs, bands=(1, 2, 3)):
    """
    src as an RGB GeoTIFF dst in EPSG:crs: copied (bands kept) when already in
    that CRS, else reprojected (bilinear, native resolution). Returns dst.
    """
    gdal = _gdal()
    ds = gdal.Open(src)
    co = ['COMPRESS=JPEG', 'PHOTOMETRIC=YCBCR', 'JPEG_QUALITY=90', 'TILED=YES', 'BIGTIFF=IF_SAFER']
    tmp = dst + '.part.tif'
    vrt = gdal.Translate('', ds, format='VRT', bandList=list(bands))
    if ds.GetSpatialRef() is None or _same_crs(ds, crs):     # no CRS (world file): the working one
        gdal.Translate(tmp, vrt, format='GTiff', creationOptions=co, outputSRS='EPSG:{}'.format(int(crs)))
    else:
        gdal.Warp(tmp, vrt, format='GTiff', dstSRS='EPSG:{}'.format(int(crs)), resampleAlg='bilinear',
                  creationOptions=co, multithread=True)
    vrt = ds = None
    os.replace(tmp, dst)
    return dst


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _open(url, headers=None, timeout=300, retries=3):
    h = {'User-Agent': USER_AGENT}
    h.update(headers or {})
    for attempt in range(retries + 1):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)
        except Exception as e:
            if attempt == retries:
                raise RuntimeError('{} unavailable: {!r}'.format(url, e))
            time.sleep(2 * 2 ** attempt)


def _save(url, path, progress=False):
    if os.path.isfile(path):
        return path
    with _open(url) as r, open(path + '.part', 'wb') as f:
        n, t0 = 0, time.time()
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
            n += len(b)
            if progress and n % (1 << 30) < len(b):
                print('  {}: {:.0f} GB, {:.1f} MB/s'.format(os.path.basename(path), n / 1e9,
                                                          n / 1e6 / (time.time() - t0)), flush=True)
    os.replace(path + '.part', path)
    return path


class RemoteFile(io.RawIOBase):
    """A remote file read with HTTP range requests (for zipfile)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        rng = {'Range': 'bytes={}-{}'.format(self.pos, self.pos + n - 1)}
        with _open(self.url, rng) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def remote_zip(url):
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 8 << 20))


def _extract(zf, member, path):
    with zf.open(member) as src, open(path + '.part', 'wb') as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    os.replace(path + '.part', path)
    return path


def _intersecting(index, geom):
    """Rows of a GeoDataFrame index intersecting geom (lon/lat)."""
    import geopandas as gpd
    g = gpd.GeoSeries([geom], crs=4326).to_crs(index.crs).iloc[0]
    return index[index.intersects(g)]


def _conform_all(paths, crs, bands, output_dir):
    for i, p in enumerate(paths, 1):
        dst = os.path.join(output_dir, os.path.splitext(os.path.basename(p))[0] + '.tif')
        if not os.path.isfile(dst):
            conform(p, dst, crs, bands)
        if os.path.abspath(p) != os.path.abspath(dst):
            os.remove(p)
        print('  [{}/{}] {}'.format(i, len(paths), os.path.basename(dst)), flush=True)


def _for_year(spec, year):
    urls = spec.get('urls') or {}
    v = urls.get(int(year)) if int(year) in urls else urls.get(str(year))
    if v is None:
        raise RuntimeError('no imagery for {} (imagery.download.urls: {})'.format(year, sorted(urls)))
    return v


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def _zone_value(by_zone, zone):
    """Value of a {zone code or code prefix: value} mapping for the zone (longest prefix wins)."""
    z = str(zone).upper()
    keys = [k for k in by_zone if z.startswith(str(k).upper())]
    return by_zone[max(keys, key=lambda k: len(str(k)))] if keys else None


def _members_by_extent(path, names, crs, geom):
    """Rasters of a local zip whose extent intersects geom (lon/lat); no CRS: the working one."""
    import rasterio
    import shapely
    from pyproj import Transformer
    hits = []
    for n in names:
        if os.path.splitext(n)[1].lower() not in ('.tif', '.tiff', '.jp2'):
            continue
        with rasterio.open('/vsizip/{}/{}'.format(path, n)) as ds:
            g = shapely.ops.transform(Transformer.from_crs(4326, ds.crs or int(crs), always_xy=True).transform, geom)
            if shapely.box(*ds.bounds).intersects(g):
                hits.append(n)
    return hits


def download_zip_index(spec, crs, bands, year, zone, geom, output_dir, downloads_dir=None):
    import geopandas as gpd
    by_zone = _for_year(spec, year)
    url = _zone_value(by_zone, zone)
    if not url:
        raise RuntimeError('no imagery zip for zone {} in {} (zones: {})'.format(zone, year, sorted(by_zone)))
    local = None
    if spec.get('whole'):       # no range requests: the whole zip, once, into downloads_dir
        if not downloads_dir:
            raise RuntimeError('no downloads_dir for {}'.format(url))
        os.makedirs(os.path.join(downloads_dir, 'zips'), exist_ok=True)
        local = os.path.join(downloads_dir, 'zips', os.path.basename(urllib.parse.urlparse(url).path))
        if not os.path.isfile(local):
            print('{}: downloading the whole zip (once, into {})...'.format(os.path.basename(local), downloads_dir),
                  flush=True)
        local = _save(url, local, progress=True)
        zf = zipfile.ZipFile(local)
    else:
        zf = remote_zip(url)
    names = zf.namelist()
    tmp = os.path.join(output_dir, '_zip')
    os.makedirs(tmp, exist_ok=True)
    shp = next((n for n in names if n.lower().endswith('.shp')), None)
    if shp is not None:
        stem = shp[:-4]
        for n in names:
            if n.startswith(stem + '.') and n[len(stem):].lower() in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
                _extract(zf, n, os.path.join(tmp, os.path.basename(n)))
        index = gpd.read_file(os.path.join(tmp, os.path.basename(shp)))
        hits = _intersecting(index, geom)
        field, suffix = spec.get('name_field', 'Image'), spec.get('suffix', '.jp2')
        by_base = {os.path.basename(n).lower(): n for n in names}
        members = [by_base[(str(v) + suffix).lower()] for v in hits[field] if (str(v) + suffix).lower() in by_base]
    elif local is not None:
        members = _members_by_extent(local, names, crs, geom)
    else:
        raise RuntimeError('{}: no tile index (.shp) in the zip'.format(url))
    print('{}: {} intersecting the zone.'.format(os.path.basename(url), len(members)), flush=True)
    paths = []
    for m in members:
        if os.path.isfile(os.path.join(output_dir, os.path.splitext(os.path.basename(m))[0] + '.tif')):
            continue
        stem = os.path.splitext(m)[0]
        for side in names:          # world file and the like, next to the raster
            if side != m and os.path.splitext(side)[0] == stem:
                _extract(zf, side, os.path.join(tmp, os.path.basename(side)))
        paths.append(_extract(zf, m, os.path.join(tmp, os.path.basename(m))))
    _conform_all(paths, crs, bands, output_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    if not members:
        raise RuntimeError('no tile of {} intersects the zone'.format(url))


def _arcgis_index(url, geom, url_field):
    """Features of an ArcGIS layer intersecting the extent of geom (lon/lat), paged."""
    import json
    import geopandas as gpd
    minx, miny, maxx, maxy = geom.bounds
    feats, offset = [], 0
    while True:
        params = {'f': 'geojson', 'where': '1=1', 'outFields': url_field, 'returnGeometry': 'true',
                  'geometry': '{},{},{},{}'.format(minx, miny, maxx, maxy), 'geometryType': 'esriGeometryEnvelope',
                  'inSR': 4326, 'outSR': 4326, 'spatialRel': 'esriSpatialRelIntersects',
                  'resultOffset': offset, 'resultRecordCount': 1000}
        with _open(url.rstrip('/') + '/query?' + urllib.parse.urlencode(params)) as r:
            page = json.loads(r.read())
        if 'error' in page:
            raise RuntimeError('{}: {}'.format(url, page['error']))
        got = page.get('features') or []
        feats += got
        if len(got) < 1000 and not page.get('exceededTransferLimit'):
            break
        offset += len(got)
    if not feats:
        return gpd.GeoDataFrame({url_field: []}, geometry=[], crs=4326)
    return gpd.GeoDataFrame.from_features(feats, crs=4326)


def _is_arcgis_layer(url):
    return re.search(r'/(MapServer|FeatureServer)/\d+/?$', url) is not None


def download_tile_index(spec, crs, bands, year, geom, output_dir):
    import geopandas as gpd
    from concurrent.futures import ThreadPoolExecutor
    field = spec.get('url_field', 'URL').format(year=year)
    if _is_arcgis_layer(spec['index']):
        index, idx_path = _arcgis_index(spec['index'], geom, field), None
    else:
        idx_path = _save(spec['index'], os.path.join(output_dir, '_index_' + os.path.basename(spec['index'])))
        index = gpd.read_file('zip://' + idx_path if idx_path.lower().endswith('.zip') else idx_path)
    if field not in index.columns:
        raise RuntimeError('{}: no field {!r} (no imagery for {}?)'.format(spec['index'], field, year))
    hits = _intersecting(index, geom) if len(index) else index
    urls = [u for u in hits[field] if isinstance(u, str) and u.strip()]
    print('{} tiles in the index{}, {} intersecting the zone with a {} link.'.format(
        len(index), ' (zone extent)' if idx_path is None else '', len(urls), field), flush=True)
    if not urls:
        raise RuntimeError('no tile of the index intersects the zone')

    def one(u):
        name = os.path.basename(urllib.parse.urlparse(u).path)
        stem = os.path.splitext(name)[0]
        final = os.path.join(output_dir, stem + '.tif')
        if os.path.isfile(final):
            return final
        local = _save(u, os.path.join(output_dir, '_' + name))
        if name.lower().endswith('.zip'):
            with zipfile.ZipFile(local) as zf:
                ras = next((n for n in zf.namelist() if n.lower().endswith(('.jp2', '.tif', '.tiff'))), None)
                if ras is None:
                    raise RuntimeError('{}: no raster in the archive'.format(name))
                raw = _extract(zf, ras, os.path.join(output_dir, '_' + stem + '_' + os.path.basename(ras)))
            os.remove(local)
        else:
            raw = local
        conform(raw, final, crs, bands)
        os.remove(raw)
        return final

    done = 0
    with ThreadPoolExecutor(int(spec.get('workers', 1))) as ex:
        for final in ex.map(one, urls):
            done += 1
            print('  [{}/{}] {}'.format(done, len(urls), os.path.basename(final)), flush=True)
    if idx_path:
        os.remove(idx_path)
