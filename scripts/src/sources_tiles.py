# -*- coding: utf-8 -*-
"""
Imagery sources published as tiles that are not in the working CRS, or not
as plain files (first used for the United States):

  zip-index     tiles inside a large zip with a tile index (shapefile) next to
                them, e.g. the New York State orthoimagery, one zip per borough
                (6.7 GB for Queens): the index and the tiles intersecting the
                zone are read from the remote zip with HTTP range requests,
                not the whole archive.
                spec: urls {year: {zone: url}}, name_field (index field
                holding the tile name), suffix ('.jp2')
  tile-index    a tile index (zipped shapefile) with one download link per
                tile, e.g. MassGIS 2025 (one zip with one JP2 per tile).
                spec: index (url), url_field
  arcgis-image  an ArcGIS ImageServer: exportImage on a grid of cells in the
                working CRS (the server reprojects), e.g. Connecticut 2023.
                spec: urls {year: ImageServer url}, size_m, band_ids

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
    return got is not None and got.IsSame(want, ['IGNORE_DATA_AXIS_TO_SRS_AXIS_MAPPING=YES']) == 1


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
    if _same_crs(ds, crs):
        gdal.Translate(tmp, vrt, format='GTiff', creationOptions=co)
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


def _save(url, path, params=None):
    if os.path.isfile(path):
        return path
    if params:
        url = url + ('&' if '?' in url else '?') + urllib.parse.urlencode(params)
    with _open(url) as r, open(path + '.part', 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 22)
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

def download_zip_index(spec, crs, bands, year, zone, geom, output_dir):
    import geopandas as gpd
    by_zone = _for_year(spec, year)
    url = by_zone.get(str(zone)) or by_zone.get(str(zone).upper())
    if not url:
        raise RuntimeError('no imagery zip for zone {} in {} (zones: {})'.format(zone, year, sorted(by_zone)))
    zf = remote_zip(url)
    names = zf.namelist()
    shp = next((n for n in names if n.lower().endswith('.shp')), None)
    if shp is None:
        raise RuntimeError('{}: no tile index (.shp) in the zip'.format(url))
    tmp = os.path.join(output_dir, '_index')
    os.makedirs(tmp, exist_ok=True)
    stem = shp[:-4]
    for n in names:
        if n.startswith(stem + '.') and n[len(stem):].lower() in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
            _extract(zf, n, os.path.join(tmp, os.path.basename(n)))
    index = gpd.read_file(os.path.join(tmp, os.path.basename(shp)))
    hits = _intersecting(index, geom)
    field, suffix = spec.get('name_field', 'Image'), spec.get('suffix', '.jp2')
    by_base = {os.path.basename(n).lower(): n for n in names}
    members = [by_base[(str(v) + suffix).lower()] for v in hits[field] if (str(v) + suffix).lower() in by_base]
    print('{}: {} tiles in the zip, {} intersecting the zone.'.format(os.path.basename(url), len(index), len(members)),
          flush=True)
    paths = []
    for m in members:
        dst = os.path.join(output_dir, os.path.splitext(os.path.basename(m))[0] + '.tif')
        if os.path.isfile(dst):
            continue
        paths.append(_extract(zf, m, os.path.join(output_dir, os.path.basename(m))))
    shutil.rmtree(tmp, ignore_errors=True)
    _conform_all(paths, crs, bands, output_dir)
    if not members:
        raise RuntimeError('no tile of {} intersects the zone'.format(url))


def download_tile_index(spec, crs, bands, year, geom, output_dir):
    import geopandas as gpd
    idx_path = _save(spec['index'], os.path.join(output_dir, '_index_' + os.path.basename(spec['index'])))
    index = gpd.read_file('zip://' + idx_path if idx_path.lower().endswith('.zip') else idx_path)
    hits = _intersecting(index, geom)
    urls = list(hits[spec.get('url_field', 'URL')])
    print('{} tiles in the index, {} intersecting the zone.'.format(len(index), len(urls)), flush=True)
    paths = []
    for u in urls:
        name = os.path.basename(urllib.parse.urlparse(u).path)
        stem = os.path.splitext(name)[0]
        if os.path.isfile(os.path.join(output_dir, stem + '.tif')):
            continue
        local = _save(u, os.path.join(output_dir, name))
        if name.lower().endswith('.zip'):
            with zipfile.ZipFile(local) as zf:
                ras = next((n for n in zf.namelist() if n.lower().endswith(('.jp2', '.tif', '.tiff'))), None)
                if ras is None:
                    raise RuntimeError('{}: no raster in the archive'.format(name))
                out = _extract(zf, ras, os.path.join(output_dir, '_' + os.path.basename(ras)))
            os.remove(local)
            final = os.path.join(output_dir, stem + os.path.splitext(ras)[1])
            os.replace(out, final)
            local = final
        paths.append(local)
    os.remove(idx_path)
    _conform_all(paths, crs, bands, output_dir)
    if not urls:
        raise RuntimeError('no tile of the index intersects the zone')


def download_arcgis_image(spec, crs, gsd, year, geom, output_dir):
    """
    exportImage on a grid of size_m cells in the working CRS (the server
    reprojects), workers requests at a time; each cell JPEG-compressed as it
    arrives. Slow servers: Connecticut 2023 takes ~30 s for a 150 m cell at
    7.5 cm (2000 px; 4000 px requests fail).
    """
    from concurrent.futures import ThreadPoolExecutor
    from sources import grid_cells
    url = _for_year(spec, year).rstrip('/')
    size = float(spec.get('size_m', 150))
    px = int(round(size / gsd))
    cells = grid_cells(geom, crs, int(size))
    print('{} cells of {:g} m ({} px at {:g} m) from {}.'.format(len(cells), size, px, gsd, url), flush=True)

    def one(cell):
        x, y = cell
        final = os.path.join(output_dir, 'img_{}_{}.tif'.format(int(x), int(y)))
        if os.path.isfile(final):
            return
        params = {'bbox': '{},{},{},{}'.format(x, y, x + size, y + size), 'bboxSR': int(crs), 'imageSR': int(crs),
                  'size': '{},{}'.format(px, px), 'format': 'tiff', 'pixelType': 'U8',
                  'bandIds': ','.join(str(b) for b in spec.get('band_ids', [0, 1, 2])), 'f': 'image'}
        for attempt in range(4):        # ArcGIS answers errors as HTML pages with HTTP 200
            raw = _save(url + '/exportImage', final + '.raw.tif', params)
            with open(raw, 'rb') as f:
                ok = f.read(4) in (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+')
            if ok:
                break
            os.remove(raw)
            if attempt == 3:
                raise RuntimeError('{}: no image for cell {} {}'.format(url, x, y))
            time.sleep(5 * 2 ** attempt)
        conform(raw, final, crs, (1, 2, 3))
        os.remove(raw)

    done = 0
    with ThreadPoolExecutor(int(spec.get('workers', 4))) as ex:
        for _ in ex.map(one, cells):
            done += 1
            if done % 20 == 0 or done == len(cells):
                print('  [{}/{}]'.format(done, len(cells)), flush=True)
