# -*- coding: utf-8 -*-

"""
Orthophoto tiles, whatever their source: what the pipeline needs from the
imagery, and the checks that the imagery meets it.

The contract (see docs/country-agnostic.md):
  - georeferenced rasters readable by GDAL (GeoTIFF / COG, JPEG 2000, ...),
    one file per tile, tiles not overlapping (or barely: detections are
    merged across tile borders);
  - in the region's working CRS (projected, metres) -- checked;
  - 8-bit, R, G, B in the bands named by the profile (`bands`) -- checked;
  - any ground sampling distance: tiles are read at their native GSD,
    whatever the GSD the models were trained at (0.2 m, BD ORTHO); the
    profile only declares it (imagery.gsd). `grid(name)` = (geotransform,
    width, height) of the tile.

Tile indexes:
  ign-dalles     dalles.shp (IGN BD ORTHO: footprint + NOM per tile) + .jp2
  raster-folder  every raster under the folder; tile name = file stem;
                 footprint from the raster itself

The index (path, native grid, footprint per tile) is built once and cached
as JSON in temp_dir, so batches and resumed runs do not walk the tree again.
"""

import glob
import json
import os

import numpy as np
import shapely

RASTER_EXT = ('.tif', '.tiff', '.jp2', '.vrt', '.img')


def footprint(geotransform, width, height):
    ulx, xres, _, uly, _, yres = geotransform
    xs = (ulx, ulx + width * xres)
    ys = (uly, uly + height * yres)
    return shapely.box(min(xs), min(ys), max(xs), max(ys))


def px_to_geo(geotransform, xs, ys):
    """Pixel coordinates -> working CRS coordinates (GDAL geotransform).
    Scalars or arrays. Single definition, shared by the tile helpers
    (tiles_processing.py, data_handlers.py, dataset.py)."""
    ulx, xres, _, uly, _, yres = geotransform
    return np.asarray(xs, dtype=float) * xres + ulx, np.asarray(ys, dtype=float) * yres + uly


def geo_to_px(geotransform, xs, ys):
    """Working CRS coordinates -> pixel coordinates (inverse of px_to_geo)."""
    ulx, xres, _, uly, _, yres = geotransform
    return (np.asarray(xs, dtype=float) - ulx) / xres, (np.asarray(ys, dtype=float) - uly) / yres


# ---------------------------------------------------------------------------
# GDAL access
# ---------------------------------------------------------------------------

def _gdal():
    try:
        from osgeo import gdal
    except ImportError:
        import gdal
    return gdal


def raster_header(path):
    """
    (geotransform, width, height, crs or None, band count, data type name)
    without decoding; crs = EPSG code when identified, else the WKT.
    """
    gdal = _gdal()
    ds = gdal.Open(path)
    if ds is None:
        raise ValueError('not a readable raster: {}'.format(path))
    srs = ds.GetSpatialRef()
    epsg = None
    if srs is not None:
        srs.AutoIdentifyEPSG()
        code = srs.GetAuthorityCode(None)
        epsg = int(code) if code and code.isdigit() else srs.ExportToWkt()
    out = (tuple(ds.GetGeoTransform()), ds.RasterXSize, ds.RasterYSize, epsg, ds.RasterCount,
           gdal.GetDataTypeName(ds.GetRasterBand(1).DataType))
    ds = None
    return out


def same_place(tile_crs, crs, geotransform, width, height, tol_m=1.0):
    """
    True when the tile's CRS and the working CRS put the tile centre at the
    same place (< tol_m): e.g. Lambert 93 on RGF93 v1 (EPSG:2154) and on
    RGF93 v2b (EPSG:9794) are interchangeable here, different codes.
    """
    from pyproj import CRS, Transformer
    try:
        a, b = CRS.from_user_input(tile_crs), CRS.from_epsg(int(crs))
        if a.equals(b, ignore_axis_order=True):
            return True
        x = geotransform[0] + geotransform[1] * width / 2
        y = geotransform[3] + geotransform[5] * height / 2
        x2, y2 = Transformer.from_crs(a, b, always_xy=True).transform(x, y)
        return bool(np.hypot(x2 - x, y2 - y) < tol_m)
    except Exception:
        return False


def check_header(path, header, crs, bands):
    """Raises with an explicit message when a tile does not meet the contract."""
    gt, w, h, epsg, count, dtype = header
    exact = isinstance(epsg, int) and crs is not None and epsg == int(crs)
    if epsg is not None and crs is not None and not exact and not same_place(epsg, crs, gt, w, h):
        raise ValueError('{}: CRS {} but the region works in EPSG:{} -- reproject the imagery '
                         '(gdalwarp -t_srs EPSG:{}) or set crs in the region profile'.format(
                             path, 'EPSG:{}'.format(epsg) if isinstance(epsg, int) else 'not EPSG-identified',
                             crs, crs))
    if dtype != 'Byte':
        raise ValueError('{}: {} pixels, 8-bit RGB expected -- convert the imagery (e.g. gdal_translate '
                         '-ot Byte -scale) with the radiometry of the training data in mind'.format(path, dtype))
    if max(bands) > count:
        raise ValueError('{}: {} bands, bands {} requested by the region profile'.format(path, count, bands))
    if gt[2] or gt[4]:
        raise ValueError('{}: rotated geotransform not supported'.format(path))


def read_tile(path, bands=(1, 2, 3)):
    """(3, H, W) uint8 array of the tile (native GSD), its geotransform, width and height."""
    gdal = _gdal()
    ds = gdal.Open(path)
    gt, w, h = ds.GetGeoTransform(), ds.RasterXSize, ds.RasterYSize
    bands = list(bands)
    if ds.RasterCount < 3 and bands == [1, 2, 3]:      # single band edge case: grey
        bands = [1]
    arr = ds.ReadAsArray(band_list=bands)
    ds = None
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr])
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    return arr[:3], gt, w, h


# ---------------------------------------------------------------------------
# Tile indexes
# ---------------------------------------------------------------------------

class TileIndex:
    """
    {tile name: {'path', 'gt', 'w', 'h', 'footprint' (WKT, working CRS)}}
    of a source folder.
    """
    kind = None

    def __init__(self, source_dir, crs, bands=(1, 2, 3), cache_path=None, check=True):
        self.source_dir = str(source_dir) if source_dir else source_dir
        self.crs, self.bands = crs, list(bands)
        self.cache_path = cache_path
        self.check = check
        self._entries = None

    # subclasses: [(name, path, footprint or None)] in processing order
    def _scan(self):
        raise NotImplementedError

    def _build(self):
        from timing import TIMINGS
        entries = {}
        with TIMINGS.stage('classification/build_tile_index'):
            for name, path, fp in self._scan():
                header = raster_header(path)
                if self.check:
                    check_header(path, header, self.crs, self.bands)
                gt, w, h = header[:3]
                fp = fp if fp is not None else footprint(gt, w, h)
                entries[name] = {'path': path, 'gt': list(gt), 'w': w, 'h': h, 'footprint': fp.wkt}
        gsds = sorted({round(abs(e['gt'][1]), 3) for e in entries.values()})
        print('Tile index ({}): {} tiles, GSD {} m.'.format(
            self.kind, len(entries), ', '.join(str(g) for g in gsds)))
        return entries

    def _fingerprint(self):
        """Cheap signature of the source folder (relative names, sizes, mtimes):
        detects tiles added since the cache was written (e.g. a rerun after a
        partial download). None when the source is not a plain folder."""
        if not self.source_dir or not os.path.isdir(self.source_dir):
            return None
        sig = []
        for root, dirs, files in os.walk(self.source_dir):
            dirs[:] = [d for d in dirs if d != '_work']   # raw downloads in progress, not tiles
            for f in files:
                if f.lower().endswith(RASTER_EXT):
                    p = os.path.join(root, f)
                    st = os.stat(p)
                    sig.append((os.path.relpath(p, self.source_dir), st.st_size, int(st.st_mtime)))
        return sorted(sig)

    @property
    def entries(self):
        if self._entries is None:
            cached = None
            if self.cache_path and os.path.isfile(self.cache_path):
                with open(self.cache_path) as f:
                    cached = json.load(f)
            # Computed once, BEFORE the build: if the folder changes during the
            # build, the cache stores the old fingerprint with the new entries,
            # and the next run rebuilds (safe direction) instead of serving a
            # stale cache forever.
            fingerprint = self._fingerprint()
            # Cache format: {'fingerprint': ..., 'entries': {...}}. A cache whose
            # fingerprint no longer matches the source folder (tiles downloaded by
            # a rerun) is rebuilt so the new tiles are visible; old-format caches
            # (plain entries dict) are rebuilt too.
            if (isinstance(cached, dict) and 'entries' in cached
                    and cached.get('fingerprint') == fingerprint):
                self._entries = cached['entries']
            if self._entries is None:
                self._entries = self._build()
                if self.cache_path:
                    tmp = self.cache_path + '.tmp'
                    with open(tmp, 'w') as f:
                        json.dump({'fingerprint': fingerprint, 'entries': self._entries}, f)
                    os.replace(tmp, self.cache_path)
        return self._entries

    def names(self):
        return list(self.entries)

    def paths(self):
        return {k: e['path'] for k, e in self.entries.items()}

    def grid(self, name):
        e = self.entries[name]
        return tuple(e['gt']), e['w'], e['h']

    def footprints(self):
        return {k: shapely.from_wkt(e['footprint']) for k, e in self.entries.items()}


class IGNDallesIndex(TileIndex):
    """BD ORTHO layout: dalles.shp (NOM = './<tile>.jp2', footprint) + the .jp2 files."""
    kind = 'ign-dalles'

    def _scan(self):
        from fiona import collection
        shp = glob.glob(self.source_dir + '/**/dalles.shp', recursive=True)
        if not shp:
            raise ValueError('dalles.shp not found in {}'.format(self.source_dir))
        jp2 = {os.path.basename(p): p for p in glob.glob(self.source_dir + '/**/*.jp2', recursive=True)
               if '_work' not in p.split(os.sep)}
        out = []
        with collection(shp[0], 'r') as f:
            for rec in f:
                nom = rec['properties']['NOM'][2:]
                path = jp2.get(nom)
                if path:
                    out.append((nom[:-4], path, shapely.Polygon(rec['geometry']['coordinates'][0])))
        return out


class RasterFolderIndex(TileIndex):
    """Every raster file under the folder (sorted); tile name = file stem."""
    kind = 'raster-folder'

    def _scan(self):
        paths = sorted(p for p in glob.glob(self.source_dir + '/**/*', recursive=True)
                       if p.lower().endswith(RASTER_EXT) and os.path.isfile(p)
                       and '_work' not in p.split(os.sep))   # raw downloads in progress, not tiles
        if not paths:
            raise ValueError('no raster ({}) under {}'.format(', '.join(RASTER_EXT), self.source_dir))
        out, seen = [], {}
        for p in paths:
            name = os.path.splitext(os.path.basename(p))[0]
            if name in seen:
                raise ValueError('two tiles named {}: {} and {}'.format(name, seen[name], p))
            seen[name] = p
            out.append((name, p, None))
        return out


INDEXES = {'ign-dalles': IGNDallesIndex, 'raster-folder': RasterFolderIndex}


def make_index(configuration, region, zone):
    """Tile index of a run (cached in temp_dir/tiles_index_{zone}.json)."""
    kind = region.tile_index
    if kind not in INDEXES:
        raise ValueError('unknown tile_index {!r} ({})'.format(kind, ', '.join(INDEXES)))
    cache = os.path.join(configuration.get('temp_dir'), 'tiles_index_{}.json'.format(zone))
    return INDEXES[kind](configuration.get('source_images_dir'), region.crs,
                         region.bands, cache_path=cache)
