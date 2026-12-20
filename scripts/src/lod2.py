# -*- coding: utf-8 -*-
"""
Surface model from LOD2 building models (region ee: the Estonian 3D buildings
of Maa- ja Ruumiamet, reconstructed from the national airborne LiDAR and the
ETAK footprints). Not a raster DSM, so not a pypvroof service: the roof faces
of the models give the tilt and azimuth of the detected polygons directly.

Profile (dsm):
    primary : lod2
    lod2    : {url: <zip of a FileGDB / GeoPackage of 3D MultiPolygons>,
               layer: <layer>, date: <column with the LiDAR year>}

Each polygon is intersected (in plan) with the roof faces of the models. With
split, every face covering at least SPLIT_MIN_SHARE of the polygon is a part
(the rest of the polygon goes to its largest part); without split, the face
covering most of it gives the values of the whole polygon. Rows as pypvroof
returns them (parent_id, part, status 'ok' / 'flat' / 'no_data', tilt,
azimuth 0 = north clockwise, date), so the rest of the aggregation is
unchanged.
"""

import hashlib
import os
import re
import threading
import zipfile

import numpy as np
import shapely

FLAT_DEG = 5.0          # below: 'flat', no azimuth (as pypvroof)
WALL_NZ = 0.1           # |normal z| below: a wall
GROUND_M = 0.5          # faces whose top is this close to z_min: ground
SPLIT_MIN_SHARE = 0.2   # share of the polygon a face must cover to make a part
USER_AGENT = 'deeppvmapper'
_lock = threading.Lock()


def local_path(url, downloads_dir):
    """The dataset on disk (.gdb folder or .gpkg), downloaded and unzipped once."""
    import requests
    folder = os.path.join(downloads_dir, 'lod2-' + hashlib.sha1(url.encode()).hexdigest()[:12])
    done = os.path.join(folder, '.done')
    with _lock:
        if not os.path.isfile(done):
            os.makedirs(folder, exist_ok=True)
            name = os.path.join(folder, 'lod2.zip')
            print('[lod2] downloading {} (once)...'.format(url), flush=True)
            with requests.get(url, stream=True, timeout=120, headers={'User-Agent': USER_AGENT}) as r:
                r.raise_for_status()
                with open(name + '.part', 'wb') as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            with zipfile.ZipFile(name + '.part') as z:
                z.extractall(folder)
            os.remove(name + '.part')
            open(done, 'w').close()
    for d, dirs, files in os.walk(folder):
        for x in dirs + files:
            if x.lower().endswith(('.gdb', '.gpkg')):
                return os.path.join(d, x)
    raise RuntimeError('no .gdb / .gpkg in {}'.format(folder))


def face_planes(geom, z_min=None):
    """(2D polygon, tilt, azimuth) of the roof faces of one 3D (Multi)Polygon."""
    out = []
    if z_min is None or not np.isfinite(z_min):
        z_min = shapely.get_coordinates(geom, include_z=True)[:, 2].min()
    for f in getattr(geom, 'geoms', [geom]):
        c = np.asarray(f.exterior.coords)
        if c.shape[1] < 3 or len(c) < 4:
            continue
        v = c[:-1] - c[:-1].mean(0)
        n = np.sum(np.cross(v, np.roll(v, -1, 0)), 0)        # Newell: twice the vector area
        norm = np.linalg.norm(n)
        if norm == 0:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n                                            # upward
        if n[2] < WALL_NZ or c[:, 2].max() - z_min < GROUND_M:
            continue
        tilt = float(np.degrees(np.arccos(min(1.0, n[2]))))
        azimuth = float(np.degrees(np.arctan2(n[0], n[1])) % 360) if tilt >= FLAT_DEG else np.nan
        p = shapely.make_valid(shapely.Polygon(c[:, :2]))
        if not p.is_empty and p.area > 0:
            out.append((p, tilt, azimuth))
    return out


def load_faces(path, layer, bbox, date_col=None):
    """Roof faces of the models intersecting bbox (profile CRS): GeoDataFrame."""
    import geopandas as gpd
    import pyogrio
    info = pyogrio.read_info(path, layer=layer)
    cols = [c for c in ('z_min', date_col) if c and c in info['fields']]
    df = pyogrio.read_dataframe(path, layer=layer, bbox=tuple(bbox), columns=cols)
    rows = []
    for i, g in enumerate(df.geometry.values):
        if g is None:
            continue
        zmin = df['z_min'].iloc[i] if 'z_min' in df else None
        date = _year(df[date_col].iloc[i]) if date_col in df else None
        for p, t, a in face_planes(g, zmin):
            rows.append((p, t, a, date, i))
    if not rows:
        return gpd.GeoDataFrame({'tilt': [], 'azimuth': [], 'date': [], 'building': []}, geometry=[])
    p, t, a, d, b = zip(*rows)
    return gpd.GeoDataFrame({'tilt': t, 'azimuth': a, 'date': d, 'building': b}, geometry=list(p))


def _year(v):
    m = re.search(r'(19|20)\d{2}', str(v)) if v is not None else None
    return '{}-01-01'.format(m.group(0)) if m else None


def measure(polygons, faces, split, date_col):
    """pypvroof-like rows for the polygons (GeoDataFrame, index = polygon_id)."""
    import geopandas as gpd
    rows = []
    tree = shapely.STRtree(faces.geometry.values) if len(faces) else None
    for pid, poly in zip(polygons.index.values, polygons.geometry.values):
        hits = []
        if tree is not None and poly is not None and not poly.is_empty:
            for j in tree.query(poly, predicate='intersects'):
                inter = shapely.intersection(poly, faces.geometry.values[j])
                if not inter.is_empty and inter.area > 0:
                    hits.append((inter.area, j, inter))
        if not hits:
            rows.append((pid, 0, 'no_data', np.nan, np.nan, None, poly))
            continue
        hits.sort(key=lambda h: -h[0])
        keep = [h for h in hits if h[0] >= SPLIT_MIN_SHARE * poly.area] if split else []
        if len(keep) <= 1:
            j = hits[0][1]
            parts = [(j, poly)]
        else:
            geoms = [h[2] for h in keep]
            rest = shapely.difference(poly, shapely.union_all(geoms))
            if not rest.is_empty:
                geoms[0] = shapely.union(geoms[0], rest)
            parts = [(h[1], g) for h, g in zip(keep, geoms)]
        for k, (j, g) in enumerate(parts):
            t, a = faces['tilt'].values[j], faces['azimuth'].values[j]
            rows.append((pid, k, 'flat' if t < FLAT_DEG else 'ok', t, a, faces['date'].values[j], g))
    pid, part, status, tilt, az, date, geom = zip(*rows) if rows else ([],) * 7
    return gpd.GeoDataFrame({'parent_id': pid, 'part': part, 'status': status, 'tilt': tilt,
                             'azimuth': az, date_col: date}, geometry=list(geom), crs=polygons.crs)
