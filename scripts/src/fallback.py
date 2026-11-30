# -*- coding: utf-8 -*-

"""
Imputed characteristics, last step of the characterization chain
(LiDAR HD -> MNS Correl -> imputation): for the installations that neither
surface model could estimate (no coverage, too few points, fit failed...).

Tilt -- 'dpt_size_median'
    Median LiDAR tilt of the installations of the same run (one department)
    in the same class of projected area (the table is built on the LiDAR
    tilts only, the most accurate ones). The tilt depends on the size more
    than on the location: small installations sit on pitched residential
    roofs, large ones more often on flat roofs. Leave-one-out on 10 v2
    departments (164k LiDAR tilts): RMSE 10.3 deg, vs 11.1 for the
    department median and 10.7 for a 2 km local median.
    A class with fewer than `min_group` LiDAR tilts falls back to the
    department median. Error on the surface (thus kWp) ~2 % median, since
    surface = projected area / cos(tilt) varies little below 30 deg.

Azimuth -- 'bbox'
    Normal to the long side of the minimum rotated rectangle, on the side
    facing south (0 = north, clockwise). Only for elongated polygons
    (long / short side >= `min_elongation`): on near-square polygons the
    orientation is undefined. On 141k LiDAR azimuths, elongation >= 1.3:
    median error ~5 deg, ~76 % within 20 deg; the residual errors are
    mostly north-facing planes (the bbox only knows the axis, +-180 deg).

Every filled value is labelled in tilt_method / azimuth_method, so that
measurements and estimates can always be told apart. Flat planes keep an
empty azimuth: undefined, not missing.
"""

import numpy as np
import pandas as pd
import shapely

# classes of projected area (m2) of the tilt look-up
SIZE_BINS = [0, 11, 20, 35, 60, 150, np.inf]

LIDAR           = 'lidar'
CORREL          = 'correl'
DPT_SIZE_MEDIAN = 'dpt_size_median'
DPT_MEDIAN      = 'dpt_median'
BBOX            = 'bbox'


def size_class(area):
    """Index of the projected-area class (SIZE_BINS) of each area."""
    return pd.cut(pd.Series(area, dtype=float), SIZE_BINS, labels=False, right=False)


def tilt_lookup(area, tilt, min_group=30):
    """
    Look-up table built from the LiDAR tilts of a run.

    area, tilt : projected area (m2) and LiDAR tilt (deg) of the installations
                 WITH a LiDAR tilt.
    Returns ({size class: median tilt}, department median); classes with
    fewer than min_group tilts are left out (-> department median).
    """
    t = pd.DataFrame({'c': size_class(area).values, 'tilt': np.asarray(tilt, float)}).dropna()
    if t.empty:
        return {}, np.nan
    g = t.groupby('c')['tilt'].agg(['median', 'size'])
    table = {int(c): float(r['median']) for c, r in g.iterrows() if r['size'] >= min_group}
    return table, float(t['tilt'].median())


def fill_tilt(area, tilt, min_group=30, ref=None):
    """
    Fill the missing tilts with the department x size-class median.

    area, tilt : projected area (m2) and tilt (deg, NaN = missing) of all rows
    ref        : rows whose tilt builds the look-up table (default: all the
                 rows with a tilt); the LiDAR rows in the pipeline
    Returns (tilt, method): method is 'dpt_size_median' or 'dpt_median' on the
    filled rows, None elsewhere (rows already known, or nothing to fill from).
    """
    area = np.asarray(area, float)
    tilt = np.asarray(tilt, float).copy()
    known = np.isfinite(tilt)
    ref = known if ref is None else (np.asarray(ref, bool) & known)
    method = np.full(len(tilt), None, dtype=object)

    table, dpt_med = tilt_lookup(area[ref], tilt[ref], min_group)
    cls = size_class(area).values
    for i in np.where(~known)[0]:
        c = cls[i]
        if np.isfinite(c) and int(c) in table:
            tilt[i], method[i] = table[int(c)], DPT_SIZE_MEDIAN
        elif np.isfinite(dpt_med):
            tilt[i], method[i] = dpt_med, DPT_MEDIAN
    return tilt, method


def bbox_azimuth(geoms):
    """
    (azimuth, elongation) of each polygon from its minimum rotated rectangle:
    azimuth normal to the long side, on the side facing south (deg, 0 = north,
    clockwise); elongation = long side / short side.
    """
    geoms = np.asarray(geoms, dtype=object)
    az = np.full(len(geoms), np.nan)
    el = np.full(len(geoms), np.nan)
    if not len(geoms):
        return az, el
    mrr = shapely.minimum_rotated_rectangle(geoms)
    for i, r in enumerate(mrr):
        if r is None or r.is_empty or r.geom_type != 'Polygon':
            continue
        co = np.asarray(r.exterior.coords)
        if len(co) < 4:
            continue
        e1, e2 = co[1] - co[0], co[2] - co[1]
        l1, l2 = np.hypot(*e1), np.hypot(*e2)
        long_e = e1 if l1 >= l2 else e2
        bearing = np.degrees(np.arctan2(long_e[0], long_e[1])) % 180   # long axis
        n1 = (bearing + 90) % 360
        n2 = (n1 + 180) % 360
        az[i] = n1 if _angdiff(n1, 180) <= _angdiff(n2, 180) else n2
        el[i] = max(l1, l2) / max(min(l1, l2), 1e-9)
    return az, el


def fill_azimuth(geoms, azimuth, fill_mask, min_elongation=1.3):
    """
    Fill the azimuth of the rows in fill_mask with the bbox azimuth when the
    polygon is elongated enough. Returns (azimuth, method): method 'bbox' on
    the filled rows, None elsewhere.
    """
    azimuth = np.asarray(azimuth, float).copy()
    method = np.full(len(azimuth), None, dtype=object)
    todo = np.asarray(fill_mask, bool) & ~np.isfinite(azimuth)
    if todo.any():
        az, el = bbox_azimuth(np.asarray(geoms, dtype=object)[todo])
        ok = np.isfinite(az) & (el >= min_elongation)
        idx = np.where(todo)[0][ok]
        azimuth[idx], method[idx] = az[ok], BBOX
    return azimuth, method


def _angdiff(a, b):
    d = np.abs((a - b) % 360)
    return np.minimum(d, 360 - d)
