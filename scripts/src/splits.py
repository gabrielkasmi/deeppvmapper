# -*- coding: utf-8 -*-

"""
What to do with the polygons the LiDAR split into several roof planes.

Rules from a visual review of the split polygons of the recharacterized base
(Nov. 2026), by category of split polygon:

  category   planes                                         decision
  opposite   2, azimuths >= opposite_deg apart              split kept (both faces of a gable roof)
  flat       2, both flat (tilt < flat_deg)                 split kept
  same       2, azimuths < same_deg apart                   merged back (over-split)
  other      2, anything else (one flat, one plane with no
             value, azimuths in between)                    merged back, flagged for review
  multi      3 to max_planes - 1                            merged back, flagged for review
  max        max_planes (the pypvroof cap)                  merged back, to be dropped: mostly
                                                            ground-mounted plants. The
                                                            post-processing keeps (and flags for
                                                            review) only those on a building, on
                                                            a car park or in a rooftop plant

A merged polygon is the original polygon, one row, with the tilt, azimuth
and statuses of its largest measured plane, and a surface that sums the
planes (each plane's projected area / cos(its tilt)), so the kWp still uses
the measured slopes.
"""

import numpy as np
import pandas as pd

KEPT   = ('opposite', 'flat')
REVIEW = ('other', 'multi')        # 'max': flagged by the post-processing when kept


def angdiff(a, b):
    """Smallest angle between two azimuths (degrees)."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % 360
    return np.minimum(d, 360 - d)


def category(tilt, azimuth, measured, max_planes=16, flat_deg=5.0, opposite_deg=150.0,
             same_deg=30.0):
    """
    Category of one split polygon from its planes (arrays of tilt, azimuth,
    measured flag, one item per plane). None when the polygon is not split.
    """
    n = len(tilt)
    if n < 2:
        return None
    if n >= max_planes:
        return 'max'
    if n >= 3:
        return 'multi'
    tilt = np.asarray(tilt, float)
    azimuth = np.asarray(azimuth, float)
    measured = np.asarray(measured, bool)
    flat = measured & np.isfinite(tilt) & (tilt < flat_deg)
    if flat.all():
        return 'flat'
    if flat.any() or not (measured.all() and np.isfinite(azimuth).all()):
        return 'other'
    gap = float(angdiff(azimuth[0], azimuth[1]))
    if gap >= opposite_deg:
        return 'opposite'
    if gap < same_deg:
        return 'same'
    return 'other'


def resolve(rows, polygons, max_planes=16, flat_deg=5.0, opposite_deg=150.0, same_deg=30.0):
    """
    Apply the rules to the measured rows (output of characterization.combine,
    before imputation).

    rows     : GeoDataFrame, one row per plane (polygon_id, part, tilt,
               azimuth, tilt_method, azimuth_method, lidar_status, ...)
    polygons : GeoDataFrame of the input polygons, index = polygon_id
    Returns (rows, counts): rows with the merged polygons collapsed and the
    columns split_category, review and plane_surface (summed surface of a
    merged polygon, NaN elsewhere); counts = polygons per category.
    """
    rows = rows.copy()
    rows['split_category'] = None
    rows['review'] = False
    rows['plane_surface'] = np.nan
    size = rows.groupby('polygon_id')['part'].transform('size')
    multi = rows[size > 1]
    if multi.empty:
        return rows, {}

    measured_col = multi['tilt_method'].notna()
    keep_idx, merged, counts = [], [], {}
    for pid, grp in multi.groupby('polygon_id', sort=False):
        m = measured_col.loc[grp.index].values
        cat = category(grp['tilt'].values, grp['azimuth'].values, m, max_planes, flat_deg,
                       opposite_deg, same_deg)
        counts[cat] = counts.get(cat, 0) + 1
        if cat in KEPT:
            rows.loc[grp.index, 'split_category'] = cat
            continue
        area = grp.geometry.area.values
        tilt = grp['tilt'].astype(float).values
        dom = grp.index[np.argmax(np.where(m, area, -1.0))]     # largest measured plane
        t = np.where(m & np.isfinite(tilt), tilt, rows.at[dom, 'tilt'])
        plane_surface = np.sum(area / np.cos(np.radians(t)))
        poly = polygons.geometry.loc[pid]
        scale = poly.area / area.sum() if area.sum() > 0 else 1.0   # parts may not tile it exactly
        row = rows.loc[[dom]].copy()
        row['part'] = 0
        row['split_category'] = cat
        row['review'] = cat in REVIEW
        row['plane_surface'] = plane_surface * scale
        row = row.set_geometry([poly], crs=rows.crs)
        merged.append(row)
        keep_idx.extend(grp.index)

    rows = rows.drop(index=keep_idx)
    if merged:
        rows = pd.concat([rows] + merged)
    rows = rows.sort_values(['polygon_id', 'part']).reset_index(drop=True)
    rows['n_parts'] = rows.groupby('polygon_id')['part'].transform('size').values
    return rows, counts
