# -*- coding: utf-8 -*-

"""
Solar carports: the installations off buildings that lie on a car park are
merged into one row per car park, since a carport field is in practice one
installation detected as many rows (one per canopy row).

  car park    OSM and BD TOPO car parks that overlap are one car park; each
              row goes to the car park holding most of its area
  geometry    MultiPolygon of the detected polygons (no hull, no gap filling)
  surface     sum of the member surfaces (each projected area / cos(its tilt))
  tilt        area-weighted median of the member tilts
  azimuth     area-weighted circular mean of the pitched members (tilt >= 5);
              empty when the merged tilt is below 5 (flat)
  kWp         recomputed from the merged surface (done by the caller)
  other       polygon_id, statuses, methods, tile of the largest member;
              n_parts = number of members; review if any member had it

Measured on two departments (Nov. 2026): within a car park, 99-100 % of the
area lies within 5 deg of the median tilt and 98-100 % within 20 deg of the
mean azimuth; the few mixed car parks (3 out of 51) are merged all the same.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import MultiPolygon

FLAT_DEG = 5.0


def car_parks(geoms, buffer_m=1.0):
    """Car park geometries (both sources) -> merged car parks (overlapping ones joined)."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return []
    u = shapely.union_all(shapely.buffer(np.asarray(geoms, dtype=object), buffer_m))
    return list(u.geoms) if hasattr(u, 'geoms') else [u]


def assign(polygons, parks):
    """Index of the car park holding most of each polygon's area (-1: none)."""
    out = np.full(len(polygons), -1)
    if not len(parks):
        return out
    parks = np.asarray(parks, dtype=object)
    tree = shapely.STRtree(parks)
    for i, poly in enumerate(polygons):
        idx = tree.query(poly, predicate='intersects')
        if len(idx):
            ov = shapely.area(shapely.intersection(parks[idx], poly))
            out[i] = idx[int(np.argmax(ov))]
    return out


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)])


def wcircmean(a, w):
    r = np.radians(a)
    return float(np.degrees(np.arctan2((w * np.sin(r)).sum(), (w * np.cos(r)).sum())) % 360)


def _parts(g):
    return list(g.geoms) if g.geom_type == 'MultiPolygon' else [g]


def merge(df, parks):
    """
    df    : rows to merge (carports: on a car park, off buildings), Lambert 93,
            with tilt, azimuth, surface, installation_id, polygon_id...
    parks : car park geometries (output of car_parks)
    Returns (merged rows, number of car parks with several rows). Rows alone
    on their car park, or on none, are returned unchanged. kWp, lat and lon
    of the merged rows are left to the caller.
    """
    if df.empty:
        return df, 0
    park = assign(list(df.geometry), parks)
    keep = df[(park < 0)]
    groups, n_merged = [keep], 0
    for pk in np.unique(park[park >= 0]):
        g = df[park == pk]
        if len(g) == 1:
            groups.append(g)
            continue
        n_merged += 1
        area = g.geometry.area.values
        tilt = g['tilt'].astype(float).values
        az = g['azimuth'].astype(float).values
        big = g.iloc[[int(np.argmax(area))]].copy()
        has_tilt = np.isfinite(tilt)
        t = wmedian(tilt[has_tilt], area[has_tilt]) if has_tilt.any() else np.nan
        pitched = np.isfinite(az) & has_tilt & (tilt >= FLAT_DEG)
        a = wcircmean(az[pitched], area[pitched]) if (np.isfinite(t) and t >= FLAT_DEG
                                                      and pitched.any()) else np.nan
        big['tilt'] = t
        big['azimuth'] = a
        if not np.isfinite(a):
            big['azimuth_method'] = None
        big['surface'] = float(np.nansum(g['surface'].astype(float).values))
        big['n_parts'] = len(g)
        big['part'] = 0
        if 'review' in g:
            big['review'] = bool(g['review'].fillna(False).astype(bool).any())
        big = big.set_geometry([MultiPolygon([p for x in g.geometry for p in _parts(x)])],
                               crs=df.crs)
        groups.append(big)
    out = pd.concat(groups)
    return gpd.GeoDataFrame(out, geometry='geometry', crs=df.crs), n_merged
