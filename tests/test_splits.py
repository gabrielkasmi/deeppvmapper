"""Rules for the polygons split into roof planes (scripts/src/splits.py)."""
import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
from shapely.geometry import box

import splits


def test_category():
    c = splits.category
    m2 = [True, True]
    assert c([30], [180], [True]) is None
    assert c([30, 30], [90, 270], m2) == 'opposite'
    assert c([30, 25], [170, 190], m2) == 'same'
    assert c([2, 3], [np.nan, np.nan], m2) == 'flat'
    assert c([2, 30], [np.nan, 180], m2) == 'other'          # one flat, one pitched
    assert c([30, np.nan], [180, np.nan], [True, False]) == 'other'   # unmeasured plane
    assert c([30, 30], [90, 180], m2) == 'other'             # 90 deg apart
    assert c([30] * 3, [0, 90, 180], [True] * 3) == 'multi'
    assert c([30] * 16, [0] * 16, [True] * 16) == 'max'
    assert c([30] * 5, [0] * 5, [True] * 5, max_planes=5) == 'max'


def planes(specs):
    """specs: {polygon_id: [(tilt, azimuth, measured), ...]} -> rows, polygons."""
    rows, polys = [], []
    for pid, parts in specs.items():
        x0 = pid * 100
        polys.append({'polygon_id': pid, 'geometry': box(x0, 0, x0 + 10 * len(parts), 2)})
        for k, (t, a, m) in enumerate(parts):
            rows.append({'polygon_id': pid, 'part': k, 'tilt': t, 'azimuth': a,
                         'tilt_method': 'lidar' if m else None,
                         'azimuth_method': 'lidar' if m and np.isfinite(a) else None,
                         'lidar_status': ('flat' if t < 5 else 'ok') if m else 'too_few_points',
                         'n_parts': len(parts),
                         'geometry': box(x0 + 10 * k, 0, x0 + 10 * (k + 1), 2 if k else 1.5)})
    rows = gpd.GeoDataFrame(rows, geometry='geometry', crs=2154)
    polys = gpd.GeoDataFrame(polys, geometry='geometry', crs=2154).set_index('polygon_id')
    return rows, polys


def test_resolve():
    rows, polys = planes({
        0: [(30, 180, True)],                                  # not split
        1: [(30, 90, True), (30, 270, True)],                  # opposite: kept
        2: [(2, np.nan, True), (3, np.nan, True)],             # flat: kept
        3: [(30, 170, True), (20, 190, True)],                 # same: merged
        4: [(30, 180, True), (np.nan, np.nan, False)],         # other: merged + review
        5: [(30, 0, True), (30, 90, True), (30, 180, True)],   # multi: merged + review
        6: [(30, 0, True)] * 4,                                # max (cap 4): merged, no review
    })
    out, counts = splits.resolve(rows, polys, max_planes=4)
    assert counts == {'opposite': 1, 'flat': 1, 'same': 1, 'other': 1, 'multi': 1, 'max': 1}
    n = out.groupby('polygon_id').size().to_dict()
    assert n == {0: 1, 1: 2, 2: 2, 3: 1, 4: 1, 5: 1, 6: 1}
    assert (out.groupby('polygon_id').n_parts.first() == pd.Series(n)).all()
    by = out.set_index('polygon_id')
    assert pd.isna(by.loc[0, 'split_category']) and not by.loc[0, 'review']
    assert list(out[out.polygon_id == 1].split_category) == ['opposite'] * 2
    assert not out[out.polygon_id.isin([1, 2])].review.any()
    assert by.loc[3, 'split_category'] == 'same' and not by.loc[3, 'review']
    assert by.loc[4, 'review'] and by.loc[5, 'review']
    assert by.loc[6, 'split_category'] == 'max' and not by.loc[6, 'review']
    # merged row: original polygon, largest measured plane (part 1 is 20 m2 vs 15)
    assert by.loc[3, 'geometry'].equals(polys.geometry[3])
    assert (by.loc[3, 'tilt'], by.loc[3, 'azimuth']) == (20, 190)
    # summed surface, scaled to the original polygon (40 m2 vs 35 m2 of planes)
    expect = (15 / np.cos(np.radians(30)) + 20 / np.cos(np.radians(20))) * 40 / 35
    assert by.loc[3, 'plane_surface'] == pytest.approx(expect)
    # unmeasured plane takes the dominant tilt
    assert by.loc[4, 'plane_surface'] == pytest.approx(35 / np.cos(np.radians(30)) * 40 / 35)
    assert out.plane_surface.isna().sum() == 5               # not split + kept splits
