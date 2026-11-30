"""Imputation of tilt and azimuth (scripts/src/fallback.py)."""
import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import box

import fallback


def rect(w, h, angle=0.):
    """w (east-west) x h (north-south) rectangle rotated by angle (deg, counter-clockwise)."""
    return affinity.rotate(box(0, 0, w, h), angle, origin='centroid')


def test_known_tilts_untouched():
    t, m = fallback.fill_tilt(np.array([15., 15., 15.]), np.array([20., 30., np.nan]), min_group=1)
    assert t[:2].tolist() == [20., 30.]
    assert m[:2].tolist() == [None, None]
    assert m[2] == 'dpt_size_median'


def test_class_median_used():
    # 40 small installations at 30 deg, 40 large ones at 10 deg
    area = np.r_[np.full(40, 15.), np.full(40, 200.), 16., 210.]
    tilt = np.r_[np.full(40, 30.), np.full(40, 10.), np.nan, np.nan]
    t, m = fallback.fill_tilt(area, tilt, min_group=30)
    assert t[-2] == 30. and t[-1] == 10.
    assert m[-2] == m[-1] == 'dpt_size_median'


def test_table_built_on_reference_rows_only():
    # 40 LiDAR tilts at 30 deg and 40 other (e.g. Correl) tilts at 0 deg
    area = np.r_[np.full(80, 15.), 15.]
    tilt = np.r_[np.full(40, 30.), np.full(40, 0.), np.nan]
    ref = np.r_[np.ones(40, bool), np.zeros(41, bool)]
    t, m = fallback.fill_tilt(area, tilt, min_group=30, ref=ref)
    assert t[-1] == 30.


def test_small_class_falls_back_to_department_median():
    area = np.r_[np.full(40, 15.), 200.]
    tilt = np.r_[np.full(40, 25.), np.nan]
    t, m = fallback.fill_tilt(area, tilt, min_group=30)
    assert t[-1] == 25. and m[-1] == 'dpt_median'


def test_nothing_to_fill_from_stays_empty():
    t, m = fallback.fill_tilt(np.array([15., 20.]), np.array([np.nan, np.nan]))
    assert np.isnan(t).all() and list(m) == [None, None]


def test_size_class_bounds():
    assert fallback.size_class([0, 10.9, 11, 149.9, 150, 1e4]).tolist() == [0, 0, 1, 4, 5, 5]


@pytest.mark.parametrize('angle,expected', [(0, 180), (30, 150), (-30, 210)])
def test_bbox_azimuth_faces_south(angle, expected):
    # long side east-west -> faces south; rotating the polygon counter-clockwise
    # turns the normal towards the east (azimuths are clockwise)
    az, el = fallback.bbox_azimuth([rect(10, 3, angle)])
    assert az[0] == pytest.approx(expected, abs=1e-6)
    assert el[0] == pytest.approx(10 / 3)


def test_bbox_azimuth_only_for_elongated_polygons():
    az, m = fallback.fill_azimuth([rect(10, 3), rect(4, 4)], [np.nan, np.nan], [True, True],
                                  min_elongation=1.3)
    assert m.tolist() == ['bbox', None]
    assert np.isnan(az[1])


def test_measured_and_masked_rows_untouched():
    # row 0 has a measured azimuth; row 1 is flat (not in the fill mask)
    az, m = fallback.fill_azimuth([rect(10, 3), rect(10, 3)], [123., np.nan], [False, False])
    assert az[0] == 123. and np.isnan(az[1])
    assert m.tolist() == [None, None]
