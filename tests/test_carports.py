"""Carports merged per car park (scripts/src/carports.py)."""
import numpy as np
import geopandas as gpd
import pytest
from shapely.geometry import box

import carports
import aggregation
from postprocessing import PostProcessor


def rows(specs):
    """specs: [(x0, width, tilt, azimuth), ...] -> rows 2 m deep at y in [0, 2]."""
    recs = []
    for i, (x0, wd, t, a) in enumerate(specs):
        g = box(x0, 0, x0 + wd, 2)
        recs.append({'installation_id': i, 'polygon_id': 100 + i, 'part': 0, 'n_parts': 1,
                     'tilt': t, 'azimuth': a, 'surface': g.area / np.cos(np.radians(t)),
                     'tilt_method': 'lidar', 'azimuth_method': 'lidar' if np.isfinite(a) else None,
                     'review': False, 'geometry': g})
    return gpd.GeoDataFrame(recs, geometry='geometry', crs=2154)


def test_car_parks_join_overlapping_sources():
    parks = carports.car_parks([box(0, 0, 10, 10), box(9, 0, 20, 10), box(100, 0, 110, 10)])
    assert len(parks) == 2


def test_merge_per_car_park():
    df = rows([(0, 10, 10., 190.), (12, 30, 11., 200.), (44, 5, 2., np.nan),   # car park A
               (200, 10, 8., 90.),                                             # alone on B
               (500, 10, 10., 180.)])                                          # no car park
    df.loc[2, 'review'] = True
    parks = carports.car_parks([box(-5, -5, 60, 10), box(195, -5, 215, 10)])
    out, n = carports.merge(df, parks)
    assert n == 1 and len(out) == 3
    m = out[out.n_parts > 1].iloc[0]
    assert m.geometry.geom_type == 'MultiPolygon' and len(m.geometry.geoms) == 3
    assert m.n_parts == 3 and m.polygon_id == 101                      # largest member
    assert m.tilt == 11.                                               # weighted median
    assert 190 < m.azimuth < 200 and m.surface == pytest.approx(df.surface[:3].sum())
    assert m.review == True                                            # noqa: E712
    assert set(out.installation_id) == {1, 3, 4}


def test_flat_car_park_has_no_azimuth():
    df = rows([(0, 10, 1., np.nan), (12, 10, 2., np.nan), (24, 3, 9., 180.)])
    out, n = carports.merge(df, carports.car_parks([box(-5, -5, 40, 10)]))
    r = out.iloc[0]
    assert n == 1 and r.tilt == 2. and np.isnan(r.azimuth) and r.azimuth_method is None


def test_postprocess_merges_carports(monkeypatch):
    agg = aggregation.Aggregation({'temp_dir': '/tmp/dpvm-tests', 'outputs_dir': '/tmp/dpvm-tests'}, '0')
    df = rows([(0, 10, 10., 190.), (12, 30, 11., 200.), (300, 10, 30., 180.)])
    df['tile_name'], df['kWp'] = 't0', 5.
    for c in ('on_building', 'on_parking', 'in_solar_farm', 'split_category'):
        df[c] = None
    monkeypatch.setattr(aggregation.buildings, 'flag_in_solar_farm',
                        lambda by_tile, cache_dir, **kw: ({k: False for e in by_tile.values() for k, _ in e}, {'tiles_failed': []}))
    monkeypatch.setattr(aggregation.buildings, 'flag_on_building',
                        lambda by_tile, cache_dir, **kw: ({k: k == 2 for e in by_tile.values() for k, _ in e}, {'tiles_failed': []}))

    def on_parking(self, d):
        self._park_geoms = [box(-5, -5, 60, 10)]
        return [k != 2 for k in d['installation_id']]
    monkeypatch.setattr(PostProcessor, '_on_parking', on_parking)
    out = agg.postprocessor.postprocess(df, {})
    assert len(out) == 2
    cp = out[out.n_parts == 2].iloc[0]
    assert cp.kWp > 5 and np.isfinite(cp.lat) and cp.geometry.geom_type == 'MultiPolygon'
