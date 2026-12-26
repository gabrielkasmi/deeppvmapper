"""Tests of the surface-model stage watchdog (modif of 2026-12-26): heartbeat
logging while a pypvroof call runs, and the hard max_stage_s deadline that
aborts a stage stuck on a degraded service (a trickling WCS defeats the
per-request timeout — seen live on the GUGiK WCS).

    python -m pytest -q tests/test_stage_watchdog.py
"""
import time

import geopandas as gpd
import pytest
import shapely.geometry

import characterization
from characterization import measure, NO_SERVICE


def _polygons(n=3):
    geoms = [shapely.geometry.box(float(i), 0.0, float(i) + 1, 1.0) for i in range(n)]
    gdf = gpd.GeoDataFrame({'geometry': geoms}, crs='EPSG:2180')
    gdf.index.name = 'polygon_id'
    return gdf


def _fake_rows(polygons, status='ok'):
    """A pypvroof-like result frame for the given polygons."""
    return gpd.GeoDataFrame(
        {'parent_id': polygons.index.values, 'part': 0, 'status': status,
         'tilt': 30.0, 'azimuth': 90.0},
        geometry=polygons.geometry.values, crs=polygons.crs)


def test_no_service_returns_unmeasured_without_calling_pypvroof(monkeypatch):
    def boom(*a, **k):
        raise AssertionError('pypvroof must not be called without a service')
    monkeypatch.setattr(characterization, 'characterize_roofs', boom)
    ts = measure(_polygons(), None, False, 8)
    assert (ts['status'] == NO_SERVICE).all()
    assert len(ts) == 3


def test_fast_call_returns_rows_without_heartbeat(monkeypatch, capsys):
    polygons = _polygons()
    monkeypatch.setattr(characterization, 'characterize_roofs',
                        lambda sub, service, split=False, workers=8: _fake_rows(polygons))
    ts = measure(polygons, 'pl', False, 8, max_stage_s=60, heartbeat_s=0.1)
    assert len(ts) == 3
    assert (ts['status'] == 'ok').all()
    assert 'still running' not in capsys.readouterr().out


def test_heartbeat_is_printed_while_the_call_runs(monkeypatch, capsys):
    polygons = _polygons()

    def slow(sub, service, split=False, workers=8):
        time.sleep(0.7)
        return _fake_rows(polygons)

    monkeypatch.setattr(characterization, 'characterize_roofs', slow)
    ts = measure(polygons, 'pl', False, 8, max_stage_s=None, heartbeat_s=0.2)
    out = capsys.readouterr().out
    assert len(ts) == 3
    assert 'still running after' in out


def test_max_stage_s_aborts_a_stuck_call(monkeypatch):
    polygons = _polygons()

    def stuck(sub, service, split=False, workers=8):
        time.sleep(30)          # a trickling service: never answers in time
        return _fake_rows(polygons)

    monkeypatch.setattr(characterization, 'characterize_roofs', stuck)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError) as exc:
        measure(polygons, 'pl', False, 8, max_stage_s=1.0, heartbeat_s=0.2)
    assert time.monotonic() - t0 < 10              # aborts on the deadline, not after 30 s
    assert 'max_stage_s=1.0' in str(exc.value)
    assert 'service=pl' in str(exc.value)


def test_pypvroof_error_propagates(monkeypatch):
    polygons = _polygons()

    def failing(sub, service, split=False, workers=8):
        raise RuntimeError('service exploded')

    monkeypatch.setattr(characterization, 'characterize_roofs', failing)
    with pytest.raises(RuntimeError, match='service exploded'):
        measure(polygons, 'pl', False, 8, max_stage_s=60, heartbeat_s=0.1)
