"""
Characterization chain (LiDAR -> Correl -> imputation) and post-processing,
with the online services mocked.

Tests the new module structure: characterization.py (Characterizer),
postprocessing.py (PostProcessor), export.py (export).
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
from shapely.geometry import box

import aggregation
import characterization
import postprocessing
from characterization import Characterizer
from export import COLUMNS, export
from postprocessing import PostProcessor

# 40 reference installations (20 m2, LiDAR ok) then the special cases
N_REF = 40
SPLIT_PARTIAL, CORREL_OK, CORREL_FLAT, CORREL_FAIL, FRAGMENT, RETRIED, SPLIT_EMPTY, \
    STEEP, STEEP_BOTH = range(N_REF, N_REF + 9)
# reference installations used for the LiDAR-older-than-the-building checks
OUTDATED, OUTDATED_FAIL = 6, 7


def polygons():
    geoms = [box(i * 100, 0, i * 100 + 8, 2.5) for i in range(N_REF + 9)]
    geoms[FRAGMENT] = box(FRAGMENT * 100, 0, FRAGMENT * 100 + 2, 1)          # 2 m2
    gdf = gpd.GeoDataFrame({'tile_name': ['t%d' % (i % 3) for i in range(len(geoms))]},
                           geometry=geoms, crs=2154)
    gdf.index.name = 'polygon_id'
    return gdf


class FakeServices:
    """Stands in for pypvroof.characterize_roofs: scripted answer per polygon and service."""

    def __init__(self):
        self.calls = []
        self.retried = False

    def __call__(self, gdf, service, split, workers):
        self.calls.append((service, split, list(gdf.index)))
        rows = []

        def row(pid, geom, status, tilt=np.nan, az=np.nan, part=0):
            rows.append({'parent_id': pid, 'part': part, 'status': status, 'tilt': tilt,
                         'azimuth': az, 'meta_date_fin_acquisition': '2022-05-01' if service == 'fr-lidar' else None,
                         'geometry': geom})

        for pid, geom in zip(gdf.index, gdf.geometry):
            x0, y0, x1, y1 = geom.bounds
            halves = [box(x0, y0, (x0 + x1) / 2, y1), box((x0 + x1) / 2, y0, x1, y1)]
            if service == 'fr-lidar':
                if pid < N_REF:
                    row(pid, geom, 'ok', 30., 180.)
                elif pid == SPLIT_PARTIAL:
                    row(pid, halves[0], 'ok', 30., 90., 0)
                    row(pid, halves[1], 'fit_failed', part=1)
                elif pid == RETRIED:
                    if self.retried:
                        row(pid, geom, 'ok', 20., 200.)
                    else:
                        self.retried = True
                        row(pid, geom, 'service_error')
                elif pid == STEEP:
                    row(pid, geom, 'ok', 75., 180.)                 # facade / fitting artefact
                elif pid == STEEP_BOTH:
                    row(pid, geom, 'ok', 85., 180.)
                elif pid == SPLIT_EMPTY:
                    row(pid, halves[0], 'too_few_points', part=0)
                    row(pid, halves[1], 'too_few_points', part=1)
                else:
                    row(pid, geom, 'no_coverage')
            else:   # fr-correl
                answer = {CORREL_OK: ('ok', 15., 200.), CORREL_FLAT: ('flat', 2., np.nan),
                          CORREL_FAIL: ('multimodal', np.nan, np.nan), SPLIT_EMPTY: ('ok', 25., 170.),
                          STEEP: ('ok', 20., 190.), STEEP_BOTH: ('ok', 70., 190.),
                          OUTDATED: ('ok', 15., 210.), OUTDATED_FAIL: ('multimodal', np.nan, np.nan)}
                row(pid, geom, *answer.get(pid, ('too_few_points', np.nan, np.nan)))
        return gpd.GeoDataFrame(rows, geometry='geometry', crs=gdf.crs)


@pytest.fixture
def services(monkeypatch):
    fake = FakeServices()
    monkeypatch.setattr(characterization, 'characterize_roofs', fake)
    return fake


def config(**kw):
    c = {'temp_dir': '/tmp/dpvm-tests', 'outputs_dir': '/tmp/dpvm-tests'}
    c.update(kw)
    return c


def make_agg(**kw):
    """Build an Aggregation with its Characterizer and PostProcessor."""
    agg = aggregation.Aggregation(config(**kw), '0')
    return agg


@pytest.fixture
def characterized(services):
    agg = make_agg()
    df, ctx = agg.characterizer.characterize(polygons())
    return agg, df, ctx, services


def one(out, pid):
    rows = out[out.polygon_id == pid]
    assert len(rows) == 1
    return rows.iloc[0]


# ------------------------------------------------------------ characterization

def test_lidar_rows(characterized):
    _, out, _, _ = characterized
    r = one(out, 0)
    assert (r.tilt, r.azimuth, r.tilt_method, r.azimuth_method) == (30., 180., 'lidar', 'lidar')
    assert r.lidar_date == '2022-05-01' and r.lidar_status == 'ok' and pd.isna(r.correl_status)
    assert np.isfinite(r.kWp) and r.surface == pytest.approx(20 / np.cos(np.radians(30)))


def test_unmeasured_plane_of_a_measured_polygon(services):
    agg = make_agg(split_rules=False)
    out, _ = agg.characterizer.characterize(polygons())
    parts = out[out.polygon_id == SPLIT_PARTIAL].sort_values('part')
    assert len(parts) == 2 and (parts.n_parts == 2).all()
    assert parts.iloc[0].tilt_method == 'lidar'
    p = parts.iloc[1]
    # 10 m2 plane: no reference installation in its size class -> department median
    assert p.lidar_status == 'too_few_points' and p.tilt_method == 'dpt_median' and p.tilt == 30.
    assert p.azimuth_method == 'bbox'
    assert pd.isna(p.correl_status)                         # not sent to the Correl


def test_correl_on_the_polygons_without_lidar(characterized):
    _, out, _, services = characterized
    correl_calls = [c for c in services.calls if c[0] == 'fr-correl']
    assert len(correl_calls) == 1
    service, split, ids = correl_calls[0]
    assert split is False                                   # Correl never splits
    assert sorted(ids) == sorted([CORREL_OK, CORREL_FLAT, CORREL_FAIL, SPLIT_EMPTY,  # not the fragment
                                  STEEP, STEEP_BOTH])                             # too steep for the LiDAR

    r = one(out, CORREL_OK)
    assert (r.tilt, r.azimuth, r.tilt_method, r.azimuth_method) == (15., 200., 'correl', 'correl')
    assert r.lidar_status == 'no_coverage' and r.correl_status == 'ok' and pd.isna(r.lidar_date)


def test_flat_correl_plane_has_no_azimuth(characterized):
    _, out, _, _ = characterized
    r = one(out, CORREL_FLAT)
    assert r.tilt == 2. and r.tilt_method == 'correl'
    assert np.isnan(r.azimuth) and pd.isna(r.azimuth_method)   # undefined, not imputed


def test_imputation_when_correl_fails(characterized):
    _, out, _, _ = characterized
    r = one(out, CORREL_FAIL)
    assert r.correl_status == 'multimodal'
    assert r.tilt == 30. and r.tilt_method == 'dpt_size_median'
    assert r.azimuth == pytest.approx(180.) and r.azimuth_method == 'bbox'


def test_fragment_not_sent_to_correl_but_imputed(characterized):
    _, out, _, _ = characterized
    r = one(out, FRAGMENT)
    assert pd.isna(r.correl_status) and r.tilt_method in ('dpt_size_median', 'dpt_median')


def test_service_error_retried(characterized):
    _, out, _, services = characterized
    r = one(out, RETRIED)
    assert r.tilt_method == 'lidar' and r.tilt == 20.
    lidar_calls = [c for c in services.calls if c[0] == 'fr-lidar']
    assert len(lidar_calls) == 2 and lidar_calls[1][2] == [RETRIED]


def test_split_polygon_without_value_goes_back_to_the_original(characterized):
    _, out, _, _ = characterized
    r = one(out, SPLIT_EMPTY)                               # one row, original polygon
    assert r.n_parts == 1 and r.geometry.area == pytest.approx(20.)
    assert r.lidar_status == 'too_few_points' and r.tilt_method == 'correl'


def test_correl_disabled(services):
    agg = make_agg(dsm_fallback_service='none')
    out, _ = agg.characterizer.characterize(polygons())
    assert not [c for c in services.calls if c[0] == 'fr-correl']
    assert one(out, CORREL_OK).tilt_method == 'dpt_size_median'


def test_no_imputation(services):
    agg = make_agg(tilt_fallback='none', azimuth_fallback='none')
    out, _ = agg.characterizer.characterize(polygons())
    r = one(out, CORREL_FAIL)
    assert np.isnan(r.tilt) and np.isnan(r.kWp) and pd.isna(r.tilt_method)


def test_bad_option_rejected():
    with pytest.raises(ValueError):
        make_agg(tilt_fallback='lut')
    with pytest.raises(ValueError):
        make_agg(solar_farm_filter='yes')


def test_split_with_an_unmeasured_plane_merged_and_flagged(characterized):
    _, out, _, _ = characterized
    r = one(out, SPLIT_PARTIAL)                             # 'other': merged back, review
    assert r.split_category == 'other' and r.review == True and r.n_parts == 1   # noqa: E712
    assert (r.tilt, r.azimuth, r.tilt_method) == (30., 90., 'lidar')          # largest measured plane
    assert r.surface == pytest.approx(20 / np.cos(np.radians(30)))
    assert one(out, 0).review == False and pd.isna(one(out, 0).split_category)  # noqa: E712


def test_max_split_kept_on_building_car_park_or_rooftop_plant(characterized, checks, monkeypatch):
    agg, out, ctx, _ = characterized
    out.loc[out.polygon_id.isin([1, 2, 3, 4]), 'split_category'] = 'max'
    iid = {p: int(out.loc[out.polygon_id == p, 'installation_id'].iloc[0]) for p in (1, 2, 3, 4)}
    checks['off_building'] |= {iid[1], iid[2], iid[4]}      # 3 stays on a building
    checks['parking'] |= {iid[4]}                           # carport
    rooftop = {iid[2]}
    monkeypatch.setattr(aggregation.buildings, 'flag_in_rooftop_plant',
                        lambda by_tile, cache_dir, **kw: (
                            {k: k in rooftop for e in by_tile.values() for k, _ in e},
                            {'tiles_failed': []}))
    kept_df = agg.postprocessor.postprocess(out, ctx)
    kept = set(kept_df.polygon_id)
    assert 1 not in kept                                    # off building / car park, no rooftop plant
    assert {2, 3, 4} <= kept                                # rooftop plant / building / car park
    assert kept_df[kept_df.polygon_id.isin([2, 3, 4])].review.all()   # kept on a roof: review


# ------------------------------------------------------------ post-processing

@pytest.fixture
def checks(monkeypatch):
    """BD TOPO / OSM checks scripted by installation_id."""
    state = {'farm': set(), 'off_building': set(), 'unknown_building': set(), 'parking': set()}

    def farms(by_tile, cache_dir, **kw):
        return {k: k in state['farm'] for e in by_tile.values() for k, _ in e}, {'tiles_failed': []}

    def blds(by_tile, cache_dir, **kw):
        flags = {}
        for e in by_tile.values():
            for k, _ in e:
                flags[k] = None if k in state['unknown_building'] else k not in state['off_building']
        return flags, {'tiles_failed': []}

    monkeypatch.setattr(aggregation.buildings, 'flag_in_solar_farm', farms)
    monkeypatch.setattr(aggregation.buildings, 'flag_on_building', blds)
    monkeypatch.setattr(PostProcessor, '_on_parking',
                        lambda self, df: [k in state['parking'] for k in df['installation_id']])
    return state


def test_kwp_window_per_plane_without_upper_bound(characterized, checks):
    agg, out, ctx, _ = characterized
    out.loc[out.polygon_id == 1, 'kWp'] = 500.                # large roof / carport: kept
    kept = agg.postprocessor.postprocess(out, ctx)
    assert 1 in kept.polygon_id.values
    assert FRAGMENT not in kept.polygon_id.values             # 2 m2 -> below 1 kWp
    assert (kept.kWp > 1.0).all()


def test_kwp_max_when_set(characterized, checks):
    agg, out, ctx, _ = characterized
    agg2 = make_agg(kwp_max=36.1)
    out.loc[out.polygon_id == 1, 'kWp'] = 500.
    assert 1 not in agg2.postprocessor.postprocess(out, ctx).polygon_id.values


def test_solar_farms_dropped(characterized, checks):
    agg, out, ctx, _ = characterized
    iid = int(one(out, 2).installation_id)
    checks['farm'].add(iid)
    kept = agg.postprocessor.postprocess(out, ctx)
    assert iid not in kept.installation_id.values


def test_building_or_car_park_kept(characterized, checks):
    agg, out, ctx, _ = characterized
    off, carport, unknown = (int(one(out, i).installation_id) for i in (3, 4, 5))
    checks['off_building'] |= {off, carport}
    checks['parking'].add(carport)
    checks['unknown_building'].add(unknown)
    kept = agg.postprocessor.postprocess(out, ctx)
    ids = set(kept.installation_id)
    assert off not in ids                                     # off buildings, off car parks
    assert carport in ids and unknown in ids
    r = kept.set_index('installation_id').loc[carport]
    assert r.on_building is False or r.on_building == False   # noqa: E712
    assert r.on_parking is True or r.on_parking == True        # noqa: E712


def test_is_carport_column():
    df = pd.DataFrame({'on_parking' : [True, True, False, None],
                       'on_building': [False, True, False, True]})
    assert list(PostProcessor._is_carport(df)) == [True, False, False, None]


def test_flag_mode_keeps_everything(characterized, checks):
    _, out, ctx, _ = characterized
    agg = make_agg(building_filter='flag', solar_farm_filter='flag')
    iid = int(one(out, 3).installation_id)
    checks['off_building'].add(iid)
    checks['farm'].add(int(one(out, 2).installation_id))
    kept = agg.postprocessor.postprocess(out, ctx)
    assert iid in kept.installation_id.values
    assert (kept.in_solar_farm == True).sum() == 1             # noqa: E712


# ------------------------------------------------------------ export

def test_csv_and_geojson_have_the_same_columns(characterized, checks, tmp_path):
    import json
    agg, out, ctx, _ = characterized
    df = agg.postprocessor.postprocess(out, ctx)
    is_carport = agg.postprocessor._is_carport(df)
    export(df, '0_2026', str(tmp_path), is_carport)
    csv = pd.read_csv(tmp_path / 'characteristics_0_2026.csv')
    gj = json.load(open(tmp_path / 'arrays_characteristics_0_2026.geojson'))
    assert list(csv.columns) == COLUMNS
    assert list(gj['features'][0]['properties']) == COLUMNS
    assert len(gj['features']) == len(csv)


class FakeLayer:
    """A reference layer source answering from a fixed list (or failing)."""
    has_date = False

    def __init__(self, name, geoms=None, fail=False):
        self.label, self.cache_name, self.spec = name, name, {}
        self.geoms, self.fail = geoms or [], fail

    def fetch(self, bbox, session=None):
        if self.fail:
            raise aggregation.buildings.LayerServiceError('down')
        return [(g, {'id': None, 'date': None}) for g in self.geoms]


def test_car_parks_second_source_alone_when_first_unavailable(characterized, monkeypatch, tmp_path):
    agg, out, ctx, _ = characterized
    agg.postprocessor.temp_dir = str(tmp_path)
    layers = [FakeLayer('osm', fail=True), FakeLayer('topo', [out.geometry.iloc[0]])]
    monkeypatch.setattr(agg.postprocessor, '_layers', lambda role: layers)
    flags = agg.postprocessor._on_parking(out)
    assert flags[0] is True and not any(flags[1:])


def test_car_parks_any_source(characterized, monkeypatch, tmp_path):
    agg, out, ctx, _ = characterized
    agg.postprocessor.temp_dir = str(tmp_path)
    ga, gb = out.geometry.iloc[0], out.geometry.iloc[1]
    layers = [FakeLayer('osm', [ga]), FakeLayer('topo', [gb])]
    monkeypatch.setattr(agg.postprocessor, '_layers', lambda role: layers)
    flags = agg.postprocessor._on_parking(out)
    assert flags[0] is True and flags[1] is True            # first source only / second only
    assert flags[2] is False
    assert len(agg.postprocessor._park_geoms) >= 2          # kept for the carport merge


def test_kwp_linear():
    agg = make_agg()
    assert agg.characterizer.kwp_per_m2 == pytest.approx(0.1319)
    agg = make_agg(kwp_per_m2=0.2)
    k = agg.characterizer._kwp([10, np.nan])
    assert k[0] == pytest.approx(2.0) and np.isnan(k[1])
    # pypvroof's clustered regression: same values as pypvroof 0.2.2 (MetadataExtraction)
    cl = make_agg(capacity_method='clustered').characterizer._kwp([3., 20., 120., 5000., np.nan])
    assert cl[:4] == pytest.approx([0.4612, 3.0746, 15.5503, 647.9293], abs=1e-3)
    assert np.isnan(cl[4])
    with pytest.raises(ValueError):
        make_agg(capacity_method='affine')


# ------------------------------------------------------------ max LiDAR tilt

def test_too_steep_lidar_goes_to_correl(characterized):
    _, out, _, _ = characterized
    r = one(out, STEEP)
    assert r.lidar_status == 'too_steep' and r.tilt_method == 'correl'
    assert (r.tilt, r.azimuth, r.correl_status) == (20., 190., 'ok') and pd.isna(r.lidar_date)
    assert r.review == False                                 # noqa: E712  (measured by the Correl)


def test_too_steep_lidar_and_correl_imputed(characterized):
    _, out, _, _ = characterized
    r = one(out, STEEP_BOTH)
    assert r.lidar_status == 'too_steep' and r.correl_status == 'too_steep'
    assert r.tilt == 30. and r.tilt_method == 'dpt_size_median' and r.review == False  # noqa: E712
    assert r.surface == pytest.approx(20 / np.cos(np.radians(30)))


def test_max_lidar_tilt_disabled(services):
    agg = make_agg(max_lidar_tilt=None)
    out, _ = agg.characterizer.characterize(polygons())
    assert one(out, STEEP).tilt == 75. and one(out, STEEP).tilt_method == 'lidar'


# ------------------------------------------------------------ LiDAR older than the building

@pytest.fixture
def dated_checks(checks, monkeypatch):
    """Building check returning a building date per installation_id (lidar_date is 2022-05-01)."""
    state = {'dates': {}, 'bulk': set(), 'calls': []}

    def blds(by_tile, cache_dir, dates=False, bulk_share=0.005, **kw):
        state['calls'].append(dates)
        flags = {k: True for e in by_tile.values() for k, _ in e}
        stats = {'tiles_failed': []}
        if dates:
            stats['building_date'] = {k: state['dates'].get(k) for k in flags}
            stats['bulk_days'] = state['bulk']
        return flags, stats

    monkeypatch.setattr(aggregation.buildings, 'flag_on_building', blds)
    return state


def test_building_newer_than_lidar_goes_to_correl(characterized, dated_checks):
    agg, out, ctx, services = characterized
    new, old = int(one(out, OUTDATED).installation_id), int(one(out, 8).installation_id)
    dated_checks['dates'] = {new: '2023-03-01', old: '2015-06-01'}
    kept = agg.postprocessor.postprocess(out, ctx)
    assert dated_checks['calls'] == [True]
    r = one(kept, OUTDATED)
    assert r.lidar_status == 'updated' and r.tilt_method == 'correl' and r.correl_status == 'ok'
    assert (r.tilt, r.azimuth, r.lidar_date) == (15., 210., '2022-05-01')     # date of the outdated LiDAR
    assert r.kWp == pytest.approx(0.1319 * 20 / np.cos(np.radians(15)))
    assert one(kept, 8).lidar_status == 'ok' and one(kept, 8).tilt_method == 'lidar'
    last = services.calls[-1]
    assert last[0] == 'fr-correl' and last[1] is False and last[2] == [OUTDATED]


def test_building_newer_than_lidar_correl_fails_imputed(characterized, dated_checks):
    agg, out, ctx, _ = characterized
    dated_checks['dates'] = {int(one(out, OUTDATED_FAIL).installation_id): '2024-01-10'}
    r = one(agg.postprocessor.postprocess(out, ctx), OUTDATED_FAIL)
    assert r.lidar_status == 'updated' and r.correl_status == 'multimodal'
    assert r.tilt_method == 'dpt_size_median' and r.tilt == 30. and r.review == False  # noqa: E712


def test_bulk_day_ignored(characterized, dated_checks):
    agg, out, ctx, services = characterized
    n = len(services.calls)
    dated_checks['dates'] = {int(one(out, OUTDATED).installation_id): '2024-07-17'}
    dated_checks['bulk'] = {'2024-07-17'}
    r = one(agg.postprocessor.postprocess(out, ctx), OUTDATED)
    assert r.lidar_status == 'ok' and r.tilt_method == 'lidar'
    assert len(services.calls) == n                          # no Correl query


def test_kwp_window_applied_again(services, dated_checks):
    agg = make_agg(kwp_min=3.0)
    out, ctx = agg.characterizer.characterize(polygons())    # LiDAR 30 deg: 3.05 kWp, kept
    dated_checks['dates'] = {int(one(out, OUTDATED).installation_id): '2023-03-01'}
    kept = agg.postprocessor.postprocess(out, ctx)           # Correl 15 deg: 2.73 kWp, dropped
    assert OUTDATED not in kept.polygon_id.values and 8 in kept.polygon_id.values


def test_outdated_check_off(characterized, dated_checks):
    agg, out, ctx, _ = characterized
    agg2 = make_agg(lidar_outdated_check=False)
    # share the context (polygons, tilt_ref) with the new postprocessor
    dated_checks['dates'] = {int(one(out, OUTDATED).installation_id): '2023-03-01'}
    assert one(agg2.postprocessor.postprocess(out, ctx), OUTDATED).lidar_status == 'ok'
    assert dated_checks['calls'] == [False]


# ------------------------------------------------------------ other regions

def test_region_without_surface_model(monkeypatch, tmp_path):
    """Region without a surface model (dsm 'none'): no pypvroof call, every tilt from default_tilt."""
    def no_call(*a, **kw):
        raise AssertionError('no surface model should be queried')
    monkeypatch.setattr(characterization, 'characterize_roofs', no_call)
    agg = aggregation.Aggregation(config(region='ch', crs=2154, dsm_service='none',
                                         default_tilt=30, temp_dir=str(tmp_path)), 'zone-a')
    monkeypatch.setattr(agg.postprocessor, '_layers', lambda role: [])           # no network
    out, ctx = agg.characterizer.characterize(polygons())
    assert (out.tilt == 30.0).all() and (out.tilt_method == 'default').all()
    assert (out.lidar_status == characterization.NO_SERVICE).all() and out.kWp.notna().all()
    first = out.geometry.iloc[0]
    monkeypatch.setattr(agg.postprocessor, '_layers',
                        lambda role: [FakeLayer(role, [first] if role == 'buildings' else [])])
    kept = agg.postprocessor.postprocess(out, ctx)
    assert kept.loc[kept.installation_id == out.installation_id.iloc[0], 'on_building'].iloc[0] == True   # noqa: E712
    assert 'lidar_date' in kept and kept.lidar_date.isna().all()


def test_zone_without_polygons_characterized_empty(services):
    agg = make_agg()
    out, _ = agg.characterizer.characterize(polygons().iloc[:0])
    assert len(out) == 0 and services.calls == []           # no service query
