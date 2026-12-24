"""Tests of the 'latest imagery year' resolution and the ZONES env var.

No network: net.get_json is mocked (conftest also blocks raw sockets).

    python -m pytest -q tests/test_latest_year.py
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'src'))
sys.path.insert(0, ROOT)

import net  # noqa: E402
from sources import files  # noqa: E402


def _item(year, geom=None, key='datetime'):
    return {'properties': {key: '{}-01-01T00:00:00Z'.format(year)}, 'geometry': geom}


def _page(items, next_url=None):
    return {'features': items,
            'links': [{'rel': 'next', 'href': next_url}] if next_url else []}


SPEC = {'catalog': 'stac', 'stac_url': 'https://stac.example.org', 'collection': 'col'}
LUCERNE = (8.28, 47.03, 8.34, 47.07)


def test_item_year_fields():
    assert files._item_year(_item(2024)) == 2024
    assert files._item_year(_item(2021, key='date')) == 2021
    assert files._item_year({'properties': {}}) is None
    assert files._item_year({}) is None


def test_stac_years_paginates_without_datetime_filter(monkeypatch):
    pages = [_page([_item(2018), _item(2024)], next_url='PAGE2'), _page([_item(2021)])]
    calls = []

    def fake_get_json(url, data=None):
        calls.append(url)
        return pages.pop(0)

    monkeypatch.setattr(net, 'get_json', fake_get_json)
    import shapely
    geom = shapely.box(*LUCERNE)
    assert files.stac_years(SPEC, geom) == [2018, 2021, 2024]
    assert len(calls) == 2
    assert all('datetime' not in u for u in calls)


def test_stac_years_filters_by_intersection(monkeypatch):
    far = {'type': 'Polygon', 'coordinates': [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
    near = {'type': 'Polygon', 'coordinates': [[[8.30, 47.05], [8.31, 47.05], [8.31, 47.06],
                                                [8.30, 47.06], [8.30, 47.05]]]}
    monkeypatch.setattr(net, 'get_json',
                        lambda url, data=None: _page([_item(2024, far), _item(2021, near), _item(2018)]))
    import shapely
    geom = shapely.box(*LUCERNE)
    # the far item is dropped, the item without geometry is kept (as in stac())
    assert files.stac_years(SPEC, geom) == [2018, 2021]


def test_latest_year_stac(monkeypatch):
    monkeypatch.setattr(net, 'get_json', lambda url, data=None: _page([_item(2018), _item(2024)]))
    import shapely
    assert files.latest_year(SPEC, shapely.box(*LUCERNE)) == 2024


def test_latest_year_no_item_raises(monkeypatch):
    monkeypatch.setattr(net, 'get_json', lambda url, data=None: _page([]))
    import shapely
    with pytest.raises(RuntimeError, match='no item'):
        files.latest_year(SPEC, shapely.box(*LUCERNE))


def test_latest_year_unsupported_catalog_raises():
    import shapely
    with pytest.raises(RuntimeError, match='not supported'):
        files.latest_year({'catalog': 'grid'}, shapely.box(0, 0, 1, 1))


def test_latest_imagery_year_dispatch(monkeypatch):
    import sources

    class FakeStacRegion:
        name = 'fake'
        download = {'kind': 'files', 'catalog': 'stac',
                    'stac_url': 'https://stac.example.org', 'collection': 'col'}

    monkeypatch.setattr(net, 'get_json', lambda url, data=None: _page([_item(2024)]))
    assert sources.latest_imagery_year(FakeStacRegion(), 'CH061', bbox=LUCERNE) == 2024

    class FakeServiceRegion:
        name = 'fake'
        download = {'kind': 'service'}

    with pytest.raises(RuntimeError, match='cannot resolve'):
        sources.latest_imagery_year(FakeServiceRegion(), 'X', bbox=(0, 0, 1, 1))


def test_parse_zones(monkeypatch):
    import run
    monkeypatch.setenv('ZONES', 'CH061:latest 090:2023 EE008')
    monkeypatch.delenv('DEPTS', raising=False)
    assert run.parse_zones() == [('CH061', 'latest'), ('090', '2023'), ('EE008', '')]


def test_parse_zones_depts_legacy_alias(monkeypatch):
    import run
    monkeypatch.delenv('ZONES', raising=False)
    monkeypatch.setenv('DEPTS', '013:2024')
    assert run.parse_zones() == [('013', '2024')]


def test_resolve_zone_year_explicit_passthrough():
    import run
    assert run.resolve_zone_year('090', '2023') == '2023'
    assert run.resolve_zone_year('CH061', '2024') == '2024'


def test_item_year_ranged_item():
    """R5: ranged STAC items (start/end_datetime) resolve a year too — the same
    items the datetime query filter of stac() matches by intersection."""
    assert files._item_year({'properties': {'start_datetime': '2023-06-01T00:00:00Z',
                                             'end_datetime': '2024-06-01T00:00:00Z'}}) == 2024
    assert files._item_year({'properties': {'start_datetime': '2023-06-01T00:00:00Z'}}) == 2023


def test_output_tag_single_source():
    """B5: run.py and main.py compute the output tag from the same definitions
    (region.output_tag + Region.normalize_zone), so the STEPS=3 skip checks
    match the files main.py writes."""
    import run
    import yaml
    from region import load_region, output_tag
    configuration = yaml.safe_load(open(run.CONFIG_FILE)) or {}
    region = load_region(configuration)
    expected = output_tag(region.normalize_zone('090'), '2024', None, region.name)
    assert run.output_tag('090', '2024') == expected
    assert expected.startswith(region.name + '_')
