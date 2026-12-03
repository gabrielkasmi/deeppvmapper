"""Building dates from the BD TOPO check: best overlapping building, bulk days, dated cache."""
import json

import pandas as pd

import buildings
from shapely.geometry import box


def test_overlap_share_best_index():
    polys = [box(0, 0, 10, 10), box(100, 0, 101, 1)]
    blds = [box(0, 0, 3, 10), box(3, 0, 10, 10)]             # the second covers 70 %
    shares, best = buildings.overlap_share(polys, blds, 0.0, best=True)
    assert shares[0] == 1.0 and best[0] == 1
    assert shares[1] == 0.0 and best[1] == -1


def test_bulk_days():
    attrs = [{'cleabs': str(i), 'date_creation': '2024-07-17'} for i in range(60)]
    days = pd.date_range('2000-01-01', periods=9940).strftime('%Y-%m-%d')   # one building a day
    attrs += [{'cleabs': str(100 + i), 'date_creation': d} for i, d in enumerate(days)]
    attrs += [{'cleabs': '0', 'date_creation': '2024-07-17'}]  # duplicate across tiles: counted once
    assert buildings.bulk_days(attrs, 0.005) == {'2024-07-17'}   # 60 / 10 000 > 0.5 %
    assert buildings.bulk_days(attrs, 0.01) == set()


def test_dated_building_check_and_cache(tmp_path):
    calls = []

    def fetch(bbox, session=None):
        calls.append(bbox)
        return [(box(0, 0, 10, 10), {'cleabs': 'A', 'date_creation': '2023-04-02'}),
                (box(20, 0, 30, 10), {'cleabs': 'B', 'date_creation': None})]

    by_tile = {'t1': [(1, box(1, 1, 5, 5)), (2, box(21, 1, 25, 5)), (3, box(50, 50, 55, 55))]}
    for _ in range(2):                                         # second pass from the cache
        flags, stats = buildings.flag_overlap(by_tile, fetch, str(tmp_path), 0.0, 0.5,
                                              with_attrs=True)
        assert flags == {1: True, 2: True, 3: False}
        assert stats['attrs'] == {1: {'cleabs': 'A', 'date_creation': '2023-04-02'},
                                  2: {'cleabs': 'B', 'date_creation': None}}
    assert len(calls) == 1
    assert isinstance(json.load(open(tmp_path / 't1.json')), dict)


def test_old_cache_without_dates_fetched_again(tmp_path):
    flags, _ = buildings.flag_overlap({'t1': [(1, box(1, 1, 5, 5))]},
                                      lambda bbox, session=None: [box(0, 0, 10, 10)], str(tmp_path), 0.0, 0.5)
    assert flags == {1: True} and isinstance(json.load(open(tmp_path / 't1.json')), list)
    flags, stats = buildings.flag_overlap(
        {'t1': [(1, box(1, 1, 5, 5))]},
        lambda bbox, session=None: [(box(0, 0, 10, 10), {'cleabs': 'A', 'date_creation': '2025-01-01'})],
        str(tmp_path), 0.0, 0.5, with_attrs=True)
    assert stats['attrs'][1]['date_creation'] == '2025-01-01'
