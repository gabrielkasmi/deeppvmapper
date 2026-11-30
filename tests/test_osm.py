"""Department -> Geofabrik region (scripts/src/osm.py)."""
import pytest

import osm


@pytest.mark.parametrize('dpt,region', [('13', 'provence-alpes-cote-d-azur'), ('013', 'provence-alpes-cote-d-azur'),
                                        ('2A', 'corse'), ('02B', 'corse'), ('1', 'rhone-alpes'),
                                        ('90', 'franche-comte'), ('974', 'reunion')])
def test_region_of(dpt, region):
    assert osm.region_of(dpt) == region


def test_every_metropolitan_department_has_a_region():
    codes = [str(i) for i in range(1, 96) if i != 20] + ['2A', '2B']
    assert len(codes) == 96
    assert all(osm.region_of(c) for c in codes)


def test_unknown_department():
    with pytest.raises(ValueError):
        osm.region_of('99')
