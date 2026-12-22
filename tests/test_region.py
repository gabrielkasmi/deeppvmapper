"""Region profiles, reference layers, imagery grid (country-agnostic abstractions). No network."""
import os

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

import imagery
import layers
import osm
import region


# ------------------------------------------------------------ profiles

@pytest.mark.parametrize('name', ['fr', 'ch', 'nl', 'ee', 'us-nyc', 'us-ma', 'us-ct', 'de-mv', 'be-wal', 'es',
                                  'be-vlg', 'pl', 'de-nw', 'be-bru'])
def test_every_profile_loads_and_builds_its_layers(name, tmp_path):
    r = region.load_region({'region': name})
    assert r.crs and r.gsd in (0.05, 0.075, 0.08, 0.1, 0.15, 0.2, 0.25)     # declared native GSD
    for role in region.ROLES:
        for l in r.layers(role, zone='13', cache_dir=str(tmp_path)):
            assert l.kind in ('wfs', 'arcgis', 'osm', 'download', 'catastro-atom') and l.cache_name


def test_profile_needs_a_crs(tmp_path):
    path = tmp_path / 'xx.yml'
    path.write_text('name: xx\n')
    with pytest.raises(ValueError, match='CRS'):
        region.load_region({'region': str(path)})
    assert region.load_region({'region': str(path), 'crs': 32631}).crs == 32631


def test_zone_polygon_from_nuts3(tmp_path, monkeypatch):
    r = region.load_region({'region': 'ch'})
    assert r.normalize_zone('ch013') == 'CH013'
    cache = tmp_path / 'zones'
    cache.mkdir()
    name = region.hashlib.sha1(region.NUTS3_URL.encode()).hexdigest()[:12] + '.geojson'
    gpd.GeoDataFrame({'NUTS_ID': ['CH013', 'CH021']},
                     geometry=[box(6.0, 46.1, 6.3, 46.4), box(7.0, 46.5, 7.5, 47.0)],
                     crs=4326).to_file(cache / name, driver='GeoJSON')
    import net
    monkeypatch.setattr(net, 'open_url', lambda *a, **k: pytest.fail('no download'))
    g = r.zone_geometry('ch013', cache_dir=str(tmp_path))
    assert g.equals(box(6.0, 46.1, 6.3, 46.4))
    gb = r.zone_geometry('CH013', buffer_m=500, cache_dir=str(tmp_path))
    assert gb.contains(g) and gb.bounds[0] < 5.995
    with pytest.raises(ValueError, match='CH013, CH021'):
        r.zone_geometry('CH999', cache_dir=str(tmp_path))
    with pytest.raises(ValueError, match='bbox'):
        region.load_region({}).zone_geometry('13')


def test_fr_defaults_and_config_overrides():
    r = region.load_region({})
    assert (r.name, r.crs, r.dsm_primary, r.dsm_fallback) == ('fr', 2154, 'fr-lidar', 'fr-correl')
    assert r.normalize_zone('013') == '13' and r.normalize_zone('02a') == '2A'
    assert r.layer_has_date('buildings')
    r = region.load_region({'dsm_service': 'none', 'dsm_fallback_service': 'nl-ahn'})
    assert r.dsm_primary is None and r.dsm_fallback == 'nl-ahn'


def test_unknown_profile():
    with pytest.raises(ValueError, match='not found'):
        region.load_region({'region': 'atlantis'})


def test_auto_dsm_from_the_pypvroof_catalogue():
    r = region.load_region({'region': 'ch'})
    assert r.resolve_dsm('auto', (4.9, 52.37)) == 'nl-ahn'      # Amsterdam
    assert r.resolve_dsm('auto', (-60.0, -10.0)) is None        # nothing there


# ------------------------------------------------------------ OSM filters

def test_tag_matcher():
    farm = osm.tag_matcher({'power': 'plant', 'plant:source': 'solar'}, {'location': ['roof', 'rooftop']})
    assert farm({'power': 'plant', 'plant:source': 'solar'})
    assert not farm({'power': 'plant', 'plant:source': 'solar', 'location': 'roof'})
    assert not farm({'power': 'plant', 'plant:source': 'wind'})
    bld = osm.tag_matcher({'building': '*'}, {'building': ['no']})
    assert bld({'building': 'yes'}) and bld({'building': 'house'}) and not bld({'building': 'no'})
    assert not bld({'amenity': 'parking'})


def test_osm_extract_url():
    assert osm.extract_url('fr-departments', '13').endswith('europe/france/provence-alpes-cote-d-azur-latest.osm.pbf')
    assert osm.extract_url('europe/switzerland') == 'https://download.geofabrik.de/europe/switzerland-latest.osm.pbf'
    assert osm.extract_url('https://x/y.osm.pbf') == 'https://x/y.osm.pbf'
    with pytest.raises(ValueError):
        osm.extract_url(None)
    by_zone = {'ES': 'europe/spain', 'ES30': 'europe/spain/madrid'}
    assert osm.extract_url(by_zone, 'ES300').endswith('europe/spain/madrid-latest.osm.pbf')
    assert osm.extract_url(by_zone, 'es618').endswith('europe/spain-latest.osm.pbf')
    with pytest.raises(ValueError, match='no OSM extract for zone'):
        osm.extract_url(by_zone, 'FR101')


def test_all_osm_layers_extracted_in_one_pass(monkeypatch, tmp_path):
    r = region.load_region({'region': 'ch'})
    calls = []

    def fake_extract(pbf, filters, crs):
        calls.append(set(filters))
        return {k: [box(0, 0, 10, 10)] for k in filters}

    import net
    monkeypatch.setattr(net, 'cached', lambda url, folder, **kw: os.path.join(folder, 'x.osm.pbf'))
    monkeypatch.setattr(osm, 'extract_areas', fake_extract)
    for role in region.ROLES:
        osm_layer = [l for l in r.layers(role, zone='x', cache_dir=str(tmp_path)) if l.kind == 'osm'][0]
        got = osm_layer.fetch((-5, -5, 5, 5))
        assert len(got) == 1
    assert len(calls) == 1 and calls[0] == set(r.osm_filters())      # one pass, every filter
    assert len(r.osm_filters()) == 4


# ------------------------------------------------------------ WFS layers

class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, features):
        self.features, self.params, self.headers = features, [], {}

    def get(self, url, params=None, timeout=None):
        self.params.append(params)
        return FakeResponse({'features': self.features})


def feature(geom, **props):
    return {'type': 'Feature', 'geometry': shapely.geometry.mapping(geom), 'properties': props}


def test_wfs_layer_cql_where_and_dates():
    spec = {'kind': 'wfs', 'url': 'http://wfs', 'typename': 'x:y', 'geometry': 'geom', 'id': 'cid',
            'date': 'built', 'cql': "nature='P'", 'where': {'sub': ['a']}}
    l = layers.build(spec, crs=2154)
    s = FakeSession([feature(box(0, 0, 1, 1), cid='1', built=1991, sub='a'),
                     feature(box(2, 2, 3, 3), cid='2', built='2023-04-02T10:00:00Z', sub='a'),
                     feature(box(4, 4, 5, 5), cid='3', built=None, sub='b')])      # filtered out
    got = l.fetch((0, 0, 10, 10), session=s)
    assert [a for _, a in got] == [{'id': '1', 'date': '1991-01-01'}, {'id': '2', 'date': '2023-04-02'}]
    p = s.params[0]
    assert p['CQL_FILTER'].startswith("(nature='P') AND BBOX(geom,0,0,10,10,'EPSG:2154')")
    assert p['SRSNAME'] == 'EPSG:2154' and p['SORTBY'] == 'cid'
    assert set(p['PROPERTYNAME'].split(',')) == {'geom', 'cid', 'built', 'sub'}


class CappedSession(FakeSession):
    """A WFS that returns at most `cap` features per page, whatever COUNT asks (PDOK: 1000)."""
    def __init__(self, features, cap):
        super().__init__(features)
        self.cap = cap

    def get(self, url, params=None, timeout=None):
        self.params.append(params)
        start = int(params.get('STARTINDEX', 0))
        return FakeResponse({'features': self.features[start:start + self.cap]})


def test_wfs_layer_follows_a_server_page_cap():
    feats = [feature(box(i, 0, i + 0.5, 0.5), cid=str(i)) for i in range(250)]
    l = layers.build({'kind': 'wfs', 'url': 'http://wfs', 'typename': 't', 'id': 'cid'}, crs=2154)
    s = CappedSession(feats, cap=100)
    assert len(l.fetch((0, 0, 300, 1), session=s)) == 250
    assert [int(p['STARTINDEX']) for p in s.params] == [0, 100, 200]
    # a short page with a non-round count is the last one: no extra request
    s = CappedSession(feats[:42], cap=100)
    assert len(layers.build({'kind': 'wfs', 'url': 'http://wfs', 'typename': 't'}, crs=2154)
               .fetch((0, 0, 300, 1), session=s)) == 42 and len(s.params) == 1


def test_wfs_bbox_follows_the_crs_axis_order():
    # EPSG:3301 (Estonia) lists the northing first: the URN BBOX must be swapped
    for epsg, want in ((2154, '1,2,3,4'), (3301, '2,1,4,3')):
        l = layers.build({'kind': 'wfs', 'url': 'http://wfs', 'typename': 't'}, crs=epsg)
        s = FakeSession([])
        l.fetch((1, 2, 3, 4), session=s)
        assert s.params[0]['BBOX'] == '{},urn:ogc:def:crs:EPSG::{}'.format(want, epsg)


def test_wfs_layer_requested_in_another_crs():
    l = layers.build({'kind': 'wfs', 'url': 'http://wfs', 'typename': 't', 'srs': 4326}, crs=2154)
    lon, lat = 2.35, 48.85
    s = FakeSession([feature(shapely.Point(lon, lat).buffer(1e-4))])
    got = l.fetch((651000, 6861000, 653000, 6863000), session=s)
    assert s.params[0]['SRSNAME'] == 'EPSG:4326'
    x, y = got[0][0].centroid.coords[0]
    assert 640000 < x < 665000 and 6850000 < y < 6875000                   # back in Lambert 93


def test_wfs_service_error_is_a_layer_error():
    class Down(FakeSession):
        def get(self, url, params=None, timeout=None):
            r = FakeResponse({})
            r.status_code = 404
            return r
    l = layers.build({'kind': 'wfs', 'url': 'http://wfs', 'typename': 't'}, crs=2154)
    with pytest.raises(layers.LayerServiceError):
        l.fetch((0, 0, 1, 1), session=Down([]))


GML_PAGE = b'''<?xml version="1.0" encoding="utf-8"?>
<wfs:FeatureCollection numberReturned="1" xmlns="http://example.org/b" xmlns:gml="http://www.opengis.net/gml/3.2"
 xmlns:wfs="http://www.opengis.net/wfs/2.0"><wfs:member><Building gml:id="b1"><oid>B1</oid><beginnt>2014-11-28T12:00:00Z</beginnt><geom>
<gml:Polygon gml:id="g1" srsName="urn:ogc:def:crs:EPSG::25832" srsDimension="2"><gml:exterior><gml:LinearRing>
<gml:posList>356000 5642000 356010 5642000 356010 5642010 356000 5642000</gml:posList>
</gml:LinearRing></gml:exterior></gml:Polygon></geom></Building></wfs:member></wfs:FeatureCollection>'''


def test_wfs_layer_reads_gml():
    class GML(FakeSession):
        def get(self, url, params=None, timeout=None):
            self.params.append(params)
            r = FakeResponse(None)
            r.content = GML_PAGE
            return r
    l = layers.build({'kind': 'wfs', 'url': 'http://wfs', 'typename': 't', 'id': 'oid',
                      'output_format': 'application/gml+xml; version=3.2'}, crs=25832)
    s = GML([])
    got = l.fetch((355000, 5641000, 357000, 5643000), session=s)
    assert s.params[0]['OUTPUTFORMAT'] == 'application/gml+xml; version=3.2' and len(s.params) == 1
    assert len(got) == 1 and got[0][1]['id'] == 'B1' and got[0][0].area == pytest.approx(50)
    assert layers._gml_page(b'<wfs:FeatureCollection numberReturned="0"/>') == {'features': []}


def test_arcgis_layer_pages_on_exceeded_transfer_limit():
    feats = [feature(box(i, 0, i + 0.5, 0.5), GEOREF_ID=str(i)) for i in range(5)]

    class Paged(FakeSession):
        def get(self, url, params=None, timeout=None):
            self.params.append(params)
            start, n = int(params['resultOffset']), int(params['resultRecordCount'])
            return FakeResponse({'features': self.features[start:start + n],
                                 'properties': {'exceededTransferLimit': start + n < len(self.features)}})
    l = layers.build({'kind': 'arcgis', 'url': 'https://x/arcgis/rest/services/T/P/MapServer/11',
                      'id': 'GEOREF_ID', 'page_size': 2}, crs=31370)
    s = Paged(feats)
    got = l.fetch((0, 0, 10, 1), session=s)
    assert [a['id'] for _, a in got] == ['0', '1', '2', '3', '4']
    assert [p['resultOffset'] for p in s.params] == [0, 2, 4]
    p = s.params[0]
    assert p['geometry'] == '0,0,10,1' and p['inSR'] == p['outSR'] == 31370 and p['outFields'] == 'GEOREF_ID'


# ------------------------------------------------------------ imagery contract

def test_header_checks():
    ok = ((0, 0.2, 0, 0, 0, -0.2), 10, 10, 2154, 3, 'Byte')
    imagery.check_header('t.tif', ok, 2154, [1, 2, 3])
    with pytest.raises(ValueError, match='EPSG:4326'):
        imagery.check_header('t.tif', ok[:3] + (4326, 3, 'Byte'), 2154, [1, 2, 3])
    imagery.check_header('t.tif', ok[:3] + (9794, 3, 'Byte'), 2154, [1, 2, 3])   # Lambert 93 on RGF93 v2b
    with pytest.raises(ValueError, match='8-bit'):
        imagery.check_header('t.tif', ok[:5] + ('UInt16',), 2154, [1, 2, 3])
    with pytest.raises(ValueError, match='bands'):
        imagery.check_header('t.tif', ok[:4] + (3, 'Byte'), 2154, [1, 2, 4])


# ------------------------------------------------------------ downloaded dataset

def test_download_layer_reads_by_bbox_and_downloads_once(tmp_path, monkeypatch):
    import zipfile
    src = tmp_path / 'tlm.gpkg'
    gpd.GeoDataFrame({'UUID': ['a', 'b', 'c'],
                      'OBJEKTART': ['Privates Parkplatzareal', 'Gleisareal', 'Privates Parkplatzareal']},
                     geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10), box(1000, 1000, 1010, 1010)],
                     crs=2056).to_file(src, layer='tlm_areale_verkehrsareal', driver='GPKG')
    archive = tmp_path / 'tlm.gpkg.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.write(src, 'TLM.gpkg')
    import io
    import net
    calls = []
    monkeypatch.setattr(net, 'open_url', lambda url, **kw: calls.append(url) or io.BytesIO(archive.read_bytes()))
    spec = {'kind': 'download', 'url': 'https://example.org/tlm.gpkg.zip',
            'layer': 'tlm_areale_verkehrsareal', 'id': 'uuid',
            'where': {'objektart': ['Privates Parkplatzareal']}}
    dl = str(tmp_path / 'downloads')
    l = layers.build(spec, crs=2056, role='parkings', downloads_dir=dl)
    got = l.fetch((-5, -5, 50, 50))
    assert [a['id'] for _, a in got] == ['a']                # bbox + where, columns matched case-insensitively
    l2 = layers.build(spec, crs=2056, role='parkings', index=1, downloads_dir=dl)
    assert [a['id'] for _, a in l2.fetch((900, 900, 1100, 1100))] == ['c']
    assert len(calls) == 1                                   # downloaded once
    bad = layers.build(dict(spec, id='egid'), crs=2056, downloads_dir=dl)
    with pytest.raises(layers.LayerServiceError, match='no column'):
        bad.fetch((0, 0, 1, 1))


# ------------------------------------------------------------ Catastro, LOD2

def test_catastro_reads_the_municipalities_meeting_the_bbox(monkeypatch, tmp_path):
    import layers_catastro as lc
    from pyproj import Transformer

    def feed(*items):
        return ''.join('<entry><link rel="enclosure" href="{}" type="x"/>'
                       '<georss:polygon>{}</georss:polygon></entry>'.format(h, p) for h, p in items)
    national = feed(('http://c/41/atom_41.xml', ' 37.0\t-6.5\t37.0\t-5.0\t38.0\t-5.0\t38.0\t-6.5\t37.0\t-6.5'),
                    ('http://c/02/atom_02.xml', '38.0 -2.9 38.0 -0.9 39.4 -0.9 39.4 -2.9 38.0 -2.9'))
    province = feed(('https://c/41/41900-SEVILLA/A.zip', '37.30 -6.05 37.30 -5.90 37.45 -5.90 37.45 -6.05 37.30 -6.05'),
                    ('https://c/41/41038-DOS HERMANAS/B.zip', '37.20 -5.95 37.20 -5.85 37.29 -5.85 37.29 -5.95 37.20 -5.95'))
    assert [h for h, _ in lc.entries(province)][1].endswith('DOS HERMANAS/B.zip')
    feeds = {'http://c/feed.xml': national, 'http://c/41/atom_41.xml': province}
    asked, loaded = [], []
    layer = region.load_region({'region': 'es', 'downloads_dir': str(tmp_path)}).layers('buildings', zone='ES618')[0]
    assert layer.kind == 'catastro-atom'
    layer.feed = 'http://c/feed.xml'
    x, y = Transformer.from_crs(4326, 25830, always_xy=True).transform(-5.98, 37.38)
    monkeypatch.setattr(layer, '_get', lambda url, path=None: asked.append(url) or feeds[url])
    monkeypatch.setattr(layer, '_load', lambda url: loaded.append(url) or (
        np.asarray([box(x, y, x + 10, y + 10)], dtype=object), [{'id': 'b1', 'date': None}],
        shapely.STRtree(np.asarray([box(x, y, x + 10, y + 10)], dtype=object))))
    got = layer.fetch((x - 50, y - 50, x + 50, y + 50))
    assert [a['id'] for _, a in got] == ['b1'] and loaded == ['https://c/41/41900-SEVILLA/A.zip']
    assert layer.fetch((x + 100, y + 100, x + 200, y + 200)) == [] and len(asked) == 2 and len(loaded) == 1


def test_ee_profile_imputes_the_tilt():
    r = region.load_region({'region': 'ee'})
    assert r.dsm_primary == 'lod2' and r.dsm_fallback is None and r.default_tilt == 20.0
    assert r.dsm_lod2['layer'] == 'hooned_lod2' and r.dsm_date_column == 'lod2_date'
    assert r.download['kind'] == 'custom' and r.download['module'] == 'ee/source.py'
    assert '{sheet}' in r.download['listing']


def _gable(x0=0.0, y0=0.0, w=10.0, d=8.0, h=3.0, z0=50.0, eave=4.0):
    """3D box house, ridge along x at y0 + d/2: a south face and a north face, walls, ground."""
    P = lambda *c: shapely.Polygon(c)
    ze, zr, ym = z0 + eave, z0 + eave + h, y0 + d / 2
    x1, y1 = x0 + w, y0 + d
    return shapely.MultiPolygon([
        P((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)),                   # ground
        P((x0, y0, ze), (x1, y0, ze), (x1, ym, zr), (x0, ym, zr)),                   # south roof
        P((x0, ym, zr), (x1, ym, zr), (x1, y1, ze), (x0, y1, ze)),                   # north roof
        P((x0, y0, z0), (x1, y0, z0), (x1, y0, ze), (x0, y0, ze)),                   # wall
    ])


def test_lod2_roof_faces_tilt_and_azimuth():
    import lod2
    faces = lod2.face_planes(_gable(), z_min=50.0)
    assert len(faces) == 2                                   # ground and wall dropped
    (ps, ts, az_s), (pn, tn, az_n) = sorted(faces, key=lambda f: f[0].centroid.y)
    assert abs(ts - np.degrees(np.arctan(3 / 4))) < 1e-6 and abs(tn - ts) < 1e-6
    assert abs(az_s - 180) < 1e-6 and abs(az_n % 360) < 1e-6    # 0 = north, clockwise
    assert abs(ps.area - 40) < 1e-6


def test_lod2_measure_dominant_face_and_split():
    import geopandas as gpd
    import lod2
    p, t, a = zip(*lod2.face_planes(_gable(), z_min=50.0))
    faces = gpd.GeoDataFrame({'tilt': t, 'azimuth': a, 'date': '2019-01-01', 'building': 0}, geometry=list(p))
    polys = gpd.GeoDataFrame(geometry=[box(1, 0.5, 6, 3.5),            # south face only
                                       box(1, 2, 6, 7),                # both faces (half each)
                                       box(20, 20, 22, 22)],           # no roof
                             index=[10, 11, 12], crs=3301)
    one = lod2.measure(polys, faces, split=False, date_col='lod2_date')
    assert list(one['parent_id']) == [10, 11, 12] and list(one['status']) == ['ok', 'ok', 'no_data']
    assert abs(one['azimuth'].iloc[0] - 180) < 1e-6 and one['lod2_date'].iloc[0] == '2019-01-01'
    two = lod2.measure(polys, faces, split=True, date_col='lod2_date')
    parts = two[two['parent_id'] == 11]
    assert len(parts) == 2 and abs(parts.geometry.area.sum() - 25) < 1e-6
    assert sorted(np.round(parts['azimuth'] % 360)) == [0, 180]
