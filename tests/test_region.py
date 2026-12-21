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
    monkeypatch.setattr(region.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('no download'))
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

    monkeypatch.setattr(osm, 'download', lambda url, path: open(path, 'w').close())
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
    calls = []

    class Resp:
        def __init__(self, url):
            calls.append(url)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def raise_for_status(self):
            pass
        def iter_content(self, n):
            yield archive.read_bytes()
    monkeypatch.setattr(layers.requests, 'get', lambda url, **kw: Resp(url))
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


# ------------------------------------------------------------ imagery sources

def test_grid_cells_cover_the_zone():
    import sources
    from pyproj import Transformer
    # a 2.5 x 1.5 km rectangle in RD New, given in lon/lat
    tr = Transformer.from_crs(28992, 4326, always_xy=True)
    rect = shapely.ops.transform(tr.transform, box(121200, 487300, 123700, 488800))
    cells = sources.grid_cells(rect, 28992, 1000)
    assert sorted(cells) == [(x, y) for x in (121000, 122000, 123000) for y in (487000, 488000)]


def test_grid_download_skips_missing_tiles(tmp_path, monkeypatch):
    import sources
    from pyproj import Transformer
    tr = Transformer.from_crs(28992, 4326, always_xy=True)
    geom = shapely.ops.transform(tr.transform, box(121200, 487300, 122700, 487800))
    asked = []

    def fake_stream(url, path, **kw):
        asked.append(url)
        if '122000' in url:
            return False          # 404: not delivered
        open(path, 'w').close()
        return True

    monkeypatch.setattr(sources, '_download_stream', fake_stream)
    spec = region.load_region({'region': 'nl'}).download
    sources.download_grid(spec, 28992, 2026, geom, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ['2026_121000_487000_RGB_JPEG_hrl.tif']
    assert len(asked) == 2 and asked[0].startswith('https://basisdata.nl/bm-2026-ortho/')
    with pytest.raises(RuntimeError, match='no tile URL'):
        sources.download_grid(spec, 28992, 2019, geom, str(tmp_path))


def test_wcs_download_one_getcoverage_per_cell(tmp_path, monkeypatch):
    import sources, sources_wcs
    from pyproj import Transformer
    tr = Transformer.from_crs(31370, 4326, always_xy=True)
    geom = shapely.ops.transform(tr.transform, box(149010, 170010, 149490, 170260))
    asked = []

    def fake_stream(url, path, **kw):
        asked.append(url)
        if 'X(149250,149500)' in url:
            return False          # 404: outside the coverage
        if 'Y(170250,170500)' in url:
            raise RuntimeError('HTTPError 500')     # inside the extent, no data
        open(path, 'wb').write(b'II*\x00rest')
        return True

    monkeypatch.setattr(sources, '_download_stream', fake_stream)
    monkeypatch.setattr(sources_wcs, '_no_data', lambda url: True)
    spec = region.load_region({'region': 'be-bru'}).download
    sources_wcs.download(spec, 31370, 2024, geom, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ['urbisgrid__Ortho2024EO_149000_170000.tif']
    assert len(asked) == 4 and 'coverageId=urbisgrid__Ortho2024EO' in asked[0]
    assert 'subset=X(149000,149250)&subset=Y(170000,170250)' in asked[0]
    assert 'rangesubset=RED_BAND,GREEN_BAND,BLUE_BAND' in asked[0]
    with pytest.raises(RuntimeError, match='no WCS coverage'):
        sources_wcs.download(spec, 31370, 2019, geom, str(tmp_path))


def test_grid_tile_name_from_path_or_query():
    import sources
    assert sources._tile_name('https://h/a/2026_1_2_RGB.tif') == '2026_1_2_RGB.tif'
    assert sources._tile_name('https://h/dienste/dop20_download?index=0&dataset=f9-4d&file=dop_33_310_6000.tif') \
        == 'dop_33_310_6000.tif'


def test_zip_index_whole_zip_by_raster_extent_and_zone_prefix(tmp_path, monkeypatch):
    import zipfile
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from pyproj import Transformer
    import sources_tiles as st
    # a province zip without tile index: two 1 km tiles (Lambert 72) with world files, no CRS
    src = tmp_path / 'PROV_LIEGE.zip'
    with zipfile.ZipFile(src, 'w') as zf:
        zf.writestr('Conditions.html', 'x')
        for i, x in enumerate((234000, 240000)):
            p = tmp_path / 't{}.tif'.format(i)
            with rasterio.open(p, 'w', driver='GTiff', width=4, height=4, count=3, dtype='uint8',
                               transform=from_origin(x, 149000, 250, 250)) as d:
                d.write(np.zeros((3, 4, 4), 'uint8'))
            zf.write(p, 'planche/t{}.tif'.format(i))
            zf.writestr('planche/t{}.tfw'.format(i), '250\n0\n0\n-250\n{}\n{}\n'.format(x + 125, 149000 - 125))
    saved = []
    monkeypatch.setattr(st, '_save', lambda url, path, progress=False: saved.append(url) or str(src))
    monkeypatch.setattr(st, 'conform', _copy_conform)
    tr = Transformer.from_crs(31370, 4326, always_xy=True)
    zone = shapely.ops.transform(tr.transform, box(234200, 148200, 234800, 148800))
    spec = {'urls': {2026: {'BE33': 'http://x/PROV_LIEGE.zip', 'BE3': 'http://x/other.zip'}}, 'whole': True}
    out = tmp_path / 'out'
    out.mkdir()
    st.download_zip_index(spec, 31370, [1, 2, 3], 2026, 'BE332', zone, str(out), str(tmp_path / 'dl'))
    assert saved == ['http://x/PROV_LIEGE.zip'] and sorted(os.listdir(out)) == ['t0.tif']
    with pytest.raises(RuntimeError, match='no downloads_dir'):
        st.download_zip_index(spec, 31370, [1, 2, 3], 2026, 'BE332', zone, str(out))


def test_ee_sheet_pick_newest_flight_of_the_year_or_before():
    import sources_ee
    names = ['63843_OF_RGB_ECW_2025_05_10-05_11.zip', '63843_OF_RGB_GeoTIFF_2022_06_11.zip',
             '63843_OF_RGB_GeoTIFF_2024_04_30-05_08.zip', '63843_OF_RGB_GeoTIFF_2025_05_10-05_11.zip',
             '63844_OF_RGB_GeoTIFF_2025_05_10.zip']
    assert sources_ee.pick(names, '63843', 2025) == ('63843_OF_RGB_GeoTIFF_2025_05_10-05_11.zip', 2025)
    assert sources_ee.pick(names, '63843', 2023) == ('63843_OF_RGB_GeoTIFF_2022_06_11.zip', 2022)
    assert sources_ee.pick(names, '63843', 2020) is None


def test_wms_tiles_at_the_native_resolution_of_each_flight(tmp_path, monkeypatch):
    import urllib.parse
    import rasterio
    from rasterio.transform import from_bounds
    import sources_wms
    from pyproj import Transformer
    info = "Layer 'OI.MosaicElement'\n  Feature 2: \n    FECHA = '2025-06'\n    RESOLUCION = '0.15'\n"
    assert sources_wms.parse_info(info, 'RESOLUCION', 'FECHA') == (0.15, '2025-06')
    assert sources_wms.parse_info('no feature', 'RESOLUCION', 'FECHA') == (None, None)

    def fake_get(url, **kw):    # GetFeatureInfo: 15 cm west of x = 1200, else nothing
        x = float(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)['BBOX'][0].split(',')[0])
        return 'text/plain', (info if x < 1200 else 'no feature').encode()

    asked = []

    def fake_stream(url, path, **kw):    # GetMap: a GeoTIFF of the asked bbox and size
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        b = [float(v) for v in q['BBOX'][0].split(',')]
        w, h = int(q['WIDTH'][0]), int(q['HEIGHT'][0])
        asked.append(w)
        with rasterio.open(path, 'w', driver='GTiff', width=w, height=h, count=3, dtype='uint8',
                           crs='EPSG:25830', transform=from_bounds(*b, w, h)) as dst:
            dst.write(np.full((3, h, w), 100, dtype='uint8'))
        return True

    monkeypatch.setattr(sources_wms, '_get', fake_get)
    monkeypatch.setattr(sources_wms, '_download_stream', fake_stream)
    spec = dict(region.load_region({'region': 'es'}).download, size_m=600)
    tr = Transformer.from_crs(25830, 4326, always_xy=True)
    geom = shapely.ops.transform(tr.transform, box(700, 100, 1300, 500))     # cells x 600 and 1200
    sources_wms.download(spec, 25830, 2025, geom, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ['1200_0.tif', '600_0.tif'] and sorted(asked) == [2400, 4000]
    with rasterio.open(str(tmp_path / '600_0.tif')) as src:
        assert src.width == 4000 and abs(src.res[0] - 0.15) < 1e-9 and src.compression.name == 'deflate'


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

def _pl_member(fid, year, pixel, colour, n0, e0, size=2000):
    ring = [(n0, e0), (n0, e0 + size), (n0 + size, e0 + size), (n0 + size, e0), (n0, e0)]
    pos = ' '.join('{} {}'.format(n, e) for n, e in ring)     # URN axis order: northing first
    return ('<wfs:member><gugik:S gml:id="S.{0}"><gml:boundedBy/><gugik:msGeometry><gml:Polygon>'
            '<gml:exterior><gml:LinearRing><gml:posList srsDimension="2">{4}</gml:posList></gml:LinearRing>'
            '</gml:exterior></gml:Polygon></gugik:msGeometry><gugik:akt_rok>{1}</gugik:akt_rok>'
            '<gugik:piksel>{2}</gugik:piksel><gugik:kolor>{3}</gugik:kolor>'
            '<gugik:url_do_pobrania>https://x/{0}.tif</gugik:url_do_pobrania></gugik:S></wfs:member>'
            ).format(fid, year, pixel, colour, pos)


def test_pl_sheets_parsed_and_newest_rgb_kept_per_place():
    import sources_pl
    gml = ('<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
           'xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:gugik="http://www.gugik.gov.pl">'
           + _pl_member('a24', 2024, 0.25, 'RGB', 485000, 636000)
           + _pl_member('a24cir', 2024, 0.25, 'CIR', 485000, 636000)
           + _pl_member('a25', 2025, 0.05, 'RGB', 485000, 636000)
           + _pl_member('a22', 2022, 0.25, 'RGB', 485000, 636000)
           + _pl_member('b22', 2022, 0.25, 'RGB', 485000, 638000)
           + '</wfs:FeatureCollection>').encode()
    sheets = sources_pl.parse_sheets(gml)
    assert len(sheets) == 5 and sheets[0][0]['akt_rok'] == '2024'
    assert sheets[0][1].bounds == (636000, 485000, 638000, 487000)   # x = easting
    zone = box(636500, 485500, 639500, 486500)
    ids = lambda kept: [a['url_do_pobrania'][10:-4] for a, _ in kept]
    assert ids(sources_pl.select(sheets, zone)) == ['a25', 'b22']
    assert ids(sources_pl.select(sheets, box(0, 0, 10, 10))) == []

def test_file_list_download_picks_the_cells_of_the_zone(tmp_path, monkeypatch):
    import io
    import sources_listing
    from pyproj import Transformer
    listing = ('<files><file name="dop10rgbi_32_356_5642_1_nw_2024.jp2"/>'
               '<file name="dop10rgbi_32_356_5642_1_nw_2026.jp2"/>'    # newer flight than asked: skipped
               '<file name="dop10rgbi_32_357_5642_1_nw_2025.jp2"/>'
               '<file name="dop10rgbi_32_359_5642_1_nw_2025.jp2"/>'    # outside the zone
               '<file name="dop_meta.zip"/></files>')
    saved, conformed = [], []
    monkeypatch.setattr(sources_listing.st, '_open', lambda url: io.BytesIO(listing.encode()))
    monkeypatch.setattr(sources_listing.st, '_save', lambda url, path: (saved.append(url), open(path, 'w').close(), path)[2])
    monkeypatch.setattr(sources_listing.st, 'conform',
                        lambda src, dst, crs, bands: (conformed.append(bands), open(dst, 'w').close()))
    r = region.load_region({'region': 'de-nw'})
    assert r.download['kind'] == 'file-list' and r.crs == 25832
    tr = Transformer.from_crs(25832, 4326, always_xy=True)
    geom = shapely.ops.transform(tr.transform, box(356200, 5642200, 357800, 5642800))
    sources_listing.download(r.download, r.crs, r.bands, 2025, geom, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ['dop10rgbi_32_356_5642_1_nw_2024.tif', 'dop10rgbi_32_357_5642_1_nw_2025.tif']
    assert saved[0] == r.download['listing'] + 'dop10rgbi_32_356_5642_1_nw_2024.jp2'
    assert conformed == [[1, 2, 3]] * 2
    with pytest.raises(RuntimeError, match='no file'):
        sources_listing.download(r.download, r.crs, r.bands, 2020, geom, str(tmp_path))


def test_ee_profile_imputes_the_tilt():
    r = region.load_region({'region': 'ee'})
    assert r.dsm_primary == 'lod2' and r.dsm_fallback is None and r.default_tilt == 20.0
    assert r.dsm_lod2['layer'] == 'hooned_lod2' and r.dsm_date_column == 'lod2_date'
    assert r.download['kind'] == 'ee-maaamet' and '{sheet}' in r.download['listing']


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


# ------------------------------------------------------------ US imagery sources (sources_tiles)

def _copy_conform(src, dst, crs, bands=(1, 2, 3)):
    import shutil
    shutil.copy(src, dst)
    return dst


def test_vlaanderen_orders_the_sheets_of_the_zone(tmp_path, monkeypatch):
    import zipfile
    import sources_vlaanderen as sv
    from pyproj import Transformer
    # two 1:10 000 sheets of sheet 22 (Lambert 72), the zone inside 22/1N only
    index = gpd.GeoDataFrame({'CODE': ['22/1N', '22/2N']},
                             geometry=[box(98000, 193000, 106000, 198000), box(106000, 193000, 114000, 198000)],
                             crs=31370)
    assert set(sv.subsheets(index, 3812, shapely.ops.transform(
        Transformer.from_crs(31370, 4326, always_xy=True).transform, box(99000, 194000, 101000, 195000)))) == {'K221n'}
    names = ['OMWRGB26VL_K22_LB08\\JPEG2000\\OMWRGB26VL_K221n.jp2', 'OMWRGB26VL_K22_LB08\\JPEG2000\\OMWRGB26VL_K221n.j2w',
             'OMWRGB26VL_K22_LB08\\JPEG2000\\OMWRGB26VL_K222n.jp2']
    assert sv.members(names, {'K221n'}) == names[:1]

    def fake_fetch(api, product, file_id, path, **kw):
        with zipfile.ZipFile(path, 'w') as zf:
            for n in (names if product == 11098 else ['x/Shapefile/Kbl16.shp']):
                zf.writestr(n, b'')
        return path
    files = {'files': [{'name': 'OMWRGB26VL_K22_LB08.zip', 'fileId': '11098/KBL/OMWRGB26VL_K22_LB08.zip'},
                       {'name': 'OMWRGB26VL_44021_LB08.zip', 'fileId': '11098/KBL/OMWRGB26VL_44021_LB08.zip'}]}
    got = {}
    monkeypatch.setattr(sv, 'fetch', fake_fetch)
    monkeypatch.setattr(sv, '_json', lambda url, data=None: files)
    monkeypatch.setattr(gpd, 'read_file', lambda p: index)
    monkeypatch.setattr(sv, 'cut', lambda src, cells, size, crs, prefix, out: got.update(src=src, cells=cells,
                                                                                       prefix=prefix) or len(cells))
    spec = region.load_region({'region': 'be-vlg'}).download
    zone = shapely.ops.transform(Transformer.from_crs(3812, 4326, always_xy=True).transform,
                                 box(600200, 694200, 601800, 694800))
    sv.download(spec, 3812, 2026, zone, str(tmp_path))
    assert got['prefix'] == 'OMWRGB26VL' and sorted(got['cells']) == [(600000, 694000), (601000, 694000)]
    assert len(got['src']) == 1 and got['src'][0].endswith('OMWRGB26VL_K22_LB08/JPEG2000/OMWRGB26VL_K221n.jp2')
    assert not os.path.exists(tmp_path / '_zips')
    with pytest.raises(RuntimeError, match='no orthophoto product'):
        sv.download(spec, 3812, 2019, zone, str(tmp_path))


def _index_zip(tmp_path, rows, crs, name='index'):
    """Zipped shapefile index: rows = [(geometry, {field: value})]."""
    import geopandas as gpd
    import zipfile
    d = tmp_path / ('_' + name)
    d.mkdir()
    gpd.GeoDataFrame([a for _, a in rows], geometry=[g for g, _ in rows], crs=crs).to_file(d / (name + '.shp'))
    z = tmp_path / (name + '.zip')
    with zipfile.ZipFile(z, 'w') as zf:
        for f in d.iterdir():
            zf.write(f, f.name)
    return z


def test_zip_index_extracts_only_the_tiles_of_the_zone(tmp_path, monkeypatch):
    import zipfile
    import sources_tiles as st
    from pyproj import Transformer
    # three 1 km tiles in UTM 18N, the zone covers the first one only
    rows = [(box(x, 4500000, x + 1000, 4501000), {'Image': 't{}'.format(i)})
            for i, x in enumerate((600000, 601000, 610000))]
    src = tmp_path / 'boro.zip'
    idx = _index_zip(tmp_path, rows, 32618)
    with zipfile.ZipFile(src, 'w') as zf, zipfile.ZipFile(idx) as zi:
        for n in zi.namelist():
            zf.writestr('24_b_' + n, zi.read(n))
        for i in range(3):
            zf.writestr('t{}.jp2'.format(i), b'raster')
    monkeypatch.setattr(st, 'remote_zip', lambda url: zipfile.ZipFile(src))
    monkeypatch.setattr(st, 'conform', _copy_conform)
    tr = Transformer.from_crs(32618, 4326, always_xy=True)
    zone = shapely.ops.transform(tr.transform, box(600200, 4500200, 600800, 4500800))
    out = tmp_path / 'out'
    out.mkdir()
    spec = {'urls': {2024: {'36081': 'http://x/boro.zip'}}, 'name_field': 'Image', 'suffix': '.jp2'}
    st.download_zip_index(spec, 32618, [1, 2, 3], 2024, '36081', zone, str(out))
    assert sorted(os.listdir(out)) == ['t0.tif']
    with pytest.raises(RuntimeError, match='no imagery zip for zone'):
        st.download_zip_index(spec, 32618, [1, 2, 3], 2024, '36047', zone, str(out))


def test_tile_index_downloads_the_linked_tiles_of_the_zone(tmp_path, monkeypatch):
    import zipfile
    import sources_tiles as st
    from pyproj import Transformer
    tiles = []
    for i in range(2):
        z = tmp_path / 'oq25_19T{}.zip'.format(i)
        with zipfile.ZipFile(z, 'w') as zf:
            zf.writestr('19T{}.jp2'.format(i), b'raster')
            zf.writestr('19T{}.jp2.aux.xml'.format(i), b'<x/>')
        tiles.append(z.as_uri())
    rows = [(box(330000, 4690000, 331500, 4691500), {'URL': tiles[0]}),
            (box(340000, 4690000, 341500, 4691500), {'URL': tiles[1]})]
    idx = _index_zip(tmp_path, rows, 6348)
    monkeypatch.setattr(st, 'conform', _copy_conform)
    tr = Transformer.from_crs(6348, 4326, always_xy=True)
    zone = shapely.ops.transform(tr.transform, box(330500, 4690500, 331000, 4691000))
    out = tmp_path / 'out'
    out.mkdir()
    st.download_tile_index({'index': idx.as_uri(), 'url_field': 'URL'}, 6348, [1, 2, 3], 2025, zone, str(out))
    assert sorted(os.listdir(out)) == ['oq25_19T0.tif']


def test_tile_index_from_an_arcgis_layer(tmp_path, monkeypatch):
    import io
    import json
    import zipfile
    import sources_tiles as st
    z = tmp_path / '950670_sw.zip'
    with zipfile.ZipFile(z, 'w') as zf:
        zf.writestr('950670_sw.tif', b'raster')
    feats = {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': box(-72.93, 41.30, -72.92, 41.31).__geo_interface__,
         'properties': {'aerial_2023_tif': z.as_uri()}},
        {'type': 'Feature', 'geometry': box(-72.95, 41.30, -72.94, 41.31).__geo_interface__,
         'properties': {'aerial_2023_tif': None}}]}
    asked = []
    real_open = st._open

    def fake_open(url, headers=None, **kw):
        if '/query?' in url:
            asked.append(url)
            return io.BytesIO(json.dumps(feats).encode())
        return real_open(url, headers, **kw)

    monkeypatch.setattr(st, '_open', fake_open)
    monkeypatch.setattr(st, 'conform', _copy_conform)
    out = tmp_path / 'out'
    out.mkdir()
    spec = {'index': 'https://srv/rest/services/maps/download_grids/MapServer/1',
            'url_field': 'aerial_{year}_tif', 'workers': 2}
    st.download_tile_index(spec, 6347, [1, 2, 3], 2023, box(-72.96, 41.295, -72.915, 41.315), str(out))
    assert sorted(os.listdir(out)) == ['950670_sw.tif']
    assert 'outFields=aerial_2023_tif' in asked[0] and 'MapServer/1/query' in asked[0]
    with pytest.raises(RuntimeError, match="no field 'aerial_2026_tif'"):
        st.download_tile_index(spec, 6347, [1, 2, 3], 2026, box(-72.96, 41.295, -72.915, 41.315), str(out))


def test_same_crs_accepts_an_epsg_code_written_easting_first():
    gdal = pytest.importorskip('osgeo.gdal')
    from osgeo import osr
    import sources_tiles as st
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(2180)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ds = gdal.GetDriverByName('MEM').Create('', 2, 2, 3)
    ds.SetProjection(srs.ExportToWkt())     # WKT1: AXIS Easting, Northing, as the GUGiK sheets
    assert st._same_crs(ds, 2180)
    assert not st._same_crs(ds, 2154)
