"""Imagery sources (scripts/src/sources): catalogues, fetch loop, no network."""
import io
import os
import shutil
import urllib.parse
import zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_bounds, from_origin
from shapely.geometry import box

import net
import region
import sources
from sources import files, service, zips
from sources.fetch import Tile, fetch_all, url_name
from sources.zone import Zone, newest

# Load custom source modules from regions/
import importlib.util
import os as _os

def _load_custom(name):
    path = _os.path.join(region.REGIONS_DIR, name, 'source.py')
    spec = importlib.util.spec_from_file_location('custom_{}'.format(name), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ee = _load_custom('ee')
vlaanderen = _load_custom('be-vlg')


def _tif(path, crs, bounds, size=4, bands=3, **kw):
    with rasterio.open(path, 'w', driver='GTiff', width=size, height=size, count=bands, dtype='uint8',
                       crs=crs, transform=from_bounds(*bounds, size, size), **kw) as d:
        d.write(np.full((bands, size, size), 100, 'uint8'))
    return str(path)


def _ll(crs, geom):
    tr = Transformer.from_crs(crs, 4326, always_xy=True)
    return shapely.transform(geom, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))


def _zone(tmp_path, crs, bounds, code='z', year=2025, dl=None):
    geom = _ll(crs, box(*bounds))
    out = tmp_path / 'out'
    return Zone(code, year, geom, crs, str(out), dl)


# ------------------------------------------------------------ zone, newest, fetch loop

def test_zone_cells_cover_the_zone(tmp_path):
    z = _zone(tmp_path, 28992, (121200, 487300, 123700, 488800))
    assert sorted(z.cells(1000)) == [(x, y) for x in (121000, 122000, 123000) for y in (487000, 488000)]
    assert z.for_zone({'BE33': 1, 'BE3': 2, 'z': 3}) == 3 and z.for_zone({'x': 1}) is None
    with pytest.raises(RuntimeError, match='no imagery for 2025'):
        z.for_year({2026: 'u'})
    from rasterio.crs import CRS
    assert z.in_crs(CRS.from_epsg(28992)) is z.area                        # a raster's CRS too
    assert z.in_crs(CRS.from_epsg(4326)).equals_exact(z.geom, 1e-9)


def test_newest_per_place_keeps_the_edge_tiles():
    T = lambda n, y, g, px=None: Tile(n, year=y, pixel=px, geom=g)
    zone = box(500, 500, 4010, 1500)
    tiles = [T('a24', 2024, box(0, 0, 2000, 2000)), T('a25_5cm', 2025, box(0, 0, 2000, 2000), 0.05),
             T('a25_25cm', 2025, box(0, 0, 2000, 2000), 0.25), T('a26', 2026, box(0, 0, 2000, 2000)),
             T('b22', 2022, box(2000, 0, 4000, 2000)), T('edge', 2018, box(4000, 0, 6000, 2000)),
             T('old', 2010, box(2000, 0, 4000, 2000))]
    assert [t.name for t in newest(tiles, zone, 2025, lookback=6)] == ['a25_5cm', 'b22']
    assert [t.name for t in newest(tiles, zone, 2025)] == ['a25_5cm', 'b22', 'edge']
    flights = [T('s_2025_06_01', 2025, box(0, 0, 2000, 2000)), T('s_2025_07_17', 2025, box(0, 0, 2000, 2000))]
    assert [t.name for t in newest(flights, zone, 2025)] == ['s_2025_07_17']     # the later flight


def test_url_name_from_path_or_query():
    assert url_name('https://h/a/2026_1_2_RGB.tif') == '2026_1_2_RGB.tif'
    assert url_name('https://h/dienste/dop20_download?index=0&dataset=f9-4d&file=dop_33_310_6000.tif') \
        == 'dop_33_310_6000.tif'
    assert url_name('https://h/index.php?kaardiruut=54752&dl=1&f=54752_OF_RGB_GeoTIFF_2025_07_18.zip&page_id=610') \
        == '54752_OF_RGB_GeoTIFF_2025_07_18.zip'


def test_fetch_keeps_tiles_as_delivered_and_reprojects_only_another_crs(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    same = _tif(src / 'a.tif', 'EPSG:31370', (0, 0, 100, 100), compress='jpeg')
    other = _tif(src / 'b.tif', 'EPSG:4326', (4.0, 50.0, 4.001, 50.001), size=8)
    other2 = _tif(src / 'f.tif', 'EPSG:4326', (4.001, 50.0, 4.002, 50.001), size=8)
    nocrs = _tif(src / 'c.tif', None, (0, 0, 100, 100))
    plain = _tif(src / 'e.tif', 'EPSG:31370', (0, 0, 100, 100), bands=4)
    open(src / 'c.tfw', 'w').write('25\n0\n0\n-25\n12.5\n87.5\n')
    with zipfile.ZipFile(src / 'd.zip', 'w') as zf:
        zf.write(_tif(src / 'd.tif', 'EPSG:31370', (100, 0, 200, 100)), 'sub/d.tif')
    raw = open(same, 'rb').read()

    def get(*paths):
        return lambda work: [shutil.copy(p, work) for p in paths][-1]
    z = _zone(tmp_path, 31370, (0, 0, 100, 100))
    tiles = [Tile('a', get=get(same)), Tile('b', get=get(other)), Tile('c', get=get(src / 'c.tfw', nocrs)),
             Tile('d', get=get(src / 'd.zip')), Tile('e', get=get(plain)), Tile('f', get=get(other2)), Tile('missing', get=lambda work: None)]
    fetch_all(tiles, z, workers=4)       # b and f reprojected side by side
    assert sorted(os.listdir(z.out)) == ['a.tif', 'b.jp2', 'c.tfw', 'c.tif', 'd.tif', 'e.tif', 'f.jp2']
    with rasterio.open(os.path.join(z.out, 'e.tif')) as d, rasterio.open(plain) as p:   # uncompressed: Deflate
        assert d.compression.name == 'deflate' and d.count == 4 and (d.read() == p.read()).all()
    assert open(os.path.join(z.out, 'a.tif'), 'rb').read() == raw           # byte for byte
    with rasterio.open(os.path.join(z.out, 'b.jp2')) as d:
        assert d.crs.to_epsg() == 31370 and d.count == 3
    calls = []
    fetch_all([Tile('a', get=lambda w: calls.append(1))], z)               # already there: not fetched
    assert calls == []
    with pytest.raises(RuntimeError, match='no imagery tile'):
        fetch_all([Tile('x', get=lambda w: None)], _zone(tmp_path / 'e', 31370, (0, 0, 1, 1)))


def test_net_save_404_and_cached_once(tmp_path, monkeypatch):
    calls = []

    def fake_open(url, **kw):
        calls.append(url)
        if 'missing' in url:
            raise net.HTTPError(url, 404)
        return io.BytesIO(b'data')
    monkeypatch.setattr(net, 'open_url', fake_open)
    assert net.save('http://h/missing.tif', str(tmp_path / 'm.tif')) is None and not os.listdir(tmp_path)
    p = net.cached('http://h/a.tif', str(tmp_path / 'dl'))
    assert net.cached('http://h/a.tif', str(tmp_path / 'dl')) == p and open(p, 'rb').read() == b'data'
    assert calls == ['http://h/missing.tif', 'http://h/a.tif']


def test_net_save_resumes_a_cut_download(tmp_path, monkeypatch):
    class Resp(io.BytesIO):
        def __init__(self, data, status, length):
            super().__init__(data)
            self.status, self.headers = status, {'Content-Length': str(length)}
    asked = []

    def fake_open(url, headers=None, **kw):
        asked.append((headers or {}).get('Range'))
        return Resp(b'abcd', 200, 8) if len(asked) == 1 else Resp(b'efgh', 206, 4)
    monkeypatch.setattr(net, 'open_url', fake_open)
    p = net.save('http://h/a.tif', str(tmp_path / 'a.tif'))
    assert open(p, 'rb').read() == b'abcdefgh' and asked == [None, 'bytes=4-']
    monkeypatch.setattr(net, 'open_url', lambda url, **kw: Resp(b'ab', 200, 8))       # never completes
    with pytest.raises(RuntimeError, match='2 of 8 bytes'):
        net.save('http://h/b.tif', str(tmp_path / 'b.tif'))
    # B1: on network failure the .part is KEPT — a rerun adopts it and resumes
    # via HTTP Range instead of restarting from zero.
    parts = [f for f in os.listdir(tmp_path) if f.startswith('b.tif.part')]
    assert len(parts) == 1
    assert open(os.path.join(tmp_path, parts[0]), 'rb').read() == b'ab'
    assert sorted(f for f in os.listdir(tmp_path) if not f.startswith('b.tif.part')) == ['a.tif']


def test_net_cached_folder_unzips_a_script_url(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('b.gdb/x', 'x')
    monkeypatch.setattr(net, 'open_url', lambda url, **kw: io.BytesIO(buf.getvalue()))
    d = net.cached('http://h/index.php?f=b.zip', str(tmp_path), name='lod2', folder=True)
    assert sorted(os.listdir(d)) == ['.done', 'b.gdb']


# ------------------------------------------------------------ files

def test_files_grid_skips_missing_tiles(tmp_path, monkeypatch):
    asked = []

    def fake_save(url, path, **kw):
        asked.append(url)
        if '122000' in url:
            return None           # 404: not delivered
        return _tif(path, 'EPSG:28992', (121000, 487000, 122000, 488000))
    monkeypatch.setattr(net, 'save', fake_save)
    r = region.load_region({'region': 'nl'})
    z = _zone(tmp_path, 28992, (121200, 487300, 122700, 487800), year=2026)
    fetch_all(files.tiles(r.download, z), z)
    assert sorted(os.listdir(z.out)) == ['2026_121000_487000_RGB_JPEG_hrl.tif']
    assert len(asked) == 2 and asked[0].startswith('https://basisdata.nl/bm-2026-ortho/')
    with pytest.raises(RuntimeError, match='no imagery for 2019'):
        files.tiles(r.download, _zone(tmp_path, 28992, (121200, 487300, 122700, 487800), year=2019))


def test_files_listing_newest_file_of_each_cell(tmp_path, monkeypatch):
    listing = ('<files><file name="dop10rgbi_32_356_5642_1_nw_2024.jp2"/>'
               '<file name="dop10rgbi_32_356_5642_1_nw_2022.jp2"/>'    # older flight of the same cell
               '<file name="dop10rgbi_32_356_5642_1_nw_2026.jp2"/>'    # newer than asked
               '<file name="dop10rgbi_32_357_5642_1_nw_2025.jp2"/>'
               '<file name="dop10rgbi_32_359_5642_1_nw_2025.jp2"/>'    # outside the zone
               '<file name="dop_meta.zip"/></files>')
    monkeypatch.setattr(net, 'get', lambda url, **kw: listing.encode())
    r = region.load_region({'region': 'de-nw'})
    z = _zone(tmp_path, 25832, (356200, 5642200, 357800, 5642800))
    got = files.tiles(r.download, z)
    assert sorted(t.name for t in got) == ['dop10rgbi_32_356_5642_1_nw_2024', 'dop10rgbi_32_357_5642_1_nw_2025']
    assert r.download['listing'] + 'dop10rgbi_32_357_5642_1_nw_2025.jp2' in [t.url for t in got]
    assert files.tiles(r.download, _zone(tmp_path, 25832, (356200, 5642200, 357800, 5642800), year=2020)) == []


def _pl_member(fid, year, pixel, colour, n0, e0, size=2000):
    ring = [(n0, e0), (n0, e0 + size), (n0 + size, e0 + size), (n0 + size, e0), (n0, e0)]
    pos = ' '.join('{} {}'.format(n, e) for n, e in ring)     # URN axis order: northing first
    return ('<wfs:member><gugik:S gml:id="S.{0}"><gugik:msGeometry><gml:Polygon gml:id="P.{0}" '
            'srsName="urn:ogc:def:crs:EPSG::2180"><gml:exterior><gml:LinearRing><gml:posList srsDimension="2">'
            '{4}</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></gugik:msGeometry>'
            '<gugik:akt_rok>{1}</gugik:akt_rok><gugik:piksel>{2}</gugik:piksel><gugik:kolor>{3}</gugik:kolor>'
            '<gugik:url_do_pobrania>https://x/{0}.tif</gugik:url_do_pobrania></gugik:S></wfs:member>'
            ).format(fid, year, pixel, colour, pos)


def test_files_index_wfs_layer_per_year_newest_rgb_sheet(tmp_path, monkeypatch):
    import layers
    head = ('<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
            'xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:gugik="http://www.gugik.gov.pl">')
    by_year = {2025: [_pl_member('a25', 2025, 0.05, 'RGB', 485000, 636000)],
               2024: [_pl_member('a24', 2024, 0.25, 'RGB', 485000, 636000),
                      _pl_member('a24cir', 2024, 0.25, 'CIR', 485000, 636000)],
               2022: [_pl_member('a22', 2022, 0.25, 'RGB', 485000, 636000),
                      _pl_member('b22', 2022, 0.25, 'RGB', 485000, 638000)]}

    class Resp:
        def __init__(self, code, content):
            self.status_code, self.content = code, content

    class Session:
        headers = {}

        def get(self, url, params=None, timeout=None):
            y = int(params['TYPENAMES'][-4:])
            if y not in by_year and y != 2023:
                return Resp(400, b'<ows:ExceptionReport/>')
            return Resp(200, (head + ''.join(by_year.get(y, [])) + '</wfs:FeatureCollection>').encode())
    monkeypatch.setattr(layers.requests, 'Session', Session)
    spec = region.load_region({'region': 'pl'}).download
    z = _zone(tmp_path, 2180, (636500, 485500, 639500, 486500))
    got = files.tiles(spec, z)
    assert sorted(t.name for t in got) == ['a25', 'b22']
    assert {t.name: (t.year, t.pixel) for t in got}['a25'] == (2025, 0.05)


def test_files_index_arcgis_url_field_of_the_year(tmp_path, monkeypatch):
    import layers
    feats = {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': box(600000, 4500000, 601000, 4501000).__geo_interface__,
         'properties': {'aerial_2023_tif': 'https://h/950670_sw.zip'}},
        {'type': 'Feature', 'geometry': box(610000, 4500000, 611000, 4501000).__geo_interface__,
         'properties': {'aerial_2023_tif': None}}]}
    asked = []

    class Resp:
        status_code = 200

        def json(self):
            return feats

    class Session:
        headers = {}

        def get(self, url, params=None, timeout=None):
            asked.append(params)
            return Resp()
    monkeypatch.setattr(layers.requests, 'Session', Session)
    spec = region.load_region({'region': 'us-ct'}).download
    z = _zone(tmp_path, 6347, (600200, 4500200, 611800, 4500800), year=2023)
    got = files.tiles(spec, z)
    assert [(t.name, t.url) for t in got] == [('950670_sw', 'https://h/950670_sw.zip')]
    assert asked[0]['outFields'] == 'aerial_2023_tif'


def test_files_index_download_layer_and_zipped_tile_in_another_crs(tmp_path, monkeypatch):
    tile = tmp_path / 'oq25_19T0.zip'
    with zipfile.ZipFile(tile, 'w') as zf:
        zf.write(_tif(tmp_path / '19T0.tif', 'EPSG:6348', (330000, 4690000, 331500, 4691500), size=8), '19T0.tif')
    idx = tmp_path / '_index'
    idx.mkdir()
    gpd.GeoDataFrame({'URL': [tile.as_uri(), 'file:///other.zip']},
                     geometry=[box(330000, 4690000, 331500, 4691500), box(340000, 4690000, 341500, 4691500)],
                     crs=6348).to_file(idx / 'COQ.shp')
    with zipfile.ZipFile(tmp_path / 'COQ.zip', 'w') as zf:
        for f in idx.iterdir():
            zf.write(f, f.name)
    real_open = net.open_url
    monkeypatch.setattr(net, 'open_url', lambda url, **kw: open(urllib.parse.urlparse(url).path, 'rb')
                        if url.startswith('file:') else real_open(url, **kw))
    spec = {'kind': 'files', 'catalog': 'index', 'index': {'kind': 'download', 'url': (tmp_path / 'COQ.zip').as_uri()},
            'url_field': 'URL'}
    z = _zone(tmp_path, 6347, (330500 + 0, 4690500, 331000, 4691000), dl=str(tmp_path / 'dl'))
    z.geom = _ll(6348, box(330500, 4690500, 331000, 4691000))
    fetch_all(files.tiles(spec, z), z)
    assert os.listdir(z.out) == ['oq25_19T0.jp2']          # zone 19N tile reprojected to 18N (working CRS)


# ------------------------------------------------------------ service

def test_service_wcs_one_getcoverage_per_cell(tmp_path, monkeypatch):
    asked = []

    def fake_save(url, path, **kw):
        asked.append(urllib.parse.unquote(url))
        if 'X(149250,149500)' in urllib.parse.unquote(url):
            return None           # 404: outside the coverage
        if 'Y(170250,170500)' in urllib.parse.unquote(url):
            raise net.HTTPError(url, 500, b'... Unable to read a coverage ...')
        return _tif(path, 'EPSG:31370', (149000, 170000, 149250, 170250), compress='deflate')
    monkeypatch.setattr(net, 'save', fake_save)
    spec = region.load_region({'region': 'be-bru'}).download
    z = _zone(tmp_path, 31370, (149010, 170010, 149490, 170260), year=2024)
    fetch_all(service.tiles(spec, z), z)
    assert sorted(os.listdir(z.out)) == ['urbisgrid__Ortho2024EO_149000_170000.tif']
    assert len(asked) == 4 and 'coverageId=urbisgrid__Ortho2024EO' in asked[0]
    assert 'subset=X(149000,149250)&subset=Y(170000,170250)' in asked[0]
    assert 'rangesubset=RED_BAND,GREEN_BAND,BLUE_BAND' in asked[0] and 'compression=Deflate' in asked[0]
    with pytest.raises(RuntimeError, match='no imagery for 2019'):
        service.tiles(spec, _zone(tmp_path, 31370, (149010, 170010, 149490, 170260), year=2019))


def test_service_wms_tiles_at_the_native_resolution_of_each_flight(tmp_path, monkeypatch):
    info = "Layer 'OI.MosaicElement'\n  Feature 2: \n    FECHA = '2025-06'\n    RESOLUCION = '0.15'\n"
    assert service.parse_info(info, 'RESOLUCION', 'FECHA') == (0.15, '2025-06')
    assert service.parse_info('no feature', 'RESOLUCION', 'FECHA') == (None, None)

    def fake_get(url, **kw):    # GetFeatureInfo: 15 cm west of x = 1200, else nothing
        x = float(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)['BBOX'][0].split(',')[0])
        return (info if x < 1200 else 'no feature').encode()
    asked = []

    def fake_save(url, path, **kw):    # GetMap: an uncompressed GeoTIFF of the asked bbox and size
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        b = [float(v) for v in q['BBOX'][0].split(',')]
        w = int(q['WIDTH'][0])
        asked.append(w)
        return _tif(path, 'EPSG:25830', b, size=w)
    monkeypatch.setattr(net, 'get', fake_get)
    monkeypatch.setattr(net, 'save', fake_save)
    spec = region.load_region({'region': 'es'}).download
    z = _zone(tmp_path, 25830, (700, 100, 1300, 500))     # cells x 600 and 1200
    got = service.tiles(spec, z)
    fetch_all(got, z)
    assert sorted(os.listdir(z.out)) == ['1200_0.tif', '600_0.tif'] and sorted(asked) == [2400, 4000]
    assert sorted(((t.year, t.pixel) for t in got), key=str) == [(2025, 0.15), (None, 0.25)]
    with rasterio.open(os.path.join(z.out, '600_0.tif')) as src:
        assert src.width == 4000 and abs(src.res[0] - 0.15) < 1e-9 and src.compression.name == 'deflate'


# ------------------------------------------------------------ zip-index

def test_zip_index_whole_zip_by_raster_extent_and_zone_prefix(tmp_path, monkeypatch):
    # a province zip without tile index: two tiles (Lambert 72) with world files, no CRS
    src = tmp_path / 'PROV_LIEGE.zip'
    with zipfile.ZipFile(src, 'w') as zf:
        zf.writestr('Conditions.html', 'x')
        for i, x in enumerate((234000, 240000)):
            with rasterio.open(tmp_path / 't.tif', 'w', driver='GTiff', width=4, height=4, count=3, dtype='uint8',
                               transform=from_origin(x, 149000, 250, 250)) as d:
                d.write(np.zeros((3, 4, 4), 'uint8'))
            zf.write(tmp_path / 't.tif', 'planche/t{}.tif'.format(i))
            zf.writestr('planche/t{}.tfw'.format(i), '250\n0\n0\n-250\n{}\n{}\n'.format(x + 125, 149000 - 125))
    saved = []
    monkeypatch.setattr(net, 'cached', lambda url, folder, **kw: saved.append(url) or str(src))
    spec = {'urls': {2026: {'BE33': 'http://x/PROV_LIEGE.zip', 'BE3': 'http://x/other.zip'}}, 'whole': True}
    z = _zone(tmp_path, 31370, (234200, 148200, 234800, 148800), code='BE332', year=2026, dl=str(tmp_path / 'dl'))
    fetch_all(zips.tiles(spec, z), z)
    assert saved == ['http://x/PROV_LIEGE.zip'] and sorted(os.listdir(z.out)) == ['t0.tfw', 't0.tif']
    z.downloads_dir = None
    with pytest.raises(RuntimeError, match='no downloads_dir'):
        zips.tiles(spec, z)


def test_zip_index_remote_zip_with_its_tile_index(tmp_path, monkeypatch):
    rows = [(box(x, 4500000, x + 1000, 4501000), 't{}'.format(i)) for i, x in enumerate((600000, 601000, 610000))]
    d = tmp_path / '_idx'
    d.mkdir()
    gpd.GeoDataFrame({'Image': [n for _, n in rows]}, geometry=[g for g, _ in rows], crs=32618).to_file(d / 'idx.shp')
    src = tmp_path / 'boro.zip'
    with zipfile.ZipFile(src, 'w') as zf:
        for f in d.iterdir():
            zf.write(f, '24_b_' + f.name)
        for g, n in rows:
            zf.write(_tif(tmp_path / (n + '.tif'), 'EPSG:32618', g.bounds), n + '.tif')
    monkeypatch.setattr(zips, 'remote_zip', lambda url: zipfile.ZipFile(src))
    spec = {'urls': {2024: {'36081': 'http://x/boro.zip'}}, 'name_field': 'Image', 'suffix': '.tif'}
    z = _zone(tmp_path, 32618, (600200, 4500200, 600800, 4500800), code='36081', year=2024)
    fetch_all(zips.tiles(spec, z), z)
    assert sorted(os.listdir(z.out)) == ['t0.tif']
    z.code = '36047'
    with pytest.raises(RuntimeError, match='no imagery zip for zone'):
        zips.tiles(spec, z)


# ------------------------------------------------------------ ee, vlaanderen

def test_ee_flights_of_a_sheet():
    names = ['63843_OF_RGB_ECW_2025_05_10-05_11.zip', '63843_OF_RGB_GeoTIFF_2022_06_11.zip',
             '63843_OF_RGB_GeoTIFF_2025_05_10-05_11.zip', '63844_OF_RGB_GeoTIFF_2025_05_10.zip']
    assert ee.flights(names, '63843') == [('63843_OF_RGB_GeoTIFF_2022_06_11.zip', 2022),
                                          ('63843_OF_RGB_GeoTIFF_2025_05_10-05_11.zip', 2025)]


def test_vlaanderen_orders_the_sheets_of_the_zone(tmp_path, monkeypatch):
    index = gpd.GeoDataFrame({'CODE': ['22/1N', '22/2N']},
                             geometry=[box(98000, 193000, 106000, 198000), box(106000, 193000, 114000, 198000)],
                             crs=31370)
    names = ['OMWRGB26VL_K22_LB08\\JPEG2000\\OMWRGB26VL_K221n.jp2', 'OMWRGB26VL_K22_LB08\\JPEG2000\\OMWRGB26VL_K221n.j2w',
             'OMWRGB26VL_K22_LB08\\JPEG2000\\OMWRGB26VL_K222n.jp2']
    assert vlaanderen.member(names, 'K221n') == names[0] and vlaanderen.member(names, 'K223n') is None
    ordered = []

    def fake_fetch(api, product, file_id, path, **kw):
        ordered.append(file_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with zipfile.ZipFile(path, 'w') as zf:
            for n in (names if product == 11098 else ['x/Shapefile/Kbl16.shp']):
                zf.writestr(n, b'')
        return path
    files_ = {'files': [{'name': 'OMWRGB26VL_K22_LB08.zip', 'fileId': '11098/KBL/OMWRGB26VL_K22_LB08.zip'},
                        {'name': 'OMWRGB26VL_44021_LB08.zip', 'fileId': '11098/KBL/OMWRGB26VL_44021_LB08.zip'}]}
    monkeypatch.setattr(vlaanderen, 'fetch', fake_fetch)
    monkeypatch.setattr(net, 'get_json', lambda url, data=None, **kw: files_)
    monkeypatch.setattr(gpd, 'read_file', lambda p: index)
    spec = region.load_region({'region': 'be-vlg'}).download
    z = _zone(tmp_path, 3812, (600200, 694200, 601800, 694800), year=2026, dl=str(tmp_path / 'dl'))
    got = vlaanderen.tiles(spec, z)
    assert [t.name for t in got] == ['OMWRGB26VL_K221n']
    work = z.scratch('raw')
    assert sorted(os.listdir(os.path.dirname(got[0].get(work)))) == ['OMWRGB26VL_K221n.j2w', 'OMWRGB26VL_K221n.jp2']
    assert ordered[-1] == '11098/KBL/OMWRGB26VL_K22_LB08.zip'
    with pytest.raises(RuntimeError, match='no imagery for 2019'):
        vlaanderen.tiles(spec, _zone(tmp_path, 3812, (600200, 694200, 601800, 694800), year=2019))


def test_unknown_kind_and_none(tmp_path):
    r = region.load_region({'region': 'nl'})
    r.download = {'kind': 'grid'}
    with pytest.raises(ValueError, match='unknown imagery source'):
        sources.download(r, 'x', 2026, str(tmp_path), bbox=(5, 52, 5.01, 52.01))
    r.download = {'kind': 'none'}
    with pytest.raises(RuntimeError, match='source_images_dir'):
        sources.download(r, 'x', 2026, str(tmp_path))
