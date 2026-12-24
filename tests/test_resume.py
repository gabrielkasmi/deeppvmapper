"""Tests of the rerun-resume contract: tile-index cache invalidation when the
source folder gains tiles, TilesTracker reconciliation of newly downloaded
tiles, and net.save adoption of orphaned .part files (held-open discriminator).

No network: net.open_url is mocked; _held_open is mocked for the save tests
(the real /proc implementation is exercised end-to-end inside a Modal sandbox).

    python -m pytest -q tests/test_resume.py
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'pipeline_components'))

import imagery  # noqa: E402
import net  # noqa: E402
import preprocessing  # noqa: E402


# ---------------------------------------------------------------------------
# Tile index cache: invalidated when the source folder gains tiles
# ---------------------------------------------------------------------------

def test_fingerprint_detects_new_tiles(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'a.tif').write_bytes(b'1')
    idx = imagery.TileIndex(str(src), 31370)
    f1 = idx._fingerprint()
    (src / 'b.tif').write_bytes(b'22')
    assert idx._fingerprint() != f1
    assert len(idx._fingerprint()) == 2


def test_index_cache_rebuilt_when_source_changes(tmp_path, monkeypatch):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'a.tif').write_bytes(b'1')
    cache = str(tmp_path / 'idx.json')
    idx = imagery.TileIndex(str(src), 31370, cache_path=cache)
    monkeypatch.setattr(idx, '_build', lambda: {'a': {'path': 'a.tif'}})
    assert idx.entries == {'a': {'path': 'a.tif'}}     # built, then cached
    (src / 'b.tif').write_bytes(b'22')                  # a tile is downloaded since
    idx2 = imagery.TileIndex(str(src), 31370, cache_path=cache)
    built = []
    monkeypatch.setattr(idx2, '_build', lambda: built.append(1) or {'a': {}, 'b': {}})
    assert 'b' in idx2.entries                          # cache rebuilt, not served stale
    assert built == [1]


def test_old_format_cache_rebuilt(tmp_path, monkeypatch):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'a.tif').write_bytes(b'1')
    cache = tmp_path / 'idx.json'
    cache.write_text(json.dumps({'a': {'path': 'a.tif'}}))   # old format: plain entries
    idx = imagery.TileIndex(str(src), 31370, cache_path=str(cache))
    built = []
    monkeypatch.setattr(idx, '_build', lambda: built.append(1) or {'a': {}})
    idx.entries
    assert built == [1]


# ---------------------------------------------------------------------------
# TilesTracker: newly downloaded tiles join as pending, states are kept
# ---------------------------------------------------------------------------

def _mock_index(monkeypatch, names):
    class FakeIndex:
        def names(self):
            return list(names)

    monkeypatch.setattr(preprocessing.imagery, 'make_index',
                        lambda configuration, region, dpt: FakeIndex())
    monkeypatch.setattr(preprocessing, 'load_region', lambda configuration: None)


def test_tracker_reconciles_new_tiles(tmp_path, monkeypatch):
    temp = tmp_path / 'temp'
    temp.mkdir()
    (temp / 'tiles_list_90.json').write_text(json.dumps({'a': True, 'b': False}))
    _mock_index(monkeypatch, ['a', 'b', 'c'])       # c downloaded since the first run
    configuration = {'source_images_dir': str(tmp_path / 'src'),
                     'temp_dir': str(temp), 'tiles_list': None}
    tracker = preprocessing.TilesTracker(configuration, '90')
    assert tracker.tiles_list == {'a': True, 'b': False, 'c': False}
    assert json.loads((temp / 'tiles_list_90.json').read_text())['c'] is False


def test_tracker_reconciliation_respects_target_subset(tmp_path, monkeypatch):
    temp = tmp_path / 'temp'
    temp.mkdir()
    (temp / 'tiles_list_90.json').write_text(json.dumps({'a': True}))
    _mock_index(monkeypatch, ['a', 'c'])
    configuration = {'source_images_dir': str(tmp_path / 'src'),
                     'temp_dir': str(temp), 'tiles_list': ['a']}
    tracker = preprocessing.TilesTracker(configuration, '90')
    assert tracker.tiles_list == {'a': True}       # c not in the target subset


# ---------------------------------------------------------------------------
# net.save: orphaned .part adoption (discriminator: held open by a local process)
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, chunks, status=200, total=None):
        self.chunks = list(chunks)
        self.status = status
        self.headers = {} if total is None else {'Content-Length': str(total)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        if not self.chunks:
            return b''
        c = self.chunks.pop(0)
        if isinstance(c, Exception):
            raise c
        return c


def test_save_adopts_orphaned_part(tmp_path, monkeypatch):
    monkeypatch.setattr(net, '_held_open', lambda p: False)   # dead process: nobody holds it
    target = tmp_path / 'big.zip'
    orphan = tmp_path / 'big.zip.part99'
    orphan.write_bytes(b'abcdef')                             # 6 bytes already downloaded
    calls = []

    def fake_open_url(url, **kw):
        calls.append(kw.get('headers') or {})
        return _Resp([b'ghij'], status=206)                   # Range honoured

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    assert net.save('http://x/big.zip', str(target), attempts=2) == str(target)
    assert target.read_bytes() == b'abcdefghij'               # orphan kept + remainder
    assert calls[0].get('Range') == 'bytes=6-'


def test_save_ignores_held_part(tmp_path, monkeypatch):
    monkeypatch.setattr(net, '_held_open', lambda p: True)     # active writer holds it
    target = tmp_path / 'big.zip'
    orphan = tmp_path / 'big.zip.part99'
    orphan.write_bytes(b'abcdef')
    calls = []

    def fake_open_url(url, **kw):
        calls.append(kw.get('headers') or {})
        return _Resp([b'0123456789'], status=200)              # no Range support

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    assert net.save('http://x/big.zip', str(target), attempts=2) == str(target)
    assert target.read_bytes() == b'0123456789'                # restarted from zero
    assert orphan.read_bytes() == b'abcdef'                    # active writer's file untouched
    assert all('Range' not in c for c in calls)


def test_save_adopts_same_pid_part(tmp_path, monkeypatch):
    monkeypatch.setattr(net, '_held_open', lambda p: False)
    target = tmp_path / 'big.zip'
    # a previous sandbox assigned the SAME pid: the orphan has exactly my tmp name
    orphan = tmp_path / ('big.zip.part%d' % os.getpid())
    orphan.write_bytes(b'abcdef')
    calls = []

    def fake_open_url(url, **kw):
        calls.append(kw.get('headers') or {})
        return _Resp([b'ghij'], status=206)

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    assert net.save('http://x/big.zip', str(target), attempts=2) == str(target)
    assert target.read_bytes() == b'abcdefghij'                # same-name orphan adopted
    assert calls[0].get('Range') == 'bytes=6-'


def test_reuse_or_reset_preserves_work(tmp_path, monkeypatch):
    sys.path.insert(0, ROOT)
    import run
    img = tmp_path / 'images' / 'D090_2024'
    (img / '_work' / 'zips').mkdir(parents=True)
    (img / '_work' / 'zips' / 'x.zip.part19').write_bytes(b'partial')
    monkeypatch.setattr(run, 'IMAGES_BASE', tmp_path / 'images')
    monkeypatch.setattr(run, 'BBOX', '')
    monkeypatch.setattr(run, 'TEMP_DIR', '')
    run.reuse_or_reset('090', '2024')
    # no raster yet, same bbox: the orphaned partial must survive for resume
    assert (img / '_work' / 'zips' / 'x.zip.part19').exists()


def test_reuse_or_reset_wipes_other_bbox(tmp_path, monkeypatch):
    sys.path.insert(0, ROOT)
    import run
    img = tmp_path / 'images' / 'D090_2024'
    (img / '_work' / 'zips').mkdir(parents=True)
    (img / '_work' / 'zips' / 'x.zip.part19').write_bytes(b'partial')
    (img / '.bbox').write_text('1,2,3,4')
    monkeypatch.setattr(run, 'IMAGES_BASE', tmp_path / 'images')
    monkeypatch.setattr(run, 'BBOX', '5,6,7,8')
    monkeypatch.setattr(run, 'TEMP_DIR', '')
    run.reuse_or_reset('090', '2024')
    assert not img.exists()   # partials of another bbox: everything dropped


# ---------------------------------------------------------------------------
# B3: _work (raw downloads in progress) is not finished imagery
# ---------------------------------------------------------------------------

def test_has_rasters_ignores_work(tmp_path):
    sys.path.insert(0, ROOT)
    import run
    img = tmp_path / 'images' / 'D090_2024'
    (img / '_work' / 'raw').mkdir(parents=True)
    (img / '_work' / 'raw' / 'tile.tif').write_bytes(b'raw')   # unfinished raw
    assert run.has_rasters(img) is False
    (img / 'tile.tif').write_bytes(b'done')                     # a finished tile
    assert run.has_rasters(img) is True


def test_index_and_fingerprint_ignore_work(tmp_path):
    src = tmp_path / 'src'
    (src / '_work' / 'raw').mkdir(parents=True)
    (src / '_work' / 'raw' / 'raw.tif').write_bytes(b'raw')
    (src / 'a.tif').write_bytes(b'1')
    idx = imagery.RasterFolderIndex(str(src), 31370)
    assert [n for n, _, _ in idx._scan()] == ['a']
    fp = idx._fingerprint()
    assert len(fp) == 1 and fp[0][0] == 'a.tif'


# ---------------------------------------------------------------------------
# B1: a definitive HTTP answer drops the .part; 404 returns None
# ---------------------------------------------------------------------------

def test_save_http_error_removes_adopted_part(tmp_path, monkeypatch):
    monkeypatch.setattr(net, '_held_open', lambda p: False)
    target = tmp_path / 'a.tif'
    (tmp_path / 'a.tif.part99').write_bytes(b'abc')     # orphan, adopted then dropped

    def fake_open_url(url, **kw):
        raise net.HTTPError(url, 403, b'forbidden')

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    with pytest.raises(net.HTTPError):
        net.save('http://x/a.tif', str(target), attempts=1)
    assert not list(tmp_path.glob('a.tif.part*'))       # adopted .part dropped
    assert not target.exists()


def test_save_404_returns_none(tmp_path, monkeypatch):
    def fake_open_url(url, **kw):
        raise net.HTTPError(url, 404, b'')

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    assert net.save('http://x/a.tif', str(tmp_path / 'a.tif'), attempts=1) is None


# ---------------------------------------------------------------------------
# R4: the tracker keeps full states; a --max-tiles subset stays in-memory
# ---------------------------------------------------------------------------

def test_tracker_update_ignores_out_of_subset_tiles(tmp_path, monkeypatch):
    temp = tmp_path / 'temp'
    temp.mkdir()
    (temp / 'tiles_list_90.json').write_text(json.dumps({'a': False, 'b': False}))
    (temp / 'raw_detection_results.json').write_text(json.dumps(['a', 'zz']))  # zz outside subset
    _mock_index(monkeypatch, ['a', 'b'])
    configuration = {'source_images_dir': str(tmp_path / 'src'),
                     'temp_dir': str(temp), 'tiles_list': None}
    tracker = preprocessing.TilesTracker(configuration, '90')
    tracker.tiles_list = {'a': False}              # --max-tiles subset (in-memory)
    tracker.update()
    assert tracker.tiles_list == {'a': True}        # zz not added
    persisted = json.loads((temp / 'tiles_list_90.json').read_text())
    assert persisted == {'a': True, 'b': False}     # full states kept in the file


def test_tracker_limit_does_not_persist_subset(tmp_path, monkeypatch):
    temp = tmp_path / 'temp'
    temp.mkdir()
    (temp / 'tiles_list_90.json').write_text(json.dumps({'a': True, 'b': True, 'c': False}))
    _mock_index(monkeypatch, ['a', 'b', 'c'])
    configuration = {'source_images_dir': str(tmp_path / 'src'),
                     'temp_dir': str(temp), 'tiles_list': None}
    tracker = preprocessing.TilesTracker(configuration, '90')
    tracker.limit(2)
    assert list(tracker.tiles_list) == ['a', 'b']
    persisted = json.loads((temp / 'tiles_list_90.json').read_text())
    assert persisted == {'a': True, 'b': True, 'c': False}   # file untouched by limit


# ---------------------------------------------------------------------------
# R6: a missing config key raises instead of silently no-op'ing
# ---------------------------------------------------------------------------

def test_set_config_key_missing_raises(tmp_path, monkeypatch):
    sys.path.insert(0, ROOT)
    import run
    cfg = tmp_path / 'config.yml'
    cfg.write_text("region : 'fr'\ntemp_dir : 'temp'\n")
    monkeypatch.setattr(run, 'CONFIG_FILE', cfg)
    run.set_config_key('temp_dir', '/tmp/x')       # existing key: works
    assert "temp_dir : '/tmp/x'" in cfg.read_text()
    with pytest.raises(KeyError):
        run.set_config_key('nonexistent_key', 'v')
