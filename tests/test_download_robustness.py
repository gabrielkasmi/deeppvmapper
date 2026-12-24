"""Tests of the download robustness fixes: lighter imagery circuit breaker,
resumed chunked cuts (IncompleteRead), silent-cut detection on resume
(Content-Range), .part kept on network failure, per-tile tolerance in
fetch_all, and _work kept on partial downloads.

No network: net.open_url / net.save are mocked (conftest also blocks sockets).

    python -m pytest -q tests/test_download_robustness.py
"""
import http.client
import io
import os
import sys
import types
import urllib.error

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'src'))

import net  # noqa: E402
from sources import fetch  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_breakers():
    net._breakers.clear()
    yield
    net._breakers.clear()


def test_imagery_circuit_threshold_lighter():
    url = 'http://imagery.example.org/tile.tif'
    for _ in range(3):
        net.circuit_result(url, False)
    # 3 failures: open for API queries (default), still closed for imagery
    with pytest.raises(RuntimeError, match='circuit open'):
        net.circuit_check(url)
    net.circuit_check(url, net.CIRCUIT_FAILURES_IMAGERY)   # does not raise
    for _ in range(net.CIRCUIT_FAILURES_IMAGERY - 3):
        net.circuit_result(url, False)
    with pytest.raises(RuntimeError, match='circuit open'):
        net.circuit_check(url, net.CIRCUIT_FAILURES_IMAGERY)


def test_circuit_success_closes():
    url = 'http://imagery.example.org/tile.tif'
    for _ in range(5):
        net.circuit_result(url, False)
    net.circuit_result(url, True)
    net.circuit_check(url)   # does not raise


def test_circuit_ignores_http_answers_counts_network_errors(monkeypatch):
    """R1: any HTTP answer (even a 500) means the host is alive and does NOT
    count towards the circuit; only network errors open it."""
    url = 'http://api.example.org/x'

    def fake_500(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, 'boom', {}, io.BytesIO(b'boom'))

    monkeypatch.setattr(net.urllib.request, 'urlopen', fake_500)
    for _ in range(5):
        with pytest.raises(net.HTTPError):
            net.open_url(url, retries=0)
    net.circuit_check(url)   # 5 HTTP 500 answers: circuit still closed (host alive)

    def fake_down(req, timeout=None):
        raise OSError('connection refused')

    monkeypatch.setattr(net.urllib.request, 'urlopen', fake_down)
    for _ in range(net.CIRCUIT_FAILURES):
        with pytest.raises(RuntimeError):
            net.open_url(url, retries=0)
    with pytest.raises(RuntimeError, match='circuit open'):
        net.circuit_check(url)


class _FakeResponse:
    """Context-manager response whose read() yields chunks, then maybe cuts."""

    def __init__(self, chunks, status=200, total=None, content_range=None):
        self.chunks = list(chunks)
        self.status = status
        self.headers = {}
        if total is not None:
            self.headers['Content-Length'] = str(total)
        if content_range is not None:
            self.headers['Content-Range'] = content_range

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


def test_save_resumes_incomplete_read(tmp_path, monkeypatch):
    url = 'http://imagery.example.org/big.tif'
    calls = []

    def fake_open_url(url, **kw):
        calls.append(kw.get('headers') or {})
        if len(calls) == 1:
            # chunked cut after 3 bytes: IncompleteRead carrying the partial
            return _FakeResponse([b'ab', http.client.IncompleteRead(b'c', 1)])
        # resume: the server honours the Range header
        assert 'Range' in calls[-1]
        return _FakeResponse([b'defgh'], status=206)

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    out = tmp_path / 'big.tif'
    assert net.save(url, str(out), attempts=3) == str(out)
    assert out.read_bytes() == b'abcdefgh'
    assert len(calls) == 2


def test_save_persistent_cut_keeps_part(tmp_path, monkeypatch):
    """B1: on network failure the .part is KEPT (a rerun resumes it), not deleted."""
    url = 'http://imagery.example.org/big.tif'

    def fake_open_url(url, **kw):
        return _FakeResponse([http.client.IncompleteRead(b'ab', 1)])

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    with pytest.raises(RuntimeError, match='after 2 attempts'):
        net.save(url, str(tmp_path / 'big.tif'), attempts=2)
    assert not (tmp_path / 'big.tif').exists()
    parts = list(tmp_path.glob('big.tif.part*'))
    assert len(parts) == 1 and parts[0].read_bytes() == b'ab'   # kept for resume


def test_save_resume_silent_cut_retried_with_content_range(tmp_path, monkeypatch):
    """B2: on an orphan resume, a silent cut (urllib stops reading, no error)
    must NOT be mistaken for the end: Content-Range gives the total size, the
    transfer is retried with a new Range instead of renaming a truncated file."""
    monkeypatch.setattr(net, '_held_open', lambda p: False)
    target = tmp_path / 'big.tif'
    orphan = tmp_path / 'big.tif.part99'
    orphan.write_bytes(b'abcdef')          # 6 bytes already downloaded, total is 10
    calls = []

    def fake_open_url(url, **kw):
        calls.append(kw.get('headers') or {})
        if len(calls) == 1:
            # silent cut: only 2 of the 4 remaining bytes, then EOF without error
            return _FakeResponse([b'gh', b''], status=206, content_range='bytes 6-9/10')
        return _FakeResponse([b'ij'], status=206, content_range='bytes 8-9/10')

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    assert net.save('http://x/big.tif', str(target), attempts=3) == str(target)
    assert target.read_bytes() == b'abcdefghij'     # complete, not truncated at 8 bytes
    assert calls[0].get('Range') == 'bytes=6-'
    assert calls[1].get('Range') == 'bytes=8-'       # retried from where it stopped


def test_save_keeps_custom_headers_across_attempts(tmp_path, monkeypatch):
    """R2: custom headers are passed on EVERY attempt, not just the first."""
    calls = []

    def fake_open_url(url, **kw):
        calls.append(kw.get('headers') or {})
        if len(calls) == 1:
            return _FakeResponse([http.client.IncompleteRead(b'ab', 1)])   # cut: retry
        return _FakeResponse([b'cd'], status=206)

    monkeypatch.setattr(net, 'open_url', fake_open_url)
    out = tmp_path / 'a.tif'
    assert net.save('http://x/a.tif', str(out),
                    headers={'Authorization': 'Bearer x'}, attempts=2) == str(out)
    assert out.read_bytes() == b'abcd'
    assert all(c.get('Authorization') == 'Bearer x' for c in calls)
    assert calls[1].get('Range') == 'bytes=2-'


def test_held_open_fallback_without_proc(tmp_path, monkeypatch):
    """R3: without /proc (macOS), the pid suffix + liveness check decides."""
    real_listdir = os.listdir

    def fake_listdir(p):
        if p == '/proc':
            raise OSError('no /proc')
        return real_listdir(p)

    monkeypatch.setattr(os, 'listdir', fake_listdir)
    real_kill = os.kill

    def fake_kill(pid, sig):
        if pid == 999999999:
            raise ProcessLookupError('no such process')
        return real_kill(pid, sig)

    monkeypatch.setattr(os, 'kill', fake_kill)
    alive = tmp_path / 'a.tif.part{}'.format(os.getpid())   # my own pid: alive
    dead = tmp_path / 'a.tif.part999999999'                 # no such pid
    assert net._held_open(str(alive)) is True
    assert net._held_open(str(dead)) is False
    assert net._held_open(str(tmp_path / 'a.tif')) is False   # no pid suffix


def _zone(tmp_path):
    z = types.SimpleNamespace()
    z.out = str(tmp_path / 'out')
    z.crs = 31370
    os.makedirs(z.out, exist_ok=True)

    def scratch(name):
        p = os.path.join(z.out, '_work', name)
        os.makedirs(p, exist_ok=True)
        return p

    z.scratch = scratch
    return z


def _fake_finish(raw, out, name, crs):
    dst = os.path.join(out, name + '.tif')
    with open(dst, 'wb') as f:
        f.write(b'tile')
    return dst


def test_fetch_all_tolerates_failed_tiles(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, 'finish', _fake_finish)

    def fake_save(url, path, **kw):
        if 'bad' in url:
            raise RuntimeError('boom')
        if 'void' in url:
            return None      # 404: no tile at the source
        with open(path, 'wb') as f:
            f.write(b'raw')
        return path

    monkeypatch.setattr(net, 'save', fake_save)
    tiles = [fetch.Tile('good', url='http://x/good.tif'),
             fetch.Tile('bad', url='http://x/bad.tif'),
             fetch.Tile('void', url='http://x/void.tif')]
    z = _zone(tmp_path)
    with pytest.raises(fetch.PartialDownloadError) as ei:
        fetch.fetch_all(tiles, z, workers=1)
    assert [e[0] for e in ei.value.errors] == ['bad']
    assert os.path.isfile(os.path.join(z.out, 'good.tif'))   # the good tile is kept
    assert not os.path.isfile(os.path.join(z.out, 'bad.tif'))


def test_fetch_all_keeps_work_on_partial(tmp_path, monkeypatch):
    """B1: on a partial download, _work (with the .part files) is KEPT so a
    rerun can adopt and resume them."""
    monkeypatch.setattr(fetch, 'finish', _fake_finish)

    def fake_save(url, path, **kw):
        if 'bad' in url:
            with open(path + '.part1', 'wb') as f:
                f.write(b'partial')
            raise RuntimeError('boom')
        with open(path, 'wb') as f:
            f.write(b'raw')
        return path

    monkeypatch.setattr(net, 'save', fake_save)
    tiles = [fetch.Tile('good', url='http://x/good.tif'),
             fetch.Tile('bad', url='http://x/bad.tif')]
    z = _zone(tmp_path)
    with pytest.raises(fetch.PartialDownloadError):
        fetch.fetch_all(tiles, z, workers=1)
    assert os.path.isfile(os.path.join(z.out, 'good.tif'))
    assert os.path.isdir(os.path.join(z.out, '_work'))            # kept for resume
    assert list((tmp_path / 'out' / '_work').rglob('*.part*'))     # the .part survived


def test_fetch_all_no_tile_at_all_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, 'finish', _fake_finish)

    def fake_save(url, path, **kw):
        raise RuntimeError('down')

    monkeypatch.setattr(net, 'save', fake_save)
    z = _zone(tmp_path)
    with pytest.raises(RuntimeError, match='no imagery tile'):
        fetch.fetch_all([fetch.Tile('a', url='http://x/a.tif')], z, workers=1)


def test_fetch_all_complete_no_error(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, 'finish', _fake_finish)

    def fake_save(url, path, **kw):
        with open(path, 'wb') as f:
            f.write(b'raw')
        return path

    monkeypatch.setattr(net, 'save', fake_save)
    z = _zone(tmp_path)
    fetch.fetch_all([fetch.Tile('a', url='http://x/a.tif')], z, workers=1)   # no raise
    assert os.path.isfile(os.path.join(z.out, 'a.tif'))
    assert not os.path.exists(os.path.join(z.out, '_work'))   # full success: _work collected
