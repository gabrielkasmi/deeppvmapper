# -*- coding: utf-8 -*-
"""
HTTP for every download of the pipeline (imagery, national files, OSM
extracts, zone polygons): one User-Agent, retries with backoff on network
errors, HTTP 429 and 5xx, writes through a .part file renamed when complete.

    get(url)                    -> bytes (HTTPError raised, 404 included)
    get_json(url, data=None)    -> parsed JSON (POST when data is given)
    save(url, path)             -> path, None on HTTP 404; kept when already there
    cached(url, downloads_dir)  -> local copy downloaded once, kept across zones and
                                   runs (folder=True: a folder, a zip unzipped in it)
"""

import glob
import hashlib
import http.client
import json as _json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

USER_AGENT = 'deeppvmapper'
_locks, _guard = {}, threading.Lock()


class HTTPError(RuntimeError):
    def __init__(self, url, code, body=b''):
        super().__init__('{}: HTTP {}'.format(url, code))
        self.url, self.code, self.body = url, code, body


def _retryable(code):
    return code == 429 or code >= 500


# Per-host circuit breaker: after CIRCUIT_FAILURES consecutive NETWORK failures
# (timeouts, connection errors), requests to that host fail fast
# (circuit_check raises before any network attempt) for CIRCUIT_COOLDOWN_S
# seconds; after the cooldown requests go through again and a success closes
# the circuit. Any HTTP answer means the host is alive and does NOT count
# towards the circuit (a 500 can be a normal business answer, e.g. a WCS
# "cannot read coverage" outside the coverage). A down service then costs a
# few failures plus retries after each cooldown instead of full retries on
# every tile (seen live: the Spanish Catastro ATOM feed down during the es
# test run, 5-9 min of timeouts per tile).
CIRCUIT_FAILURES = 3             # API / reference-layer queries: a degraded mode exists, fail fast
CIRCUIT_FAILURES_IMAGERY = 10    # file/imagery downloads (save): no substitute, tolerate bursts
CIRCUIT_COOLDOWN_S = 300.0
_breakers = {}       # host -> [consecutive failures, last failure timestamp]


def _host(url):
    return urllib.parse.urlsplit(url).hostname or ''


def circuit_check(url, failures=None):
    """Raise RuntimeError immediately when url's host circuit is open (no network attempt).

    failures: consecutive failures that open the circuit (default CIRCUIT_FAILURES;
    imagery downloads get CIRCUIT_FAILURES_IMAGERY through save())."""
    failures = CIRCUIT_FAILURES if failures is None else failures
    with _guard:
        st = _breakers.get(_host(url))
        if st and st[0] >= failures and time.time() - st[1] < CIRCUIT_COOLDOWN_S:
            raise RuntimeError(
                '{} unavailable: circuit open after {} consecutive failures'.format(url, st[0]))


def circuit_result(url, ok):
    """Record the outcome of one request attempt to url's host; a success closes the circuit."""
    with _guard:
        st = _breakers.setdefault(_host(url), [0, 0.0])
        if ok:
            st[0], st[1] = 0, 0.0
        else:
            st[0] += 1
            st[1] = time.time()


def open_url(url, data=None, headers=None, timeout=300, retries=3, circuit_failures=None):
    """Response of url (urllib), retried; HTTPError for an HTTP error that stays.

    Each attempt goes through the per-host circuit breaker: a host that keeps
    failing opens its circuit and subsequent attempts fail fast. circuit_failures
    sets how many consecutive failures open it (default CIRCUIT_FAILURES; save()
    passes CIRCUIT_FAILURES_IMAGERY for file downloads). Every retry is logged.
    """
    h = {'User-Agent': USER_AGENT}
    h.update(headers or {})
    for attempt in range(retries + 1):
        circuit_check(url, circuit_failures)
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, data, h), timeout=timeout)
            circuit_result(url, True)
            return r
        except urllib.error.HTTPError as e:
            err = HTTPError(url, e.code, e.read())
            retryable = _retryable(e.code)
            circuit_result(url, True)   # any HTTP answer: the host is alive
            if not retryable:
                raise err
        except Exception as e:      # network errors, timeouts
            err = RuntimeError('{} unavailable: {!r}'.format(url, e))
            circuit_result(url, False)
        if attempt == retries:
            raise err
        print('  [net] retry {}/{} after {}: {}'.format(
            attempt + 1, retries, type(err).__name__, str(err)[:160]), flush=True)
        time.sleep(2 * 2 ** attempt)


def get(url, **kw):
    with open_url(url, **kw) as r:
        return r.read()


def get_json(url, data=None, **kw):
    headers = {'Accept': 'application/json'}
    if data is not None:
        data, headers['Content-Type'] = _json.dumps(data).encode(), 'application/json'
    return _json.loads(get(url, data=data, headers=headers, **kw))


def _held_open(path):
    """True if a local process holds path open (an active writer).
    On Linux/gVisor: /proc scan, comparing both the path and its realpath
    (/workspace is a symlink to the volume root, and /proc fd targets show the
    resolved path). Without /proc (macOS): the pid suffix of the .part name plus
    a liveness check (os.kill(pid, 0)) — a live pid means 'held', which is the
    safe direction (an unrelated process after pid reuse only refuses the
    adoption, never corrupts a file)."""
    try:
        pids = os.listdir('/proc')
    except OSError:
        m = re.search(r'\.part(\d+)$', str(path))
        if not m:
            return False
        try:
            os.kill(int(m.group(1)), 0)
            return True
        except ProcessLookupError:
            return False          # dead process: orphan, safe to adopt
        except PermissionError:
            return True           # alive but not ours: treat as held
    real = os.path.realpath(path)
    for pid in pids:
        if not pid.isdigit():
            continue
        try:
            fds = os.listdir('/proc/{}/fd'.format(pid))
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink('/proc/{}/fd/{}'.format(pid, fd))
                if target == path or target == real:
                    return True
            except OSError:
                pass
    return False


def _adopt_orphan(path, tmp):
    """Adopt an orphaned .part of a previous process or sandbox (same target
    path) and return its size, so save() resumes it via HTTP Range instead of
    restarting from zero. Discriminator: a .part held open by a local process
    has an active writer (_held_open); anything not held open belongs to a dead
    process and is safe to adopt — this covers same-PID collisions between
    sandboxes, which defeat any name- or mtime-based rule. Caveat: a writer in
    ANOTHER sandbox is invisible (concurrent same-path downloads across
    sandboxes do not happen in this pipeline). Without Range support the server
    answers 200 and the download restarts from scratch, as before."""
    n = 0
    seen_nonempty = False
    for orphan in glob.glob(path + '.part*'):
        try:
            st = os.stat(orphan)
            if st.st_size > 0:
                seen_nonempty = True
            if st.st_size > n and not _held_open(orphan):
                if orphan != tmp:
                    os.replace(orphan, tmp)
                n = st.st_size
                print('  {}: resuming orphaned partial at {:.0f} MB'.format(
                    os.path.basename(path), n / 1e6), flush=True)
        except OSError:
            pass
    if seen_nonempty and n == 0:
        print('  {}: partial file(s) present but held open — not adopted'.format(
            os.path.basename(path)), flush=True)
    return n


def save(url, path, progress=False, attempts=4, circuit_failures=CIRCUIT_FAILURES_IMAGERY, **kw):
    """
    url streamed to path; None on HTTP 404 (nothing there); path kept when it
    exists. A connection cut before the announced size (urllib then just stops
    reading, no error) is resumed where it stopped (HTTP Range), else raised.
    A chunked transfer cut mid-stream (http.client.IncompleteRead) is resumed
    the same way: the bytes already read are kept and the transfer retried.
    File/imagery downloads use a lighter circuit breaker (CIRCUIT_FAILURES_IMAGERY
    by default): there is no substitute for an imagery tile, so a transient
    burst must not fail fast a whole download. On network failure the .part is
    KEPT: a rerun adopts it (_adopt_orphan) and resumes via HTTP Range.
    """
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = '{}.part{}'.format(path, os.getpid())      # unique: a prefetch and a run may overlap
    n, total, t0 = _adopt_orphan(path, tmp), None, time.time()
    base_headers = dict(kw.pop('headers', None) or {})   # kept across attempts; Range is added per attempt
    try:
        for attempt in range(attempts):
            cut = False
            headers = dict(base_headers, **({'Range': 'bytes={}-'.format(n)} if n else {}))
            with open_url(url, headers=headers, circuit_failures=circuit_failures, **kw) as r:
                status = getattr(r, 'status', 200)
                if n and status != 206:            # no range support: from the start again
                    n = 0
                if not n:
                    total = (getattr(r, 'headers', None) or {}).get('Content-Length')
                    total = int(total) if total else None
                elif status == 206:
                    # Resumed transfer: Content-Range 'bytes <start>-<end>/<total>'
                    # gives the full size — without it a silent cut (urllib just
                    # stops reading, no error) could be mistaken for the end.
                    m = re.search(r'/(\d+)\s*$', (getattr(r, 'headers', None) or {}).get('Content-Range') or '')
                    if m:
                        total = int(m.group(1))
                with open(tmp, 'ab' if n else 'wb') as f:
                    while True:
                        try:
                            b = r.read(1 << 22)
                        except http.client.IncompleteRead as e:
                            b, cut = e.partial, True      # keep the bytes read before the cut
                        if not b:
                            break
                        f.write(b)
                        n += len(b)
                        if progress and n % (1 << 30) < len(b):
                            print('  {}: {:.0f} GB, {:.1f} MB/s'.format(
                                os.path.basename(path), n / 1e9, n / 1e6 / (time.time() - t0)), flush=True)
                        if cut:
                            break
            if not cut and (total is None or n >= total):
                break
            print('  {}: connection cut at {:.0f} MB{}{}, resumed'.format(
                os.path.basename(path), n / 1e6,
                ' of {:.0f}'.format(total / 1e6) if total else '',
                ' (chunked)' if cut else ''), flush=True)
        else:
            raise RuntimeError('{}: {} of {} bytes after {} attempts'.format(url, n, total, attempts))
    except BaseException as e:
        # Definitive HTTP answer (404: nothing there, 403...): the .part is
        # useless, drop it. Network/circuit errors, exhausted attempts and
        # kills: KEEP the .part — a rerun adopts it and resumes via HTTP Range
        # instead of restarting from zero (the rerun contract).
        if isinstance(e, HTTPError):
            if os.path.exists(tmp):
                os.remove(tmp)
            if e.code == 404:
                return None
        raise
    os.replace(tmp, path)
    return path


def cached(url, downloads_dir, name=None, folder=False, progress=False):
    """
    Local copy of url in downloads_dir, downloaded by the first caller only:
    downloads_dir/name (default: a hash of the url + the file name), or with
    folder=True a folder holding the file (a zip: its content).
    """
    if not downloads_dir:
        raise RuntimeError('no downloads_dir for {}'.format(url))
    base = os.path.basename(url.split('?')[0]) or 'file'
    name = name or '{}-{}'.format(hashlib.sha1(url.encode()).hexdigest()[:12], base)
    path = os.path.join(downloads_dir, name)
    with _guard:
        lock = _locks.setdefault(path, threading.Lock())
    with lock:
        if not folder:
            if not os.path.isfile(path):
                print('downloading {} (once, into {})...'.format(url, downloads_dir), flush=True)
                if save(url, path, progress=progress) is None:
                    raise HTTPError(url, 404)
            return path
        done = os.path.join(path, '.done')
        if not os.path.isfile(done):
            print('downloading {} (once, into {})...'.format(url, downloads_dir), flush=True)
            z = os.path.join(path, base)
            if save(url, z, progress=progress) is None:
                raise HTTPError(url, 404)
            if zipfile.is_zipfile(z):            # by content: a script URL (index.php?...) too
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(path)
                os.remove(z)
            open(done, 'w').close()
        return path
