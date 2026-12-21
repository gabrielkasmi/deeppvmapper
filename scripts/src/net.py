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

import hashlib
import json as _json
import os
import threading
import time
import urllib.error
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


def open_url(url, data=None, headers=None, timeout=300, retries=3):
    """Response of url (urllib), retried; HTTPError for an HTTP error that stays."""
    h = {'User-Agent': USER_AGENT}
    h.update(headers or {})
    for attempt in range(retries + 1):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, data, h), timeout=timeout)
        except urllib.error.HTTPError as e:
            err = HTTPError(url, e.code, e.read())
            if not _retryable(e.code):
                raise err
        except Exception as e:      # network errors, timeouts
            err = RuntimeError('{} unavailable: {!r}'.format(url, e))
        if attempt == retries:
            raise err
        time.sleep(2 * 2 ** attempt)


def get(url, **kw):
    with open_url(url, **kw) as r:
        return r.read()


def get_json(url, data=None, **kw):
    headers = {'Accept': 'application/json'}
    if data is not None:
        data, headers['Content-Type'] = _json.dumps(data).encode(), 'application/json'
    return _json.loads(get(url, data=data, headers=headers, **kw))


def save(url, path, progress=False, **kw):
    """url streamed to path; None on HTTP 404 (nothing there); path kept when it exists."""
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = '{}.part{}'.format(path, os.getpid())      # unique: a prefetch and a run may overlap
    try:
        with open_url(url, **kw) as r, open(tmp, 'wb') as f:
            n, t0 = 0, time.time()
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
                n += len(b)
                if progress and n % (1 << 30) < len(b):
                    print('  {}: {:.0f} GB, {:.1f} MB/s'.format(os.path.basename(path), n / 1e9,
                                                              n / 1e6 / (time.time() - t0)), flush=True)
    except HTTPError as e:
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
