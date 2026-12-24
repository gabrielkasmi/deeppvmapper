"""
Shared pytest setup for the DeepPVMapper tests. No network, no GPU: the
online services (pypvroof DSM queries, BD TOPO WFS, OSM) are mocked.

    python -m pytest -q tests
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'scripts', 'src'),
          os.path.join(ROOT, 'scripts', 'pipeline_components')):
    if p not in sys.path:
        sys.path.insert(0, p)

# data_handlers imports cv2 for the per-tile merge; the functions tested here
# do not use it: an empty stand-in when OpenCV is not installed
try:
    import cv2  # noqa: F401
except Exception:
    sys.modules['cv2'] = types.ModuleType('cv2')


import socket  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Unit tests never reach the network (a missing fake would download real data)."""
    def guard(*a, **k):
        raise RuntimeError('network call in a unit test')
    monkeypatch.setattr(socket.socket, 'connect', guard)


class FakeResponse:
    """Fake HTTP response for mocking net.open_url: read() yields the given
    chunks (a chunk that is an exception raises it), then b''. `status` and
    `headers` mimic the urllib response object (Content-Length / Content-Range
    for the resume tests). Shared by the net.save tests of test_resume.py,
    test_download_robustness.py and test_sources.py."""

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
