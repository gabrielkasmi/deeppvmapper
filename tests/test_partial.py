"""Tests of the .partial mark contract (scripts/src/partial.py): the small
text file written in the tile folder next to the rasters when a download is
partial or interrupted.

    python -m pytest -q tests/test_partial.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'src'))

import partial  # noqa: E402


def test_mark_roundtrip(tmp_path):
    folder = tmp_path / 'D090_2024'
    folder.mkdir()
    assert partial.is_partial(folder) is False
    assert partial.missing_count(folder) == 0
    partial.mark(folder, ['a.tif\thttp://x/a\tboom', 'b.tif\thttp://x/b\tboom'])
    assert partial.is_partial(folder) is True
    assert partial.missing_count(folder) == 2
    assert partial.path(folder) == str(folder / '.partial')
    partial.unmark(folder)
    assert partial.is_partial(folder) is False


def test_mark_interrupted(tmp_path):
    folder = tmp_path / 'D090_2024'
    folder.mkdir()
    partial.mark_interrupted(folder)
    assert partial.is_partial(folder) is True
    assert partial.missing_count(folder) is None      # no per-tile detail


def test_empty_folder_no_mark(tmp_path):
    assert partial.path('') is None
    assert partial.is_partial('') is False
    assert partial.missing_count('') == 0
    partial.mark('', ['x'])          # no-op, no crash
    partial.unmark('')               # no-op, no crash
