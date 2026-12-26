"""Tests of run.py's end-of-run reporting (exit code) and of the effective
per-run config living outside the source tree (modifs of 2026-12-26).

    python -m pytest -q tests/test_run.py
"""
import pytest

import run


# ---------------------------------------------------------------------------
# Modif 1: _report_end — banner + exit code
# ---------------------------------------------------------------------------

def test_report_end_success(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, 'LOG_FILE', tmp_path / 'pipeline_log.txt')
    rc = run._report_end([])
    out = capsys.readouterr().out
    assert rc == 0
    assert 'Pipeline complete.' in out
    assert '[FAILED]' not in out
    assert 'Pipeline finished on' in (tmp_path / 'pipeline_log.txt').read_text()


def test_report_end_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, 'LOG_FILE', tmp_path / 'pipeline_log.txt')
    rc = run._report_end(['090', 'PL911'])
    out = capsys.readouterr().out
    assert rc == 1
    assert '[FAILED]' in out
    assert '090' in out and 'PL911' in out
    assert 'Pipeline complete.' not in out
    log = (tmp_path / 'pipeline_log.txt').read_text()
    assert 'failed zone(s): 090, PL911' in log


# ---------------------------------------------------------------------------
# Modif 2: the effective config lives outside the source tree
# ---------------------------------------------------------------------------

SOURCE_CONFIG = """\
source_images_dir : 'data/images'
temp_dir : 'temp'
outputs_dir : 'data'
region : 'fr'
downloads_dir : 'downloads'
run_classification : True
run_segmentation : True
run_aggregation : True
tiles_list:
  - "a.jp2"
"""


@pytest.fixture
def config_env(tmp_path, monkeypatch):
    """A source config.yml in tmp + an effective config path in tmp, with the
    env-driven globals of run.py neutralized."""
    source = tmp_path / 'config.yml'
    source.write_text(SOURCE_CONFIG)
    effective = tmp_path / 'run' / 'config.run.yml'
    monkeypatch.setattr(run, 'CONFIG_FILE', source)
    monkeypatch.setattr(run, 'RUN_CONFIG_FILE', effective)
    monkeypatch.setattr(run, '_active_config', None)
    monkeypatch.setattr(run, 'IMAGES_BASE', tmp_path / 'images')
    monkeypatch.setattr(run, 'TEMP_DIR', '')
    monkeypatch.setattr(run, 'OUTPUT_DIR', '')
    monkeypatch.setattr(run, 'REGION', '')
    monkeypatch.setattr(run, 'DOWNLOADS_DIR', '')
    monkeypatch.setattr(run, 'STEPS', 'all')
    return source, effective


def test_update_config_never_touches_the_source(config_env):
    source, effective = config_env
    before = source.read_text()
    run.update_config('090', '2023')
    assert source.read_text() == before                      # source untouched
    assert effective.exists()                                 # effective written
    content = effective.read_text()
    assert "source_images_dir : '" in content
    assert 'D090_2023' in content                             # the zone edit landed
    assert run.get_config_key('source_images_dir').endswith('D090_2023')


def test_each_zone_starts_from_a_fresh_copy(config_env):
    source, effective = config_env
    run.update_config('090', '2023')
    run.update_config('091', '2024')
    content = effective.read_text()
    assert 'D091_2024' in content
    assert 'D090_2023' not in content                         # no leak between zones
    assert run._config_path() == effective


def test_config_path_is_the_source_before_any_update(config_env):
    source, effective = config_env
    assert run._config_path() == source
    assert run.get_config_key('region') == 'fr'               # read from the source


def test_missing_key_still_raises(config_env):
    with pytest.raises(KeyError):
        run.set_config_key('no_such_key', 'x')
