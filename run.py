#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline runner: downloads imagery and runs main.py for each zone.

Multi-zone orchestrator (the historical run.sh is removed). Environment
variable interface:

  ZONES="017:2024 02A:2024"   zones to process (zone:year, space or comma
                              separated; zero-padded 3 chars, 02A/02B).
                              "zone:latest" or "zone" without a year: the
                              latest imagery year available is resolved
                              before the run (STAC catalogues for now).
  MAX_TILES=10                test or profiling run: only the first N tiles
  PROFILE=1                   write per-stage timings (default: 1 when MAX_TILES set)
  KEEP_DATA=1                 never delete downloaded imagery (default: 1 when MAX_TILES set)
  STEPS=3                     step 3 only (characterization + post-processing)
                              from OUTPUT_DIR/arrays_{zone}_{year}.geojson
  REGION=ch                   region profile (regions/{name}.yml or a path)
  BBOX=7.38,46.92,7.48,46.98  bbox (lon/lat) instead of the zone polygon
  DOWNLOADS_DIR=/workspace/downloads  national datasets kept across zones
  TEMP_DIR=/root/dpvm-temp    one sub-folder per zone and year
  OUTPUT_DIR=/workspace/output
  WORKSPACE=/workspace        base directory for images and outputs
  CODE_DIR=/opt/deeppvmapper  code directory (default: script directory)
  CONFIG_FILE=/path/config.yml
  RUN_CONFIG_FILE=/path/config.run.yml
                              effective per-run config (default: TEMP_DIR, then
                              OUTPUT_DIR, then the system temp dir). The tracked
                              config.yml is never modified.
  IMAGES_BASE=/workspace/images
  LOG_FILE=/path/pipeline_log.txt
  TILES_JSON=/path/tiles_list.json
  PROGRESS_EVERY=30           seconds between prefetch progress updates

Usage:
  python run.py [--tiles]

Cleanup policy: a zone's downloads are deleted ONLY after main.py succeeded.
On failure, images and temp are kept: rerun with the same ZONES to resume.

Exit code: 0 when every zone finished, 1 when at least one zone failed
(final banner [FAILED] listing them). [DONE-PARTIAL] is not a failure: the
resume state is kept and a rerun completes the missing tiles.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR / 'scripts' / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import partial                        # the .partial mark contract (scripts/src/partial.py)
from imagery import RASTER_EXT        # single definition (scripts/src/imagery.py)
from region import output_tag as _region_output_tag   # single definition (scripts/src/region.py)

CODE_DIR = Path(os.environ.get('CODE_DIR', SCRIPT_DIR))
WORKSPACE = Path(os.environ.get('WORKSPACE', '/workspace'))

CONFIG_FILE = Path(os.environ.get('CONFIG_FILE', CODE_DIR / 'config.yml'))
IMAGES_BASE = Path(os.environ.get('IMAGES_BASE', WORKSPACE / 'images'))
LOG_FILE = Path(os.environ.get('LOG_FILE', CODE_DIR / 'pipeline_log.txt'))
TILES_JSON = Path(os.environ.get('TILES_JSON', SCRIPT_DIR / 'tiles_list.json'))

MAX_TILES = os.environ.get('MAX_TILES', '')
KEEP_DATA = os.environ.get('KEEP_DATA', '1' if MAX_TILES else '0')
PROFILE = os.environ.get('PROFILE', '1' if MAX_TILES else '0')
STEPS = os.environ.get('STEPS', 'all')

TEMP_DIR = os.environ.get('TEMP_DIR', '')
OUTPUT_DIR = os.environ.get('OUTPUT_DIR', '')
REGION = os.environ.get('REGION', '')
DOWNLOADS_DIR = os.environ.get('DOWNLOADS_DIR', '')
BBOX = os.environ.get('BBOX', '')
PROGRESS_EVERY = int(os.environ.get('PROGRESS_EVERY', '30'))


def _default_run_config_file():
    """Path of the effective per-run config, OUTSIDE the source tree.

    run.py used to rewrite the tracked config.yml in place, so every sandbox
    came back with a dirty tree (and a merge pass had to restore it). The
    effective config now lives here: env RUN_CONFIG_FILE wins, then TEMP_DIR,
    then OUTPUT_DIR, then the system temp dir. main.py gets this path via
    --config; the source CONFIG_FILE is only ever read.
    """
    env = os.environ.get('RUN_CONFIG_FILE', '')
    if env:
        return Path(env)
    if TEMP_DIR:
        return Path(TEMP_DIR) / 'config.run.yml'
    if OUTPUT_DIR:
        return Path(OUTPUT_DIR) / 'config.run.yml'
    return Path(tempfile.gettempdir()) / 'deeppvmapper-config.run.yml'


RUN_CONFIG_FILE = _default_run_config_file()
_active_config = None          # None = still reading the source CONFIG_FILE


def _config_path():
    """Config file to read/edit now: the source until the first update_config,
    then the effective per-run copy (RUN_CONFIG_FILE)."""
    return _active_config or CONFIG_FILE


def _activate_run_config():
    """Copy the source config to RUN_CONFIG_FILE and switch reads/edits to it.

    Called at the top of every update_config: each zone starts from the
    pristine source, so no edit leaks from one zone to the next.
    """
    global _active_config
    RUN_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CONFIG_FILE, RUN_CONFIG_FILE)
    _active_config = RUN_CONFIG_FILE


def log(message):
    """Print and append to the log file."""
    print(message, flush=True)
    with open(LOG_FILE, 'a') as f:
        f.write(message + '\n')


def timestamp():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


# ---------------------------------------------------------------------------
# Config file editing (replaces the sed of the historical run.sh)
# ---------------------------------------------------------------------------

def _set_config_line(key, replacement):
    """Replace the whole 'key : ...' line in the active config; raise when the
    key is absent — a silent no-op would run the pipeline on the wrong
    zone/config."""
    path = _config_path()
    content = path.read_text()
    pattern = re.compile(rf'^{re.escape(key)}\s*:.*$', re.MULTILINE)
    if not pattern.search(content):
        raise KeyError(f"config key {key!r} not found in {path}")
    path.write_text(pattern.sub(replacement, content, count=1))


def set_config_key(key, value):
    """Replace the whole 'key : value' line in the active config."""
    _set_config_line(key, f"{key} : '{value}'")


def set_config_bool(key, value):
    """Set a boolean config key (unquoted True/False)."""
    _set_config_line(key, f"{key} : {value}")


def get_config_key(key):
    """Read a config value (strip quotes) from the active config."""
    content = _config_path().read_text()
    m = re.search(rf'^{re.escape(key)}\s*:\s*[\'"]?([^\'"\n]*)[\'"]?\s*$', content, re.MULTILINE)
    return m.group(1).strip() if m else ''


def update_tiles_list(dept):
    """Update tiles_list in the active config from TILES_JSON."""
    key = f'D{dept}'
    with open(TILES_JSON) as f:
        data = json.load(f)
    tiles = data.get(key, [])
    if key not in data:
        print(f'[TILES] WARNING: key {key} missing from {TILES_JSON}, tiles_list left empty.',
              file=sys.stderr)
    lines = ['tiles_list:'] + [f'  - "{t}"' for t in tiles]
    new_block = '\n'.join(lines)
    path = _config_path()
    content = path.read_text()
    pattern = re.compile(r'^tiles_list:.*?(?=^\S|\Z)', re.DOTALL | re.MULTILINE)
    if pattern.search(content):
        content = pattern.sub(new_block + '\n', content, count=1)
    else:
        content = content.rstrip('\n') + '\n\n' + new_block + '\n'
    path.write_text(content)
    print(f'[TILES] {len(tiles)} tiles set for {key}.')


def update_config(dept, year, use_tiles=False):
    """Update the effective per-run config for the given zone.

    The tracked CONFIG_FILE is never modified: a fresh copy is made in
    RUN_CONFIG_FILE first, then edited (main.py receives that copy).
    """
    _activate_run_config()
    set_config_key('source_images_dir', str(IMAGES_BASE / f'D{dept}_{year}'))
    if TEMP_DIR:
        set_config_key('temp_dir', str(Path(TEMP_DIR) / f'D{dept}_{year}'))
    if OUTPUT_DIR:
        set_config_key('outputs_dir', OUTPUT_DIR)
    if REGION:
        set_config_key('region', REGION)
    if DOWNLOADS_DIR:
        set_config_key('downloads_dir', DOWNLOADS_DIR)
    s12 = 'False' if STEPS == '3' else 'True'
    set_config_bool('run_classification', s12)
    set_config_bool('run_segmentation', s12)
    set_config_bool('run_aggregation', 'True')
    if use_tiles:
        update_tiles_list(dept)


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def has_rasters(folder):
    """True when the folder contains at least one raster file (outside _work/,
    which holds the raw downloads that fetch_all is still finishing)."""
    if not folder.is_dir():
        return False
    for ext in RASTER_EXT:
        if any('_work' not in p.parts for p in folder.rglob(f'*{ext}')):
            return True
    return False


def reuse_or_reset(dept, year):
    """Remove image/temp folders that don't match the current run."""
    img = IMAGES_BASE / f'D{dept}_{year}'
    if img.is_dir():
        bbox_file = img / '.bbox'
        if bbox_file.exists() and bbox_file.read_text() != BBOX:
            # Partials were downloaded for another area: drop everything.
            print(f'[PREFETCH] D{dept}_{year}: images of another BBOX: downloaded again.')
            shutil.rmtree(img)
        elif not has_rasters(img):
            # No completed raster yet: KEEP the folder — _work holds orphaned .part
            # partial downloads that net.save resumes (rerun contract: only redo what
            # didn't run). fetch_all skips the tiles already on disk.
            print(f'[PREFETCH] D{dept}_{year}: no raster yet — keeping partial downloads for resume.')
    if TEMP_DIR:
        temp = Path(TEMP_DIR) / f'D{dept}_{year}'
        run_stamp = temp / '.run'
        expected = f'bbox={BBOX} max_tiles={MAX_TILES}'
        if temp.is_dir() and (not run_stamp.exists() or run_stamp.read_text() != expected):
            print(f'[PREFETCH] D{dept}_{year}: temp state of another run (BBOX / MAX_TILES), dropped.')
            shutil.rmtree(temp)


def _region_args(cmd):
    """Append the --region / --downloads-dir args shared by the download and
    OSM subprocesses."""
    if REGION:
        cmd += ['--region', REGION]
    if DOWNLOADS_DIR:
        cmd += ['--downloads-dir', DOWNLOADS_DIR]
    return cmd


# ---------------------------------------------------------------------------
# Prefetch (background download of the next zone)
# ---------------------------------------------------------------------------

class Prefetch:
    """Background image + OSM download for a zone."""

    def __init__(self, dept, year):
        self.dept = dept
        self.year = year
        self.img_process = None
        self.osm_process = None
        self.img_log = Path(f'/tmp/prefetch_img_{dept}.log')
        self.osm_log = Path(f'/tmp/prefetch_osm_{dept}.log')
        self.failed = False

    def start(self):
        """Start the background downloads."""
        if STEPS == '3':
            return
        reuse_or_reset(self.dept, self.year)
        img_folder = IMAGES_BASE / f'D{self.dept}_{self.year}'
        bbox_file = img_folder / '.bbox'

        if (bbox_file.exists() or (img_folder.is_dir() and not BBOX)) \
                and not partial.is_partial(img_folder) and has_rasters(img_folder):
            # A .partial mark means the download was incomplete: re-attempt it,
            # resuming the tiles already on disk (fetch_all skips them). Without
            # rasters the folder only holds resumable partials: download, don't skip.
            print(f'[PREFETCH] Images D{self.dept}_{self.year} already on disk, skipped.')
        else:
            print(f'[PREFETCH] Images D{self.dept}_{self.year}...')
            cmd = [sys.executable, str(CODE_DIR / 'download_images.py'), self.dept, self.year]
            if BBOX:
                cmd += [f'--bbox={BBOX}']
            cmd = _region_args(cmd)
            with open(self.img_log, 'w') as f:
                self.img_process = subprocess.Popen(cmd, cwd=IMAGES_BASE,
                                                    stdout=f, stderr=subprocess.STDOUT)

        # OSM prefetch (best effort)
        if TEMP_DIR:
            osm_cache = Path(TEMP_DIR) / f'D{self.dept}_{self.year}' / 'osm'
            cmd = _region_args([sys.executable, str(CODE_DIR / 'scripts' / 'src' / 'osm.py'),
                                self.dept, '--cache', str(osm_cache)])
            with open(self.osm_log, 'w') as f:
                self.osm_process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)

    def wait(self):
        """Wait for the image download, check success, write .bbox stamp."""
        if self.img_process is None:
            return True
        print(f'[PREFETCH] Waiting for the D{self.dept} image download...')
        last_line = ''
        while self.img_process.poll() is None:
            if self.img_log.exists():
                content = self.img_log.read_text(errors='replace')
                lines = [l for l in content.replace('\r', '\n').split('\n') if l.strip()]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print(f'[PREFETCH] D{self.dept}: {last_line}')
            time.sleep(PROGRESS_EVERY)
        self.img_process.wait()

        img_folder = IMAGES_BASE / f'D{self.dept}_{self.year}'
        if self.img_process.returncode == 0 and has_rasters(img_folder):
            print(f'[PREFETCH] Images D{self.dept} OK')
            (img_folder / '.bbox').write_text(BBOX)
            return True
        if self.img_process.returncode == 3 and partial.is_partial(img_folder) and has_rasters(img_folder):
            # Partial download (download_images.py exit 3): keep what is there and
            # run the zone on the available tiles, said clearly in the logs. No
            # .bbox stamp: a rerun retries the missing tiles, resuming the others.
            missing = partial.missing_count(img_folder)
            missing_txt = f'{missing} tiles' if missing is not None else 'an unknown number of tiles'
            msg = (f'WARNING D{self.dept}_{self.year}: PARTIAL imagery - {missing_txt} failed to download; '
                   f'the partial download is kept and the zone runs on the available tiles. '
                   f'Details: {self.img_log} and {partial.path(img_folder)}. A rerun retries the missing tiles.')
            print(f'[PREFETCH] {msg}', flush=True)
            log(f'{msg} - {timestamp()}')
            return True
        print(f'[PREFETCH] ERROR images D{self.dept} - see {self.img_log}')
        log(f'FAIL D{self.dept} - image download error - {timestamp()}')
        if has_rasters(img_folder):
            # Keep the partial download for a rerun (fetch resumes the tiles on disk).
            if not partial.is_partial(img_folder):
                partial.mark_interrupted(img_folder)
            log(f'NOTE D{self.dept}_{self.year}: partial imagery kept ({img_folder}) - {timestamp()}')
        else:
            work = img_folder / '_work'
            has_partials = work.is_dir() and any(work.rglob('*.part*'))
            if has_partials:
                # No raster yet but resumable partials: keep them for the next run.
                log(f'NOTE D{self.dept}_{self.year}: partial downloads kept ({img_folder}) - {timestamp()}')
            else:
                shutil.rmtree(img_folder, ignore_errors=True)
        self.failed = True
        return False


# ---------------------------------------------------------------------------
# Main pipeline loop
# ---------------------------------------------------------------------------

def parse_zones():
    """Parse the ZONES env var into (zone, year) tuples.

    'zone:year' keeps the year as given; 'zone:latest' or 'zone' alone mark the
    year for resolution to the latest imagery available (resolve_zone_year).
    """
    raw = os.environ.get('ZONES', '')
    pairs = raw.replace(',', ' ').split() if raw else ['02A:2024', '02B:2024']
    result = []
    for pair in pairs:
        if ':' in pair:
            zone, year = pair.split(':', 1)
        else:
            zone, year = pair, ''
        result.append((zone, year))
    return result


def load_run_region():
    """Region profile as main.py will see it: the source config.yml plus the env
    overrides (REGION, DOWNLOADS_DIR) that update_config writes into the
    effective copy. Read here from the source (before any update_config) with
    the same overrides applied in memory. Single source for the region name
    and the zone normalization (output_tag, latest-year)."""
    import yaml
    from region import load_region
    configuration = yaml.safe_load(CONFIG_FILE.read_text()) or {}
    if REGION:
        configuration['region'] = REGION
    if DOWNLOADS_DIR:
        configuration['downloads_dir'] = DOWNLOADS_DIR
    return load_region(configuration)


def resolve_zone_year(zone, year, region=None):
    """Resolve a 'latest'/missing year to the latest imagery year available.

    Explicit years are returned unchanged. The resolution happens here, before
    any folder or output naming, so the rest of the pipeline only ever sees a
    concrete year. Supported sources: STAC imagery catalogues (files.py); other
    sources raise RuntimeError asking for an explicit year. `region` is the
    preloaded region profile (loaded here when not given).
    """
    if year and year.lower() != 'latest':
        return year
    import sources
    region = region or load_run_region()
    bbox = tuple(float(v) for v in BBOX.split(',')) if BBOX else None
    resolved = sources.latest_imagery_year(region, zone, bbox)
    print(f'[RUN] {zone}: no year given -> latest imagery available = {resolved}', flush=True)
    log(f'NOTE {zone}: year resolved to latest imagery available = {resolved} - {timestamp()}')
    return str(resolved)


def output_tag(dept, year, region=None):
    """Output file tag, computed exactly like main.py (region.output_tag +
    Region.normalize_zone, single definitions in scripts/src/region.py), so the
    STEPS=3 skip checks below match the files main.py writes. `region` is the
    preloaded region profile (loaded here when not given)."""
    region = region or load_run_region()
    return _region_output_tag(region.normalize_zone(dept), year, None, region.name)


def run_pipeline(use_tiles=False):
    """Main pipeline loop."""
    if not CONFIG_FILE.exists():
        print(f'ERROR: config not found: {CONFIG_FILE}', file=sys.stderr)
        sys.exit(1)
    if use_tiles and not TILES_JSON.exists():
        print(f'ERROR: --tiles given but {TILES_JSON} not found.', file=sys.stderr)
        sys.exit(1)

    IMAGES_BASE.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOG_FILE.write_text(f'Pipeline started on {timestamp()}\n')

    depts = parse_zones()
    # The region profile, loaded once: the year resolution and the output tags
    # below share it. load_run_region applies the same REGION/DOWNLOADS_DIR env
    # overrides in memory that update_config writes into the effective copy,
    # so loading it here (from the pristine source) is equivalent.
    try:
        region = load_run_region()
    except Exception as e:
        print(f'ERROR: cannot load the region profile: {e}', file=sys.stderr)
        sys.exit(1)
    # Resolve 'latest'/missing years up front: folder and output names need a
    # concrete year before the first prefetch starts. A zone that cannot be
    # resolved is logged FAIL and skipped, the other zones still run.
    resolved = []
    for zone, year in depts:
        try:
            resolved.append((zone, resolve_zone_year(zone, year, region)))
        except Exception as e:
            print(f'[RUN] {zone}: cannot resolve the year: {e}', flush=True)
            log(f'FAIL D{zone} - cannot resolve latest year ({e}) - {timestamp()}')
            failures.append(zone)
    depts = resolved
    if not depts:
        print('ERROR: no zone to run (see messages above).', file=sys.stderr)
        sys.exit(1)
    failed_downloads = set()
    failures = []          # zones with a hard failure (drives the exit code)

    # Prefetch the first zone
    prefetch = Prefetch(*depts[0])
    prefetch.start()
    if not prefetch.wait():
        failed_downloads.add(depts[0][0])

    for i, (dept, year) in enumerate(depts):
        next_pair = depts[i + 1] if i + 1 < len(depts) else None

        print('===============================')
        print(f'[RUN] D{dept}_{year}')
        print('===============================')

        update_config(dept, year, use_tiles)

        # Start prefetching the next zone
        next_prefetch = None
        if next_pair:
            next_prefetch = Prefetch(*next_pair)
            next_prefetch.start()

        tag = output_tag(dept, year, region)
        out_dir = Path(get_config_key('outputs_dir') or 'data')
        if not out_dir.is_absolute():
            out_dir = CODE_DIR / out_dir

        characteristics = out_dir / f'characteristics_{tag}.csv'
        arrays = out_dir / f'arrays_{tag}.geojson'
        img_folder = IMAGES_BASE / f'D{dept}_{year}'

        if STEPS == '3' and characteristics.exists():
            print(f'[SKIP] D{dept}_{year} already characterized.')
            log(f'SKIP D{dept}_{year} - already done - {timestamp()}')
        elif STEPS == '3' and not arrays.exists():
            print(f'[SKIP] {arrays} not found.')
            log(f'FAIL D{dept}_{year} - arrays not found - {timestamp()}')
            failures.append(dept)
        elif dept in failed_downloads or (STEPS != '3' and not has_rasters(img_folder)):
            print(f'[SKIP] D{dept} download incomplete - main.py not started.')
            log(f'FAIL D{dept}_{year} - not started (incomplete download) - {timestamp()}')
            failures.append(dept)
        else:
            if TEMP_DIR:
                temp = Path(TEMP_DIR) / f'D{dept}_{year}'
                temp.mkdir(parents=True, exist_ok=True)
                (temp / '.run').write_text(f'bbox={BBOX} max_tiles={MAX_TILES}')

            cmd = [sys.executable, 'main.py', '--dpt', dept, '--year', year,
                   '--config', str(_config_path())]
            if MAX_TILES:
                cmd += ['--max-tiles', MAX_TILES]
            if PROFILE == '1':
                cmd += ['--profile']

            result = subprocess.run(cmd, cwd=CODE_DIR)
            if result.returncode == 0:
                if partial.is_partial(img_folder):
                    # Ran on partial imagery: distinct marker (not a full success);
                    # images and resume state kept so a rerun completes only the
                    # missing tiles (download resumes, tracker reconciles).
                    missing = partial.missing_count(img_folder)
                    missing_txt = f'{missing} tiles missing' if missing is not None else 'download interrupted'
                    print(f'[DONE-PARTIAL] D{dept} finished on PARTIAL imagery ({missing_txt}).')
                    log(f'OK-PARTIAL D{dept}_{year} - {missing_txt}, state kept for resume - {timestamp()}')
                else:
                    print(f'[DONE] D{dept} finished.')
                    log(f'OK   D{dept}_{year} - {timestamp()}')
                if not partial.is_partial(img_folder) and STEPS != '3' and KEEP_DATA != '1':
                    print(f'[CLEANUP] Deleting the D{dept} images...')
                    shutil.rmtree(img_folder, ignore_errors=True)
                elif KEEP_DATA == '1' or partial.is_partial(img_folder):
                    print(f'[KEEP] D{dept} images kept: {img_folder}')
            else:
                print(f'[ERROR] main.py failed on D{dept} - images and temp kept for resuming.')
                log(f'FAIL D{dept}_{year} - main.py error (data kept, rerun to resume) - {timestamp()}')
                print(f'[KEEP] D{dept} images kept: {img_folder}')
                failures.append(dept)

        # Wait for the next zone's prefetch
        if next_prefetch:
            if not next_prefetch.wait():
                failed_downloads.add(next_pair[0])

    return _report_end(failures)


def _report_end(failures):
    """Final banner + log line; returns the process exit code.

    0 = every zone finished, 1 = at least one hard failure (banner [FAILED]
    listing the zones). [DONE-PARTIAL] zones are NOT failures: their resume
    state is kept and a rerun completes the missing tiles.
    """
    if failures:
        zones = ', '.join(str(z) for z in failures)
        print('========================')
        print(f'[FAILED] Pipeline finished with {len(failures)} failed zone(s): {zones}.')
        print('========================')
        log(f'Pipeline finished with {len(failures)} failed zone(s): {zones} - {timestamp()}')
        return 1
    print('========================')
    print('Pipeline complete.')
    print('========================')
    log(f'Pipeline finished on {timestamp()}')
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DeepPVMapper pipeline runner')
    parser.add_argument('--tiles', action='store_true',
                        help='Restrict to the tiles listed in TILES_JSON')
    args = parser.parse_args()
    sys.exit(run_pipeline(use_tiles=args.tiles) or 0)
