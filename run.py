#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline runner: downloads imagery and runs main.py for each zone.

Python port of run.sh. Same environment variable interface:

  DEPTS="017:2024 02A:2024"   zones to process (zone:year, space or comma
                              separated; zero-padded 3 chars, 02A/02B)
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
  MODEL_DIR=/path/to/models   legacy local weights
  WORKSPACE=/workspace        base directory for images and outputs
  CODE_DIR=/opt/deeppvmapper  code directory (default: script directory)
  CONFIG_FILE=/path/config.yml
  IMAGES_BASE=/workspace/images
  LOG_FILE=/path/pipeline_log.txt
  TILES_JSON=/path/tiles_list.json
  PROGRESS_EVERY=30           seconds between prefetch progress updates

Usage:
  python run.py [--tiles]

Cleanup policy: a zone's downloads are deleted ONLY after main.py succeeded.
On failure, images and temp are kept: rerun with the same DEPTS to resume.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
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
MODEL_DIR = os.environ.get('MODEL_DIR', '')
PROGRESS_EVERY = int(os.environ.get('PROGRESS_EVERY', '30'))

RASTER_EXT = ('.tif', '.tiff', '.jp2', '.vrt', '.img')


def log(message):
    """Print and append to the log file."""
    print(message, flush=True)
    with open(LOG_FILE, 'a') as f:
        f.write(message + '\n')


def timestamp():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


# ---------------------------------------------------------------------------
# Config file editing (replaces sed in run.sh)
# ---------------------------------------------------------------------------

def set_config_key(key, value):
    """Replace the whole 'key : value' line in CONFIG_FILE."""
    content = CONFIG_FILE.read_text()
    pattern = re.compile(rf'^{re.escape(key)}[[:space:]]*:.*$', re.MULTILINE)
    # Use a simpler pattern that works with Python re
    pattern = re.compile(rf'^{re.escape(key)}\s*:.*$', re.MULTILINE)
    replacement = f"{key} : '{value}'"
    new_content = pattern.sub(replacement, content, count=1)
    CONFIG_FILE.write_text(new_content)


def set_config_bool(key, value):
    """Set a boolean config key (unquoted True/False)."""
    content = CONFIG_FILE.read_text()
    pattern = re.compile(rf'^{re.escape(key)}\s*:.*$', re.MULTILINE)
    replacement = f"{key} : {value}"
    new_content = pattern.sub(replacement, content, count=1)
    CONFIG_FILE.write_text(new_content)


def get_config_key(key):
    """Read a config value (strip quotes)."""
    content = CONFIG_FILE.read_text()
    m = re.search(rf'^{re.escape(key)}\s*:\s*[\'"]?([^\'"\n]*)[\'"]?\s*$', content, re.MULTILINE)
    return m.group(1).strip() if m else ''


def update_tiles_list(dept):
    """Update tiles_list in CONFIG_FILE from TILES_JSON."""
    key = f'D{dept}'
    with open(TILES_JSON) as f:
        data = json.load(f)
    tiles = data.get(key, [])
    if key not in data:
        print(f'[TILES] WARNING: key {key} missing from {TILES_JSON}, tiles_list left empty.',
              file=sys.stderr)
    lines = ['tiles_list:'] + [f'  - "{t}"' for t in tiles]
    new_block = '\n'.join(lines)
    content = CONFIG_FILE.read_text()
    pattern = re.compile(r'^tiles_list:.*?(?=^\S|\Z)', re.DOTALL | re.MULTILINE)
    if pattern.search(content):
        content = pattern.sub(new_block + '\n', content, count=1)
    else:
        content = content.rstrip('\n') + '\n\n' + new_block + '\n'
    CONFIG_FILE.write_text(content)
    print(f'[TILES] {len(tiles)} tiles set for {key}.')


def update_config(dept, year, use_tiles=False):
    """Update CONFIG_FILE for the given zone."""
    set_config_key('source_images_dir', str(IMAGES_BASE / f'D{dept}_{year}'))
    if MODEL_DIR:
        set_config_key('model_dir', MODEL_DIR)
        set_config_bool('local_model', 'True')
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
    """True when the folder contains at least one raster file."""
    if not folder.is_dir():
        return False
    for ext in RASTER_EXT:
        if any(folder.rglob(f'*{ext}')):
            return True
    return False


def reuse_or_reset(dept, year):
    """Remove image/temp folders that don't match the current run."""
    img = IMAGES_BASE / f'D{dept}_{year}'
    if img.is_dir():
        bbox_file = img / '.bbox'
        if not has_rasters(img) or (bbox_file.exists() and bbox_file.read_text() != BBOX):
            print(f'[PREFETCH] D{dept}_{year}: no raster, or images of another BBOX: downloaded again.')
            shutil.rmtree(img)
    if TEMP_DIR:
        temp = Path(TEMP_DIR) / f'D{dept}_{year}'
        run_stamp = temp / '.run'
        expected = f'bbox={BBOX} max_tiles={MAX_TILES}'
        if temp.is_dir() and (not run_stamp.exists() or run_stamp.read_text() != expected):
            print(f'[PREFETCH] D{dept}_{year}: temp state of another run (BBOX / MAX_TILES), dropped.')
            shutil.rmtree(temp)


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

        if bbox_file.exists() or (img_folder.is_dir() and not BBOX):
            print(f'[PREFETCH] Images D{self.dept}_{self.year} already on disk, skipped.')
        else:
            print(f'[PREFETCH] Images D{self.dept}_{self.year}...')
            cmd = [sys.executable, str(CODE_DIR / 'download_images.py'), self.dept, self.year]
            if REGION:
                cmd += ['--region', REGION]
            if BBOX:
                cmd += [f'--bbox={BBOX}']
            if DOWNLOADS_DIR:
                cmd += ['--downloads-dir', DOWNLOADS_DIR]
            with open(self.img_log, 'w') as f:
                self.img_process = subprocess.Popen(cmd, cwd=IMAGES_BASE,
                                                    stdout=f, stderr=subprocess.STDOUT)

        # OSM prefetch (best effort)
        if TEMP_DIR:
            osm_cache = Path(TEMP_DIR) / f'D{self.dept}_{self.year}' / 'osm'
            cmd = [sys.executable, str(CODE_DIR / 'scripts' / 'src' / 'osm.py'), self.dept,
                   '--cache', str(osm_cache)]
            if REGION:
                cmd += ['--region', REGION]
            if DOWNLOADS_DIR:
                cmd += ['--downloads-dir', DOWNLOADS_DIR]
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
        else:
            print(f'[PREFETCH] ERROR images D{self.dept} - see {self.img_log}')
            log(f'FAIL D{self.dept} - image download error - {timestamp()}')
            shutil.rmtree(img_folder, ignore_errors=True)
            self.failed = True
            return False


# ---------------------------------------------------------------------------
# Main pipeline loop
# ---------------------------------------------------------------------------

def parse_depts():
    """Parse DEPTS env var into a list of (dept, year) tuples."""
    depts_raw = os.environ.get('DEPTS', '')
    if depts_raw:
        pairs = depts_raw.replace(',', ' ').split()
    else:
        pairs = ['02A:2024', '02B:2024']
    result = []
    for pair in pairs:
        if ':' in pair:
            dept, year = pair.split(':', 1)
        else:
            dept, year = pair, ''
        result.append((dept, year))
    return result


def output_tag(dept, year):
    """Output file tag: '{dept}_{year}' with dept unpadded."""
    d = dept.lstrip('0') or '0'
    return f'{d}_{year}' if year else d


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

    depts = parse_depts()
    failed_downloads = set()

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

        tag = output_tag(dept, year)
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
        elif dept in failed_downloads or (STEPS != '3' and not has_rasters(img_folder)):
            print(f'[SKIP] D{dept} download incomplete - main.py not started.')
            log(f'FAIL D{dept}_{year} - not started (incomplete download) - {timestamp()}')
        else:
            if TEMP_DIR:
                temp = Path(TEMP_DIR) / f'D{dept}_{year}'
                temp.mkdir(parents=True, exist_ok=True)
                (temp / '.run').write_text(f'bbox={BBOX} max_tiles={MAX_TILES}')

            cmd = [sys.executable, 'main.py', '--dpt', dept, '--year', year,
                   '--config', str(CONFIG_FILE)]
            if MAX_TILES:
                cmd += ['--max-tiles', MAX_TILES]
            if PROFILE == '1':
                cmd += ['--profile']

            result = subprocess.run(cmd, cwd=CODE_DIR)
            if result.returncode == 0:
                print(f'[DONE] D{dept} finished.')
                log(f'OK   D{dept}_{year} - {timestamp()}')
                if STEPS != '3' and KEEP_DATA != '1':
                    print(f'[CLEANUP] Deleting the D{dept} images...')
                    shutil.rmtree(img_folder, ignore_errors=True)
                elif KEEP_DATA == '1':
                    print(f'[KEEP] D{dept} images kept: {img_folder}')
            else:
                print(f'[ERROR] main.py failed on D{dept} - images and temp kept for resuming.')
                log(f'FAIL D{dept}_{year} - main.py error (data kept, rerun to resume) - {timestamp()}')
                print(f'[KEEP] D{dept} images kept: {img_folder}')

        # Wait for the next zone's prefetch
        if next_prefetch:
            if not next_prefetch.wait():
                failed_downloads.add(next_pair[0])

    print('========================')
    print('Pipeline complete.')
    print('========================')
    log(f'Pipeline finished on {timestamp()}')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DeepPVMapper pipeline runner')
    parser.add_argument('--tiles', action='store_true',
                        help='Restrict to the tiles listed in TILES_JSON')
    args = parser.parse_args()
    run_pipeline(use_tiles=args.tiles)
