#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DETECTION PIPELINE

Single entry point. Runs in three stages for a given department:

  1. Initialization  — build auxiliary files (buildings, plants, communes) into temp/
                       Skipped if temp/ already contains them (allows resuming after crash)
  2. Classification  — in-memory tile classification, positive patches saved to temp/segmentation/
  3. Segmentation    — segment positive patches → LAMB93 polygons → temp/segmentation/ deleted
  4. Aggregation     — pypvroof characteristics + building filter → outputs written to data/

On success : temp/ is deleted.
On crash   : temp/ is kept; rerun the same command to resume from where it stopped.
Force full rerun : pass --clean to wipe temp/ before starting.
"""

import sys
import os
import shutil
sys.path.append('scripts/pipeline_components/')
sys.path.append('scripts/src/')

import warnings
import argparse
import json

import yaml
import torch

import preprocessing
import detection
import segmentation
import aggregation
import data_handlers
from timing import TIMINGS
from runtime import configure_threads

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Department identifier
#
# Treated as a string everywhere in the pipeline, never as an int: Corsica's
# two departments are "2A" / "2B" (letters, not digits), which break under
# any int() conversion or numeric comparison. The internal working form is
# unpadded (e.g. "8" not "008", "2A" not "02A") -- callers (run.sh's
# DEPTS_YEARS, zero-padded to 3 digits to leave room for future DROM codes
# 971-976) may pass a zero-padded value; normalize_dpt() strips only leading
# zeros (str.lstrip("0") never touches letters, so Corsica codes pass through
# unaffected) to recover the historical unpadded form used in filenames
# ('characteristics_8.csv', not 'characteristics_008.csv').
# ---------------------------------------------------------------------------

def normalize_dpt(raw) -> str:
    dpt = str(raw).strip().upper()
    return dpt.lstrip('0') or '0'


# ---------------------------------------------------------------------------
# Auxiliary initialization (merged from auxiliary.py)
# ---------------------------------------------------------------------------

def _initialize_auxiliary(configuration, dpt):
    """
    Generates per-department auxiliary files into temp_dir if not already present.
    Safe to call on every run — skips files that already exist.
    """
    temp_dir           = configuration.get('temp_dir')
    source_topo_dir    = configuration.get('source_topo_dir')
    source_commune_dir = configuration.get('source_commune_dir')

    buildings_path = os.path.join(temp_dir, 'buildings_locations_{}.json'.format(dpt))
    plants_path    = os.path.join(temp_dir, 'plants_locations_{}.json'.format(dpt))
    communes_path  = os.path.join(temp_dir, 'communes_{}.json'.format(dpt))

    if not os.path.exists(buildings_path):
        print('Building auxiliary: building locations...')
        with TIMINGS.stage('auxiliary/buildings'):
            buildings = data_handlers.get_buildings_locations(source_topo_dir)
            with open(buildings_path, 'w') as f:
                json.dump(buildings, f, indent=2)

    if not os.path.exists(plants_path):
        print('Building auxiliary: power plant locations...')
        with TIMINGS.stage('auxiliary/plants'):
            plants = data_handlers.get_power_plants(source_topo_dir)
            with open(plants_path, 'w') as f:
                json.dump(plants, f, indent=2)

    if not os.path.exists(communes_path):
        print('Building auxiliary: communes...')
        with TIMINGS.stage('auxiliary/communes'):
            communes = data_handlers.get_communes(source_commune_dir, dpt)
            with open(communes_path, 'w') as f:
                json.dump(communes, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    # ── Arguments ─────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description='Large-scale PV detection pipeline')
    parser.add_argument('--dpt',   required=True, type=str,
                        help="Department to process: number (e.g. 6, 06, 75) or Corsica code (2A, 2B)")
    parser.add_argument('--count', default=None, type=int,
                        help='Tiles per classification batch (default: all tiles '
                             'of the department in one batch; progress is saved '
                             'after every tile either way)')
    parser.add_argument('--clean', action='store_true',
                        help='Wipe temp/ before running (forces full rerun)')
    parser.add_argument('--config', default='config.yml',
                        help='Path to config file (default: config.yml)')
    parser.add_argument('--max-tiles', default=None, type=int,
                        help='Only process the first N tiles of the department '
                             '(profiling run, e.g. --max-tiles 10). Per-stage '
                             'timings are written to {outputs_dir}/timings_{dpt}.json '
                             'on every run. Use with --clean: the subset is '
                             'persisted in temp/ for resuming.')
    args = parser.parse_args()

    dpt = normalize_dpt(args.dpt)

    # Cap torch/OpenCV thread pools to the container's real CPU quota
    # (os.cpu_count() reports the host's cores on RunPod-style containers).
    configure_threads()

    # ── Configuration ──────────────────────────────────────────────────────────
    with open(args.config, 'rb') as f:
        configuration = yaml.load(f, Loader=yaml.FullLoader)

    temp_dir    = configuration.get('temp_dir', 'temp')
    outputs_dir = configuration.get('outputs_dir', 'data')

    # Route aux file lookups to temp_dir so everything lives in one place
    configuration['aux_dir'] = temp_dir

    # ── Setup ─────────────────────────────────────────────────────────────────
    if args.clean and os.path.isdir(temp_dir):
        print('--clean: removing {}/'.format(temp_dir))
        shutil.rmtree(temp_dir)

    os.makedirs(temp_dir,    exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    run_classification = configuration.get('run_classification', True)
    run_segmentation   = configuration.get('run_segmentation',   True)
    run_aggregation    = configuration.get('run_aggregation',    True)

    # ── Run ───────────────────────────────────────────────────────────────────
    run_meta = {
        'dpt'           : dpt,
        'max_tiles'     : args.max_tiles,
        'count'         : args.count,
        'config'        : {k: configuration.get(k) for k in (
            'cls_batch_size', 'seg_batch_size', 'decode_workers', 'amp',
            'decode_stagger_s', 'patch_size', 'device', 'temp_dir',
            'tilt_method', 'ic_method', 'filter_building')},
        'status'        : 'failed',
    }
    try:

        # Step 0 — auxiliary files (skipped if already in temp/)
        with TIMINGS.stage('auxiliary/total'):
            _initialize_auxiliary(configuration, dpt)

        # Step 1 — classification
        if run_classification:
            with TIMINGS.stage('classification/total'):
                tiles_tracker = preprocessing.TilesTracker(configuration, dpt)
                tiles_tracker.limit(args.max_tiles)
                tiles_tracker.sync()
                run_meta['n_tiles_department'] = tiles_tracker.n_total_tiles
                run_meta['n_tiles_processed']  = len(tiles_tracker.tiles_list)
                print('Starting classification. Batches of {} tiles.'.format(
                    args.count or 'all'))
                while tiles_tracker.completed():
                    pre  = preprocessing.PreProcessing(configuration, args.count, dpt)
                    tile_paths = pre.run()
                    det  = detection.Detection(configuration)
                    det.run(tile_paths)
                    tiles_tracker.update()
            print('Classification complete for department {}.'.format(dpt))

        # Step 2 — segmentation
        if run_segmentation:
            print('Starting segmentation...')
            with TIMINGS.stage('segmentation/total'):
                segmenter = segmentation.Segmentation(configuration, dpt)
                segmenter.run()
            print('Segmentation complete for department {}.'.format(dpt))

        # Step 3 — aggregation
        if run_aggregation:
            print('Starting aggregation...')
            with TIMINGS.stage('aggregation/total'):
                aggregator = aggregation.Aggregation(configuration, dpt)
                aggregator.run()
            print('Aggregation complete.')
        run_meta['status'] = 'ok'

        # ── Success: clean up temp/ ────────────────────────────────────────────
        print('Run successful. Cleaning up {}/ ...'.format(temp_dir))
        shutil.rmtree(temp_dir)
        print('Done.')

    except Exception as e:
        print('\nPipeline error: {}'.format(e))
        print('Temporary files kept in {}/ — rerun the same command to resume.'.format(temp_dir))
        raise

    finally:
        # Written on success AND failure: a crashed run still tells where the
        # time went up to the crash.
        TIMINGS.dump(os.path.join(outputs_dir, 'timings_{}.json'.format(dpt)), **run_meta)


if __name__ == '__main__':
    torch.manual_seed(42)
    main()
