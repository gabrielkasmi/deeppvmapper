#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DETECTION PIPELINE

Single entry point. Runs in three stages for a given zone (a department in
France), in the region set by `region:` in config.yml (regions/{name}.yml,
default 'fr': IGN services; see docs/country-agnostic.md):

  1. Classification  — in-memory tile classification, positive patches saved to temp/segmentation/
  2. Segmentation    — segment positive patches → polygons (working CRS) → temp/segmentation/ deleted
  3. Aggregation     — pypvroof characteristics (surface models of the region)
                       + building / car park / PV plant checks (layers of the region)
                       → outputs written to data/

Inputs: the orthophoto tiles only (France: BD ORTHO). The surface models and
the reference layers are queried on the fly (France: IGN Geoplateforme) or
read from OpenStreetMap; communes are attached downstream from the polygons.

On success : temp/ is deleted.
On crash   : temp/ is kept; rerun the same command to resume from where it stopped.
Force full rerun : pass --clean to wipe temp/ before starting.
"""

import sys
import os
import re
import shutil
sys.path.append('scripts/pipeline_components/')
sys.path.append('scripts/src/')

import warnings
import argparse

import yaml

# torch (and detection / segmentation, which import it) is imported only when
# step 1 or 2 runs: torch ships its own OpenMP runtime, and loading it next to
# the one of numpy / scipy / scikit-learn made pypvroof segfault in step-3-only
# runs on macOS (data-dependent, as soon as an OpenMP region ran on several
# threads). A step-3 run never needs torch.
import preprocessing
import aggregation
from timing import TIMINGS
from runtime import configure_threads
from region import load_region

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


def output_tag(dpt, year, source_images_dir):
    """
    Suffix of the output files: '{dpt}_{year}' (e.g. 'characteristics_26_2026.csv'),
    so that two vintages of a department do not overwrite each other. The
    year comes from --year, else from the image folder name (D026_2026, as
    laid out by run.sh); without either, the historical '{dpt}' alone.
    """
    if not year and source_images_dir:
        m = re.search(r'_(\d{4})$', os.path.basename(os.path.normpath(str(source_images_dir))))
        year = m.group(1) if m else None
    return '{}_{}'.format(dpt, year) if year else dpt


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    # ── Arguments ─────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description='Large-scale PV detection pipeline')
    parser.add_argument('--dpt', '--zone', dest='dpt', required=True, type=str,
                        help="Zone to process. France: department number (e.g. 6, 06, 75) or "
                             "Corsica code (2A, 2B); other regions: any name (used in file names)")
    parser.add_argument('--year', default=None, type=str,
                        help='Vintage of the images (e.g. 2026), appended to the output '
                             'file names. Default: read from source_images_dir (D026_2026).')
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
                             '(test or profiling run, e.g. --max-tiles 10). Use '
                             'with --clean: the subset is persisted in temp/ for '
                             'resuming.')
    parser.add_argument('--profile', action='store_true',
                        help='Write the per-stage timings to '
                             '{outputs_dir}/timings_{dpt}_{year}.json (also on failure)')
    args = parser.parse_args()

    # ── Configuration ──────────────────────────────────────────────────────────
    with open(args.config, 'rb') as f:
        configuration = yaml.load(f, Loader=yaml.FullLoader)

    run_classification = configuration.get('run_classification', True)
    run_segmentation   = configuration.get('run_segmentation',   True)
    run_aggregation    = configuration.get('run_aggregation',    True)
    use_torch = run_classification or run_segmentation

    # Cap torch/OpenCV thread pools to the container's real CPU quota
    # (os.cpu_count() reports the host's cores on RunPod-style containers).
    configure_threads(torch_and_cv2=use_torch)
    if use_torch:
        import torch
        torch.manual_seed(42)

    region = load_region(configuration)          # fails early on a bad profile
    dpt = region.normalize_zone(args.dpt)
    print('Region: {}'.format(region.describe()))

    temp_dir    = configuration.get('temp_dir', 'temp')
    outputs_dir = configuration.get('outputs_dir', 'data')
    tag = output_tag(dpt, args.year, configuration.get('source_images_dir'))
    configuration['output_tag'] = tag   # read by segmentation / aggregation
    print('Outputs: {}/*_{}.*'.format(outputs_dir, tag))

    # ── Setup ─────────────────────────────────────────────────────────────────
    if args.clean and os.path.isdir(temp_dir):
        print('--clean: removing {}/'.format(temp_dir))
        shutil.rmtree(temp_dir)

    os.makedirs(temp_dir,    exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    # ── Run ───────────────────────────────────────────────────────────────────
    run_meta = {
        'dpt'           : dpt,
        'region'        : region.describe(),
        'output_tag'    : tag,
        'max_tiles'     : args.max_tiles,
        'count'         : args.count,
        'config'        : {k: configuration.get(k) for k in (
            'cls_batch_size', 'seg_batch_size', 'decoder', 'decode_workers', 'amp',
            'region', 'decode_stagger_s', 'patch_size', 'device', 'temp_dir', 'hf_revision', 'local_model', 'model_dir',
            'dsm_service', 'dsm_fallback_service', 'dsm_workers', 'dsm_retries', 'enable_split',
            'fallback_min_area', 'capacity_method', 'kwp_per_m2', 'ic_clusters', 'kwp_min', 'kwp_max',
            'building_filter', 'filter_building', 'parking_check', 'solar_farm_filter',
            'split_rules', 'split_opposite_deg', 'split_same_deg', 'split_max_planes', 'max_split_filter',
            'tilt_fallback', 'azimuth_fallback', 'fallback_min_group', 'bbox_min_elongation')},
        'status'        : 'failed',
    }
    try:

        # Step 1 — classification
        if run_classification:
            import detection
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
            import segmentation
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
        # Only with --profile; then written on success AND failure, so a crashed
        # run still tells where the time went up to the crash.
        if args.profile:
            TIMINGS.dump(os.path.join(outputs_dir, 'timings_{}.json'.format(tag)), **run_meta)


if __name__ == '__main__':
    main()
