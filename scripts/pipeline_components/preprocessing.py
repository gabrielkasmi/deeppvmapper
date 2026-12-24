# -*- coding: utf-8 -*-

"""
PREPROCESSING

Reads the tiles list for the current zone (department in France) and
resolves the raster paths for the next batch of unprocessed tiles, from the
tile index of the region (imagery.py: IGN dalles.shp + JP2, or any folder of
georeferenced rasters).

No thumbnail writing — classification runs fully in-memory (see detection.py).
"""

import os
import json

import imagery
from region import load_region


def initialize_tiles_list(index, target_tiles, dpt):
    """
    Returns {tile_name: False} for every tile to process.
    index        : imagery.TileIndex of the source folder
    target_tiles : optional list of tile names from config; None means all tiles.
    """
    if target_tiles is None:
        tiles_list = {name: False for name in index.names()}
    else:
        tiles_list = {tile: False for tile in target_tiles}

    print('There are {} tiles for zone {}.'.format(len(tiles_list), dpt))
    return tiles_list


class TilesTracker:
    """
    Persists the processing state to disk so the pipeline can resume after a crash.
    """

    def __init__(self, configuration, dpt, force=False):
        self.source_dir = configuration.get('source_images_dir')
        self.temp_dir   = configuration.get('temp_dir')
        self.dpt        = dpt
        self._target    = configuration.get('tiles_list')   # optional subset from config

        os.makedirs(self.temp_dir, exist_ok=True)
        os.makedirs(os.path.join(self.temp_dir, 'segmentation'), exist_ok=True)

        tiles_file = os.path.join(self.temp_dir, 'tiles_list_{}.json'.format(dpt))

        if os.path.isfile(tiles_file) and not force:
            with open(tiles_file) as f:
                tiles_list = json.load(f)
            # Rerun after a partial download: the tiles downloaded since must join
            # the tracking as PENDING, so the rerun processes only what has not run
            # yet (the persisted done/pending states of the other tiles are kept).
            index = imagery.make_index(configuration, load_region(configuration), dpt)
            new = [n for n in index.names() if n not in tiles_list]
            if self._target is not None:
                target = set(self._target)
                new = [n for n in new if n in target]
            if new:
                for n in new:
                    tiles_list[n] = False
                with open(tiles_file, 'w') as f:
                    json.dump(tiles_list, f, indent=2)
                print('Resume: {} new tile(s) pending, {} already tracked.'.format(
                    len(new), len(tiles_list) - len(new)))
        else:
            index = imagery.make_index(configuration, load_region(configuration), dpt)
            tiles_list = initialize_tiles_list(index, self._target, dpt)
            with open(tiles_file, 'w') as f:
                json.dump(tiles_list, f, indent=2)
            raw = os.path.join(self.temp_dir, 'raw_detection_results.json')
            if os.path.exists(raw):
                os.remove(raw)

        self.tiles_list = tiles_list

    def limit(self, max_tiles):
        """
        Restricts the zone to its first max_tiles tiles (profiling runs,
        e.g. --max-tiles 10). In-memory only: the tiles file keeps the FULL
        done/pending states, so a later full run resumes where it stopped
        instead of reprocessing the tiles outside the subset.
        """
        self.n_total_tiles = len(self.tiles_list)
        if max_tiles is None or max_tiles >= len(self.tiles_list):
            return
        names = list(self.tiles_list.keys())[:max_tiles]
        self.tiles_list = {k: self.tiles_list[k] for k in names}
        print('--max-tiles: restricted to {}/{} tiles.'.format(max_tiles, self.n_total_tiles))

    def sync(self):
        """
        Resuming after a crash: marks as done the tiles already saved in
        raw_detection_results.json (written after every tile), so they are
        not classified again.
        """
        if os.path.isfile(os.path.join(self.temp_dir, 'raw_detection_results.json')):
            self.update()

    def update(self):
        """Mark processed tiles as done based on raw_detection_results.json."""
        raw_path = os.path.join(self.temp_dir, 'raw_detection_results.json')
        proceeded = json.load(open(raw_path))

        dpt_done = sum(1 for t in proceeded if t in self.tiles_list)
        print('{}/{} tiles completed for zone {}'.format(
            dpt_done, len(self.tiles_list), self.dpt))

        # Merge into the persisted file (which may hold more tiles than the
        # in-memory subset of a --max-tiles run) instead of overwriting it, and
        # ignore tiles outside the in-memory subset.
        tiles_file = os.path.join(self.temp_dir, 'tiles_list_{}.json'.format(self.dpt))
        persisted = {}
        if os.path.isfile(tiles_file):
            with open(tiles_file) as f:
                persisted = json.load(f)
        for tile in proceeded:
            if tile in self.tiles_list:
                self.tiles_list[tile] = True
                persisted[tile] = True
        with open(tiles_file, 'w') as f:
            json.dump(persisted, f, indent=2)

    def completed(self):
        """Returns True while there are still unprocessed tiles."""
        return any(not v for v in self.tiles_list.values())


class PreProcessing:
    """
    Resolves raster paths for the next batch of unprocessed tiles.
    Returns {tile_name: path} consumed by Detection.
    """

    def __init__(self, configuration, count, dpt):
        self.configuration = configuration
        self.source_dir = configuration.get('source_images_dir')
        self.temp_dir   = configuration.get('temp_dir')
        self.dpt        = dpt

        full_list = json.load(
            open(os.path.join(self.temp_dir, 'tiles_list_{}.json'.format(dpt)))
        )
        pending           = {k: v for k, v in full_list.items() if not v}
        # count=None: every pending tile in one batch (default). One Detection
        # then covers the whole department -- the model is loaded and the
        # decode pool started (and its stagger paid) once, not every N tiles.
        n                 = len(pending) if count is None else min(len(pending), count)
        self.tiles_batch  = list(pending.keys())[:n]

    def run(self):
        """Returns {tile_name: path} for the current batch."""
        if not self.tiles_batch:
            return {}

        # Index (imagery.TileIndex) built once per zone and cached to disk:
        # every subsequent batch (and any resumed run) just loads the JSON
        # instead of re-walking the source directory.
        tile_index = imagery.make_index(self.configuration, load_region(self.configuration),
                                        self.dpt).paths()

        tile_paths = {
            name: tile_index[name] for name in self.tiles_batch if name in tile_index
        }

        missing = [name for name in self.tiles_batch if name not in tile_index]
        if missing:
            raise ValueError(
                "{} requested tile(s) not found in the tile index of {} "
                "(zone {}): {}. Check that 'tiles_list' in config.yml actually "
                "belongs to this zone/source_images_dir, or delete "
                "temp/tiles_index_{}.json to force a reindex.".format(
                    len(missing), self.source_dir, self.dpt, missing, self.dpt
                )
            )

        print('Batch: {} tiles resolved.'.format(len(tile_paths)))
        return tile_paths
