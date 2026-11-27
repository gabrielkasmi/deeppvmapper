# -*- coding: utf-8 -*-

"""
AGGREGATION

Takes arrays_{dpt}.geojson produced by segmentation, extracts panel
characteristics via pypvroof MetadataExtraction, checks the detections
against BD TOPO buildings (queried from the IGN WFS, no download), and
writes the outputs:

  - characteristics_{dpt}.csv            one row per installation
  - arrays_characteristics_{dpt}.geojson same rows, with the polygons

One row = one installation = one continuous set of modules (one merged
polygon). Several installations on the same roof stay separate rows; the
link to the building (rnb_id) is made downstream. No commune geocoding here
either: it is done downstream from the polygon.
"""

import sys
sys.path.append('../src')

import os

import geojson
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import Polygon

import buildings
from timing import TIMINGS

from pypvroof import MetadataExtraction


COLUMNS = ['installation_id', 'surface', 'tilt', 'azimuth', 'kWp',
           'lat', 'lon', 'tile_name', 'on_building']


def _closed_ring(coords):
    """GeoJSON rings must repeat their first point at the end."""
    ring = [list(c[:2]) for c in coords]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring


class Aggregation:
    """
    Steps:
      1. initialize   — load arrays GeoJSON
      2. characterize — pypvroof tilt / azimuth / surface / kWp per polygon
      3. filter       — kWp window, then BD TOPO building check
                        (building_filter: 'drop' | 'flag' | 'off')
      4. export       — characteristics CSV + enriched GeoJSON
    """

    def __init__(self, configuration, dpt):
        self.temp_dir      = configuration.get('temp_dir')
        self.outputs_dir   = configuration.get('outputs_dir')
        self.dpt           = dpt

        self.method_tilt   = configuration.get('tilt_method',    'lut')
        self.method_az     = configuration.get('azimuth_method', 'bounding-box')
        self.method_ic     = configuration.get('ic_method',      'clustered')
        self.ic_clusters   = configuration.get('ic_clusters',    4)
        self.constant_tilt = configuration.get('constant_tilt',  27.)

        self.kwp_min = float(configuration.get('kwp_min', 1.7))
        self.kwp_max = float(configuration.get('kwp_max', 36.1))

        mode = configuration.get('building_filter', None)
        if mode is None:   # legacy key: filter_building True/False
            mode = 'drop' if configuration.get('filter_building', True) else 'off'
        if mode not in ('drop', 'flag', 'off'):
            raise ValueError("building_filter must be 'drop', 'flag' or 'off', got {!r}".format(mode))
        self.building_mode    = mode
        self.building_buffer  = float(configuration.get('building_buffer_m', 1.0))
        self.building_overlap = float(configuration.get('building_min_overlap', 0.5))

    # ------------------------------------------------------------------

    def initialize(self):
        print('Loading data for department {}...'.format(self.dpt))
        with open(os.path.join(self.outputs_dir, 'arrays_{}.geojson'.format(self.dpt))) as f:
            return geojson.load(f)

    # ------------------------------------------------------------------

    def characterize(self, arrays):
        """pypvroof characteristics, one row per polygon of arrays_{dpt}.geojson."""
        print('Extracting characteristics (tilt={}, azimuth={}, ic={})...'.format(
            self.method_tilt, self.method_az, self.method_ic))
        p = {
            'tilt-method'        : self.method_tilt,
            'azimuth-method'     : self.method_az,
            'regression-type'    : self.method_ic,
            'regression-clusters': self.ic_clusters,
            'constant-tilt'      : self.constant_tilt,
        }
        with TIMINGS.stage('aggregation/pypvroof'):
            df = MetadataExtraction(p=p).extract_all_characteristics(arrays)

        # pypvroof returns: lon, lat, tilt, azimuth, installed_capacity, surface
        df = df.rename(columns={'installed_capacity': 'kWp'})
        df['tile_name']       = [f['properties'].get('tile', '') for f in arrays['features']]
        df['installation_id'] = np.arange(len(df))
        df['on_building']     = None
        print('Characteristics extraction complete ({} installations).'.format(len(df)))
        return df[COLUMNS]

    # ------------------------------------------------------------------

    def filter(self, df, arrays):
        """kWp window, then the BD TOPO building check."""
        n0 = len(df)
        df = df[(df['kWp'] > self.kwp_min) & (df['kWp'] < self.kwp_max)].copy()
        print('kWp window ]{}, {}[: {} / {} installations kept.'.format(
            self.kwp_min, self.kwp_max, len(df), n0))

        if self.building_mode == 'off' or df.empty:
            print('Building check disabled.')
            return df

        # polygons of the remaining rows, in Lambert 93, grouped by tile
        to_l93 = Transformer.from_crs(4326, 2154, always_xy=True)
        by_tile = {}
        for iid, tile in zip(df['installation_id'], df['tile_name']):
            ring = np.asarray(arrays['features'][iid]['geometry']['coordinates'][0], dtype=float)
            x, y = to_l93.transform(ring[:, 0], ring[:, 1])
            poly = Polygon(np.column_stack([x, y])) if len(ring) >= 3 else None
            if poly is not None and not poly.is_valid:
                poly = shapely.make_valid(poly)
            by_tile.setdefault(tile, []).append((iid, poly))

        print('Checking {} installations against BD TOPO buildings (WFS, {} tiles)...'.format(
            len(df), len(by_tile)))
        with TIMINGS.stage('aggregation/building_check'):
            flags, stats = buildings.flag_on_building(
                by_tile, os.path.join(self.temp_dir, 'buildings_wfs'),
                buffer_m=self.building_buffer, min_overlap=self.building_overlap)
        df['on_building'] = df['installation_id'].map(flags)

        n_on  = int((df['on_building'] == True).sum())    # noqa: E712 (object column)
        n_off = int((df['on_building'] == False).sum())   # noqa: E712
        n_unk = int(df['on_building'].isna().sum())
        print('Building check: {} on a building, {} off, {} unknown '
              '({} tiles failed, {} buildings fetched).'.format(
                  n_on, n_off, n_unk, len(stats['tiles_failed']), stats['buildings_fetched']))

        if self.building_mode == 'drop':
            # unknown (service down) is kept: better a flagged row than a lost one
            df = df[df['on_building'] != False]           # noqa: E712
            print('Off-building installations dropped: {} kept.'.format(len(df)))
        return df

    # ------------------------------------------------------------------

    def export(self, df, arrays):
        df = df.sort_values('installation_id')
        df.to_csv(os.path.join(self.outputs_dir, 'characteristics_{}.csv'.format(self.dpt)),
                  index=False)

        features = []
        for row in df.itertuples(index=False):
            ring = arrays['features'][row.installation_id]['geometry']['coordinates'][0]
            features.append(geojson.Feature(
                geometry=geojson.Polygon([_closed_ring(ring)]),
                properties={
                    'installation_id': int(row.installation_id),
                    'surface'        : float(row.surface),
                    'tilt'           : float(row.tilt),
                    'azimuth'        : float(row.azimuth),
                    'kWp'            : float(row.kWp),
                    'on_building'    : None if pd.isna(row.on_building) else bool(row.on_building),
                },
            ))
        path = os.path.join(self.outputs_dir, 'arrays_characteristics_{}.geojson'.format(self.dpt))
        with open(path, 'w') as f:
            geojson.dump(geojson.FeatureCollection(features), f)
        print('Exported {} installations.'.format(len(df)))

    # ------------------------------------------------------------------

    def run(self):
        with TIMINGS.stage('aggregation/initialize'):
            arrays = self.initialize()
        df = self.characterize(arrays)
        df = self.filter(df, arrays)
        with TIMINGS.stage('aggregation/export'):
            self.export(df, arrays)
