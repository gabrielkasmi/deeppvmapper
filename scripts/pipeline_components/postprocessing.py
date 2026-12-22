# -*- coding: utf-8 -*-

"""
POST-PROCESSING

Filters and merges the characterized installations:
  1. kWp window: drop rows outside ]kwp_min, kwp_max[
  2. Solar farms: drop/flag rows in ground-mounted or floating PV plants
  3. Buildings: keep rows on a building or a car park; recharacterize rows
     whose building is newer than the surface model
  4. Max-split polygons: drop those not on a building / car park / rooftop plant
  5. Carports: merge the installations of one car park into a single row

The entry point is the PostProcessor class:

    postprocessor = PostProcessor(configuration, region, characterizer)
    df = postprocessor.postprocess(df, context)
"""

import os
import sys

sys.path.append('../src')

import geopandas as gpd
import numpy as np
import pandas as pd

import buildings
import carports
import fallback
from timing import TIMINGS

from characterization import ESTIMATED, TOO_STEEP, UPDATED


def _choice(configuration, key, default, allowed):
    value = configuration.get(key)
    value = default if value is None else value
    if value not in allowed:
        raise ValueError('{} must be one of {}, got {!r}'.format(key, allowed, value))
    return value


class PostProcessor:
    """
    Post-processing of the characterized installations.

    Takes the output of Characterizer.characterize() and applies the
    filters (kWp window, solar farms, buildings, car parks) and the
    carport merge.
    """

    def __init__(self, configuration, region, characterizer):
        self.region        = region
        self.characterizer = characterizer   # for recharacterize_outdated
        self.temp_dir      = configuration.get('temp_dir')
        self.dpt           = configuration.get('output_tag') or ''

        self.kwp_min = float(configuration.get('kwp_min', 1.0))
        kwp_max = configuration.get('kwp_max')
        self.kwp_max = None if kwp_max in (None, '', 'none') else float(kwp_max)

        mode = configuration.get('building_filter', None)
        if mode is None:   # legacy key: filter_building True/False
            mode = 'drop' if configuration.get('filter_building', True) else 'off'
        if mode not in ('drop', 'flag', 'off'):
            raise ValueError("building_filter must be 'drop', 'flag' or 'off', got {!r}".format(mode))
        self.building_mode    = mode
        self.building_buffer  = float(configuration.get('building_buffer_m', 1.0))
        self.building_overlap = float(configuration.get('building_min_overlap', 0.5))
        self.parking_check    = bool(configuration.get('parking_check', True))
        self.solar_farm_mode  = _choice(configuration, 'solar_farm_filter', 'drop', ('drop', 'flag', 'off'))

        self.lidar_outdated_check = bool(configuration.get('lidar_outdated_check', True))
        self.bulk_date_share = float(configuration.get('bulk_date_share', 0.005))

        self.split_rules      = bool(configuration.get('split_rules', True))
        self.split_params     = dict(
            max_planes=int(configuration.get('split_max_planes', 16)),
            opposite_deg=float(configuration.get('split_opposite_deg', 150.0)),
            same_deg=float(configuration.get('split_same_deg', 30.0)))
        self.max_split_mode   = _choice(configuration, 'max_split_filter', 'drop', ('drop', 'flag'))
        self.carport_merge    = bool(configuration.get('carport_merge', True))

        self._park_geoms      = []
        self._rooftop_ids     = set()

    # ------------------------------------------------------------------

    def _kwp_kept(self, kwp):
        """True where kWp is in the window ]kwp_min, kwp_max[ or unknown."""
        kwp = pd.Series(kwp, dtype=float)
        ok = kwp > self.kwp_min
        if self.kwp_max is not None:
            ok &= kwp < self.kwp_max
        return (kwp.isna() | ok).values

    def _by_tile(self, df):
        by_tile = {}
        for iid, tile, geom in zip(df['installation_id'], df['tile_name'], df.geometry):
            by_tile.setdefault(tile, []).append((iid, geom))
        return by_tile

    def _layers(self, role):
        """Reference layer sources of a role, from the region profile."""
        return self.region.layers(role, zone=self.dpt, cache_dir=self.temp_dir)

    def postprocess(self, df, context):
        """kWp window, then solar farms, then buildings / car parks (each row on its own)."""
        n0 = len(df)
        known = df['kWp'].notna()
        df = df[self._kwp_kept(df['kWp'])].copy()
        print('kWp window ]{}, {}[: {} / {} installations kept ({} without kWp, kept).'.format(
            self.kwp_min, self.kwp_max if self.kwp_max is not None else 'inf',
            len(df), n0, int((~known).sum())))
        if df.empty:
            return df

        if self.solar_farm_mode != 'off':
            with TIMINGS.stage('aggregation/solar_farm_check'):
                flags, stats = buildings.flag_in_solar_farm(
                    self._by_tile(df), self.temp_dir, min_overlap=self.building_overlap,
                    layers=self._layers('solar_farms'))
            df['in_solar_farm'] = df['installation_id'].map(flags)
            n_in = int((df['in_solar_farm'] == True).sum())   # noqa: E712 (object column)
            print('Solar farm check: {} installations in a ground-mounted / floating PV plant '
                  '({} tiles failed).'.format(n_in, len(stats['tiles_failed'])))
            if self.solar_farm_mode == 'drop':
                df = df[df['in_solar_farm'] != True]           # noqa: E712
                print('Solar farm installations dropped: {} kept.'.format(len(df)))

        if self.building_mode == 'off' or df.empty:
            print('Building check disabled.')
            return self._drop_max_splits(df)

        if not self.region.has_layers('buildings'):
            print('Building check: region {} has no buildings layer, skipped.'.format(self.region.name))
            return self._drop_max_splits(df)

        print('Checking {} installations against the buildings ({})...'.format(
            len(df), ', '.join(l.label for l in self._layers('buildings'))))
        # needs the polygons and LiDAR tilts kept by characterize(), a dated
        # surface model and a dated buildings layer
        dated = (self.lidar_outdated_check and self.characterizer.correl_service != 'none'
                 and 'tilt_ref' in context
                 and self.region.dsm_date_column is not None and self.region.layer_has_date('buildings'))
        with TIMINGS.stage('aggregation/building_check'):
            flags, stats = buildings.flag_on_building(
                self._by_tile(df), self.temp_dir,
                buffer_m=self.building_buffer, min_overlap=self.building_overlap,
                dates=dated, bulk_share=self.bulk_date_share, layers=self._layers('buildings'))
        df['on_building'] = df['installation_id'].map(flags)
        print('Building check: {} on a building, {} off, {} unknown ({} tiles failed).'.format(
            int((df['on_building'] == True).sum()), int((df['on_building'] == False).sum()),  # noqa: E712
            int(df['on_building'].isna().sum()), len(stats['tiles_failed'])))
        if dated and 'building_date' in stats:
            with TIMINGS.stage('aggregation/lidar_outdated'):
                df = self.characterizer.recharacterize_outdated(
                    df, stats['building_date'], stats['bulk_days'], context)

        if self.parking_check:
            with TIMINGS.stage('aggregation/parking_check'):
                df['on_parking'] = self._on_parking(df)
            print('Car park check: {} installations on a car park, {} of them off '
                  'buildings.'.format(int((df['on_parking'] == True).sum()),          # noqa: E712
                                      int(((df['on_parking'] == True) &              # noqa: E712
                                           (df['on_building'] == False)).sum())))     # noqa: E712

        df = self._drop_max_splits(df)
        if self.building_mode == 'drop':
            # kept: on a building, or on a car park (carports), or unknown
            off = (df['on_building'] == False) & (df['on_parking'] != True)   # noqa: E712
            off &= ~df['installation_id'].isin(self._rooftop_ids)   # in a rooftop PV plant
            if self.parking_check:
                off &= df['on_parking'].notna()     # car parks unknown -> kept
            df = df[~off]
            print('Installations off buildings and off car parks dropped: {} kept.'.format(len(df)))
        return self._merge_carports(df)

    def _merge_carports(self, df):
        """One row per car park for the carports (on a car park, off buildings)."""
        if not (self.carport_merge and self.parking_check) or df.empty:
            return df
        is_cp = ((df['on_parking'] == True) & (df['on_building'] != True)).values   # noqa: E712
        if is_cp.sum() < 2:
            return df
        parks = carports.car_parks(self._park_geoms, self.building_buffer)
        merged, n = carports.merge(df[is_cp], parks)
        if n:
            m = merged['n_parts'].values > 1
            merged.loc[m, 'kWp'] = self.characterizer._kwp(merged.loc[m, 'surface'])
            sub = merged[m].copy()
            self.characterizer._lonlat(sub)
            merged.loc[m, 'lon'], merged.loc[m, 'lat'] = sub['lon'].values, sub['lat'].values
        out = pd.concat([df[~is_cp], merged])
        print('Carports: {} installations on car parks off buildings merged into {} rows '
              '({} car parks with several rows).'.format(int(is_cp.sum()), len(merged), n))
        return gpd.GeoDataFrame(out, geometry='geometry', crs=df.crs)

    def _drop_max_splits(self, df):
        """
        Polygons split into the maximum number of planes are mostly
        ground-mounted plants: kept only when on a building, on a
        car park (carports) or in a rooftop PV plant, whatever
        building_filter says. A few rooftop plants are lost; that minimizes
        the error overall. Kept when the rooftop-plant check failed. The
        ones kept are flagged review=True.
        """
        self._rooftop_ids = set()
        if not self.split_rules or df.empty:
            return df
        is_max = (df['split_category'] == 'max').values
        if not is_max.any():
            return df
        if self.max_split_mode != 'drop':                   # 'flag': kept, to review
            df = df.copy()
            df.loc[is_max, 'review'] = True
            return df
        if self.region.has_layers('rooftop_plants'):
            with TIMINGS.stage('aggregation/rooftop_plant_check'):
                flags, stats = buildings.flag_in_rooftop_plant(
                    self._by_tile(df[is_max]), self.temp_dir, min_overlap=self.building_overlap,
                    layers=self._layers('rooftop_plants'))
        else:      # no rooftop plant layer: off site -> dropped
            flags, stats = {k: False for k in df['installation_id']}, {'tiles_failed': []}
        in_plant = df['installation_id'].map(flags)
        on_site = ((df['on_building'] == True) | (df['on_parking'] == True)).values  # noqa: E712
        drop = is_max & ~on_site & (in_plant == False).values      # noqa: E712
        print('Polygons split into {} planes: {}, {} on a building or car park, {} in a rooftop '
              'plant, {} dropped ({} tiles failed).'.format(
                  self.split_params['max_planes'], int(is_max.sum()),
                  int((is_max & on_site).sum()), int((in_plant == True).sum()),  # noqa: E712
                  int(drop.sum()), len(stats['tiles_failed'])))
        df = df[~drop].copy()
        df.loc[(df['split_category'] == 'max').values, 'review'] = True   # on a roof: review
        self._rooftop_ids = set(df.loc[(in_plant[~drop] == True).values, 'installation_id'])  # noqa: E712
        return df

    def _on_parking(self, df):
        """
        on_parking per row, from every car park source of the region (France:
        OSM, which maps more car parks, OR BD TOPO, larger ones). True when
        any says so, None only when all failed for the row. Keeps the car
        park geometries for the carport merge.
        """
        layers = self._layers('parkings')
        if not layers:
            print('Car parks: region {} has no car park layer.'.format(self.region.name))
            self._park_geoms = []
            return [None] * len(df)
        flags, stats = buildings.flag_on_parking(
            self._by_tile(df), self.temp_dir, buffer_m=self.building_buffer,
            min_overlap=self.building_overlap, layers=layers)
        self._park_geoms = stats.get('geometries', [])
        print('Car parks from {} ({} tiles failed).'.format(', '.join(stats['sources']),
                                                           len(stats['tiles_failed'])))
        return [flags.get(k) for k in df['installation_id']]

    @staticmethod
    def _is_carport(df):
        """On a car park and not on a building (the carport merge rule); None when car parks are unknown."""
        cp = (df['on_parking'] == True) & (df['on_building'] != True)      # noqa: E712
        return cp.astype(object).where(df['on_parking'].notna(), None)
