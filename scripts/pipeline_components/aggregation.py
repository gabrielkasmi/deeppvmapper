# -*- coding: utf-8 -*-

"""
AGGREGATION

Takes arrays_{dpt}_{year}.geojson produced by segmentation, characterizes every
installation with pypvroof, checks the detections against BD TOPO buildings
(queried from the IGN WFS, no download), and writes the outputs:

  - characteristics_{dpt}_{year}.csv            one row per installation
  - arrays_characteristics_{dpt}_{year}.geojson same rows, with their polygons

One row = one installation = one continuous set of modules lying on one roof
plane. Several installations on the same roof are separate rows; with
enable_split, a polygon covering several roof planes is split and each plane
becomes its own row (own installation_id, own geometry). The link to the
building (rnb_id) and the commune are attached downstream.

Characterization: tilt and azimuth are measured on the IGN LiDAR HD surface
model (pypvroof Theil-Sen, queried online, nothing to download); surface =
projected area / cos(tilt), kWp from pypvroof's surface regression. No LUT.
Where the LiDAR gives no estimate (no coverage, service error, too few
points...), tilt / azimuth / surface / kWp are left empty with the reason
in dsm_status; on a flat plane the azimuth is empty (undefined). Such rows
are kept for a later post-processing step.
"""

import sys
sys.path.append('../src')

import os

import geojson
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import mapping, shape

import buildings
from timing import TIMINGS

from pypvroof import MetadataExtraction
from pypvroof.bulk import characterize_roofs


COLUMNS = ['installation_id', 'surface', 'tilt', 'azimuth', 'kWp', 'lat', 'lon',
           'tile_name', 'on_building', 'dsm_status', 'lidar_date']

# Theil-Sen statuses that come with a tilt (azimuth undefined when flat)
ESTIMATED = ('ok', 'flat')


def _polygonal(geom):
    """
    Valid Polygon / MultiPolygon or None. make_valid() on a self-intersecting
    segmentation contour can return a GeometryCollection mixing polygons and
    lines: keep the polygonal part only.
    """
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type == 'GeometryCollection':
        parts = [g for g in geom.geoms if g.geom_type in ('Polygon', 'MultiPolygon')]
        geom = shapely.union_all(parts) if parts else None
    if geom is None or geom.is_empty or geom.geom_type not in ('Polygon', 'MultiPolygon'):
        return None
    return geom


class Aggregation:
    """
    Steps:
      1. initialize   — load arrays GeoJSON
      2. characterize — tilt / azimuth (LiDAR), surface, kWp
      3. filter       — kWp window, then BD TOPO building check
                        (building_filter: 'drop' | 'flag' | 'off')
      4. export       — characteristics CSV + enriched GeoJSON
    """

    def __init__(self, configuration, dpt):
        self.temp_dir      = configuration.get('temp_dir')
        self.outputs_dir   = configuration.get('outputs_dir')
        self.dpt           = dpt
        self.output_tag    = configuration.get('output_tag') or dpt   # '{dpt}_{year}'

        self.dsm_service   = configuration.get('dsm_service', 'fr-lidar')
        self.dsm_workers   = int(configuration.get('dsm_workers', 8))
        self.enable_split  = bool(configuration.get('enable_split', True))
        self.method_ic     = configuration.get('ic_method',      'clustered')
        self.ic_clusters   = configuration.get('ic_clusters',    4)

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
        """arrays_{dpt}_{year}.geojson as a GeoDataFrame in Lambert 93 (+ tile_name)."""
        print('Loading data for department {}...'.format(self.dpt))
        with open(os.path.join(self.outputs_dir, 'arrays_{}.geojson'.format(self.output_tag))) as f:
            arrays = geojson.load(f)
        geoms, tiles = [], []
        for feat in arrays['features']:
            ring = feat['geometry']['coordinates'][0]
            geoms.append(_polygonal(shape(feat['geometry'])) if len(ring) >= 3 else None)
            tiles.append(feat['properties'].get('tile', ''))
        gdf = gpd.GeoDataFrame({'tile_name': tiles}, geometry=geoms, crs=4326)
        gdf = gdf[gdf.geometry.notna()].to_crs(2154)
        # reprojection can (rarely) invalidate a ring again
        gdf['geometry'] = [_polygonal(g) for g in gdf.geometry]
        return gdf[gdf.geometry.notna()].reset_index(drop=True)

    # ------------------------------------------------------------------

    def characterize(self, gdf):
        """
        One row per installation (one per roof plane when split), with
        tilt, azimuth, surface, kWp, lat, lon, dsm_status, lidar_date and
        the geometry (Lambert 93).
        """
        print('LiDAR characterization of {} polygons (service={}, split={}, {} threads)...'.format(
            len(gdf), self.dsm_service, self.enable_split, self.dsm_workers))
        with TIMINGS.stage('aggregation/lidar'):
            ts = characterize_roofs(gdf[['tile_name', 'geometry']], self.dsm_service,
                                    split=self.enable_split, workers=self.dsm_workers)

        ts['geometry'] = [_polygonal(g) for g in ts.geometry]
        ts = ts[ts.geometry.notna()].reset_index(drop=True)

        estimated = ts['status'].isin(ESTIMATED) & np.isfinite(ts['tilt'].astype(float))
        tilt    = ts['tilt'].astype(float).where(estimated)
        azimuth = ts['azimuth'].astype(float).where(ts['status'] == 'ok')
        surface = (ts.geometry.area / np.cos(np.radians(tilt))).where(estimated)

        # kWp from the surface with pypvroof's regression (fitted once on the
        # BDAPPV metadata; no tilt method involved since the tilt is given)
        reg = MetadataExtraction(p={'tilt-method': 'constant',
                                    'regression-type': self.method_ic,
                                    'regression-clusters': self.ic_clusters})
        kwp = [reg.compute_installed_capacity(None, t, a) if np.isfinite(a) else np.nan
               for t, a in zip(tilt, surface)]

        date_col = 'meta_date_fin_acquisition'
        out = gpd.GeoDataFrame({
            'tile_name' : ts['tile_name'].values,
            'tilt'      : tilt.values,
            'azimuth'   : azimuth.values,
            'surface'   : surface.values,
            'kWp'       : kwp,
            'dsm_status': ts['status'].values,
            'lidar_date': ts[date_col].values if date_col in ts.columns else None,
        }, geometry=ts.geometry.values, crs=2154)

        c = out.to_crs(4326).geometry.centroid
        out['lon'], out['lat'] = c.x.values, c.y.values
        out['installation_id'] = np.arange(len(out))
        out['on_building'] = None
        print('Characterization: {} installations from {} polygons, statuses {}.'.format(
            len(out), len(gdf), out['dsm_status'].value_counts().to_dict()))
        return out

    # ------------------------------------------------------------------

    def filter(self, df):
        """
        kWp window, then the BD TOPO building check. Rows without a kWp
        (no LiDAR estimate) are not judged by the window: kept for the
        post-processing.
        """
        n0 = len(df)
        known = df['kWp'].notna()
        in_window = (df['kWp'] > self.kwp_min) & (df['kWp'] < self.kwp_max)
        df = df[~known | in_window].copy()
        print('kWp window ]{}, {}[: {} / {} installations kept ({} without kWp, kept).'.format(
            self.kwp_min, self.kwp_max, len(df), n0, int((~known).sum())))

        if self.building_mode == 'off' or df.empty:
            print('Building check disabled.')
            return df

        by_tile = {}
        for iid, tile, geom in zip(df['installation_id'], df['tile_name'], df.geometry):
            by_tile.setdefault(tile, []).append((iid, geom))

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

    def export(self, df):
        df = df.sort_values('installation_id')
        pd.DataFrame(df[COLUMNS]).to_csv(
            os.path.join(self.outputs_dir, 'characteristics_{}.csv'.format(self.output_tag)), index=False)

        def num(v):
            return None if v is None or pd.isna(v) else float(v)

        features = []
        wgs = df.to_crs(4326).geometry.values
        for geom, row in zip(wgs, df.itertuples(index=False)):
            features.append({
                'type'      : 'Feature',
                'geometry'  : mapping(geom),        # shapely rings are closed
                'properties': {
                    'installation_id': int(row.installation_id),
                    'surface'        : num(row.surface),
                    'tilt'           : num(row.tilt),
                    'azimuth'        : num(row.azimuth),
                    'kWp'            : num(row.kWp),
                    'on_building'    : None if pd.isna(row.on_building) else bool(row.on_building),
                    'dsm_status'     : row.dsm_status,
                },
            })
        path = os.path.join(self.outputs_dir, 'arrays_characteristics_{}.geojson'.format(self.output_tag))
        with open(path, 'w') as f:
            geojson.dump(geojson.FeatureCollection(features), f)
        print('Exported {} installations.'.format(len(df)))

    # ------------------------------------------------------------------

    def run(self):
        with TIMINGS.stage('aggregation/initialize'):
            gdf = self.initialize()
        df = self.characterize(gdf)
        df = self.filter(df)
        with TIMINGS.stage('aggregation/export'):
            self.export(df)
