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
projected area / cos(tilt), kWp from pypvroof's surface regression.
Where the LiDAR gives no estimate (no coverage, service error, too few
points...), the reason is in dsm_status and, by default, tilt / azimuth /
surface / kWp are left empty; on a flat plane the azimuth is empty
(undefined). Optional fallbacks (see fallback.py) fill them instead:
tilt_fallback 'dpt_size_median' (median LiDAR tilt of the run in the same
class of projected area) and azimuth_fallback 'bbox' (normal to the long side
of the polygon's rotated bounding box). tilt_method / azimuth_method tell
'lidar' measurements from estimates.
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
import fallback
from timing import TIMINGS

from pypvroof import MetadataExtraction
from pypvroof.bulk import characterize_roofs


COLUMNS = ['installation_id', 'surface', 'tilt', 'azimuth', 'kWp', 'lat', 'lon',
           'tile_name', 'on_building', 'dsm_status', 'lidar_date',
           'tilt_method', 'azimuth_method']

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

        self.tilt_fallback    = configuration.get('tilt_fallback') or 'none'
        self.azimuth_fallback = configuration.get('azimuth_fallback') or 'none'
        if self.tilt_fallback not in ('none', 'dpt_size_median'):
            raise ValueError("tilt_fallback must be 'none' or 'dpt_size_median', got {!r}".format(self.tilt_fallback))
        if self.azimuth_fallback not in ('none', 'bbox'):
            raise ValueError("azimuth_fallback must be 'none' or 'bbox', got {!r}".format(self.azimuth_fallback))
        self.fallback_min_group  = int(configuration.get('fallback_min_group', 30))
        self.bbox_min_elongation = float(configuration.get('bbox_min_elongation', 1.3))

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
        area    = ts.geometry.area.values                      # projected, m2
        tilt    = ts['tilt'].astype(float).where(estimated).values
        azimuth = ts['azimuth'].astype(float).where(ts['status'] == 'ok').values
        tilt_method    = np.where(estimated, fallback.LIDAR, None).astype(object)
        azimuth_method = np.where(np.isfinite(azimuth), fallback.LIDAR, None).astype(object)

        # Optional fallbacks for the installations without a LiDAR estimate
        if self.tilt_fallback == 'dpt_size_median':
            tilt, tilt_method = fallback.fill_tilt(area, tilt, self.fallback_min_group)
        if self.azimuth_fallback == 'bbox':
            # flat planes keep an empty azimuth: undefined, not missing
            azimuth, azimuth_method = fallback.fill_azimuth(
                ts.geometry.values, azimuth, ~estimated.values, self.bbox_min_elongation)
        n_fill = int(np.isin(tilt_method, [fallback.DPT_SIZE_MEDIAN, fallback.DPT_MEDIAN]).sum())
        if self.tilt_fallback != 'none' or self.azimuth_fallback != 'none':
            print('Fallbacks: {} tilts ({}), {} azimuths ({}).'.format(
                n_fill, self.tilt_fallback, int((azimuth_method == fallback.BBOX).sum()),
                self.azimuth_fallback))

        tilt    = pd.Series(tilt, index=ts.index)
        surface = area / np.cos(np.radians(tilt))              # NaN where no tilt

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
            'azimuth'   : azimuth,
            'surface'   : surface.values,
            'kWp'       : kwp,
            'dsm_status': ts['status'].values,
            'lidar_date': ts[date_col].values if date_col in ts.columns else None,
            'tilt_method'   : tilt_method,
            'azimuth_method': azimuth_method,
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
        (no LiDAR estimate and no tilt fallback) are not judged by the
        window: kept for the post-processing. With tilt_fallback, every row
        has a kWp and the window applies to all of them.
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
                    'tilt_method'    : row.tilt_method,
                    'azimuth_method' : row.azimuth_method,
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
