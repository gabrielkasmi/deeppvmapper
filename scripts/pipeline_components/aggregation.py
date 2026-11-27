# -*- coding: utf-8 -*-

"""
AGGREGATION

Takes arrays_{dpt}.geojson produced by segmentation, characterizes every
installation with pypvroof, checks the detections against BD TOPO buildings
(queried from the IGN WFS, no download), and writes the outputs:

  - characteristics_{dpt}.csv            one row per installation
  - arrays_characteristics_{dpt}.geojson same rows, with their polygons

One row = one installation = one continuous set of modules lying on one roof
plane. Several installations on the same roof are separate rows; with
enable_split, a polygon covering several roof planes is split and each plane
becomes its own row (own installation_id, own geometry). The link to the
building (rnb_id) and the commune are attached downstream.

Characterization (`characterization`):
  'lidar' (default) tilt and azimuth measured on the IGN LiDAR HD surface
                    model (pypvroof Theil-Sen, queried online), with the LUT
                    tilt / bounding-box azimuth as fallback where the LiDAR
                    gives no answer (no coverage, service error, ...)
  'lut'             LUT tilt + bounding-box azimuth only (historical method)
Surface and kWp are then derived from the tilt with pypvroof's regression.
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
           'tile_name', 'on_building', 'char_method', 'dsm_status', 'lidar_date']

# char_method values
LIDAR, LIDAR_FLAT, LUT, LUT_FALLBACK = 'lidar', 'lidar_flat', 'lut', 'lut_fallback'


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


def _feature(geom_wgs84):
    return {'type': 'Feature', 'geometry': mapping(geom_wgs84), 'properties': {}}


class Aggregation:
    """
    Steps:
      1. initialize   — load arrays GeoJSON
      2. characterize — tilt / azimuth (LiDAR or LUT), surface, kWp
      3. filter       — kWp window, then BD TOPO building check
                        (building_filter: 'drop' | 'flag' | 'off')
      4. export       — characteristics CSV + enriched GeoJSON
    """

    def __init__(self, configuration, dpt):
        self.temp_dir      = configuration.get('temp_dir')
        self.outputs_dir   = configuration.get('outputs_dir')
        self.dpt           = dpt

        self.characterization = configuration.get('characterization', 'lidar')
        if self.characterization not in ('lidar', 'lut'):
            raise ValueError("characterization must be 'lidar' or 'lut', got {!r}".format(
                self.characterization))
        self.dsm_service   = configuration.get('dsm_service', 'fr-lidar')
        self.dsm_workers   = int(configuration.get('dsm_workers', 8))
        self.enable_split  = bool(configuration.get('enable_split', True))
        self.prefilter     = float(configuration.get('lidar_prefilter_margin', 2.0))

        # LUT / bounding box: the 'lut' method, and the fallback of 'lidar'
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
        """arrays_{dpt}.geojson as a GeoDataFrame in Lambert 93 (+ tile_name)."""
        print('Loading data for department {}...'.format(self.dpt))
        with open(os.path.join(self.outputs_dir, 'arrays_{}.geojson'.format(self.dpt))) as f:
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

    def _extractor(self):
        return MetadataExtraction(p={
            'tilt-method'        : self.method_tilt,
            'azimuth-method'     : self.method_az,
            'regression-type'    : self.method_ic,
            'regression-clusters': self.ic_clusters,
            'constant-tilt'      : self.constant_tilt,
        })

    def characterize(self, gdf):
        """
        One row per installation (one per roof plane when split), with
        tilt, azimuth, surface, kWp, lat, lon, char_method, dsm_status,
        lidar_date and the geometry (Lambert 93).
        """
        ext = self._extractor()

        # LUT pass on every polygon: the 'lut' result, the LiDAR fallback, and
        # the pre-filter that spares LiDAR queries for polygons far outside
        # the kWp window (they would be dropped whatever their tilt).
        print('Extracting characteristics (LUT tilt / bounding-box azimuth)...')
        with TIMINGS.stage('aggregation/pypvroof_lut'):
            lut = ext.extract_all_characteristics(gdf.to_crs(4326)[['geometry']])
        lut = lut.rename(columns={'installed_capacity': 'kWp'})

        base = pd.DataFrame({
            'tile_name'  : gdf['tile_name'].values,
            'tilt'       : lut['tilt'].values,
            'azimuth'    : lut['azimuth'].values,
            'surface'    : lut['surface'].values,
            'kWp'        : lut['kWp'].values,
            'char_method': LUT,
            'dsm_status' : None,
            'lidar_date' : None,
        })
        base = gpd.GeoDataFrame(base, geometry=gdf.geometry.values, crs=2154)

        if self.characterization == 'lut':
            out = base
        else:
            m = self.prefilter
            to_lidar = (base['kWp'] > self.kwp_min / m) & (base['kWp'] < self.kwp_max * m)
            print('LiDAR characterization (service={}, split={}, {} threads): {} / {} '
                  'polygons ({} far outside the kWp window keep the LUT values)...'.format(
                      self.dsm_service, self.enable_split, self.dsm_workers,
                      int(to_lidar.sum()), len(base), int((~to_lidar).sum())))
            with TIMINGS.stage('aggregation/lidar'):
                ts = characterize_roofs(gdf.loc[to_lidar.values, ['tile_name', 'geometry']],
                                        self.dsm_service, split=self.enable_split,
                                        workers=self.dsm_workers)
            with TIMINGS.stage('aggregation/lidar_postprocess'):
                rows = self._resolve_lidar(ts, ext)
            out = pd.concat([rows, base[~to_lidar.values]], ignore_index=True)
            out = gpd.GeoDataFrame(out, geometry='geometry', crs=2154)
            counts = out['char_method'].value_counts().to_dict()
            print('Characterization: {} installations from {} polygons {}.'.format(
                len(out), len(base), counts))

        c = out.to_crs(4326).geometry.centroid
        out['lon'], out['lat'] = c.x.values, c.y.values
        out['installation_id'] = np.arange(len(out))
        out['on_building'] = None
        return out

    def _resolve_lidar(self, ts, ext):
        """
        Theil-Sen rows -> final values. ok: LiDAR tilt + azimuth; flat: LiDAR
        tilt, bounding-box azimuth (undefined on a flat plane); anything else:
        LUT tilt + bounding-box azimuth on the (possibly split) geometry.
        Surface and kWp always follow from the retained tilt.
        """
        ts = ts.copy()
        ts['geometry'] = [_polygonal(g) for g in ts.geometry]
        ts = ts[ts.geometry.notna()]
        wgs = ts.to_crs(4326).geometry.values
        date_col = 'meta_date_fin_acquisition'
        recs = []
        for i, row in enumerate(ts.itertuples(index=False)):
            feat = _feature(wgs[i])
            status = row.status
            if status == 'ok' and np.isfinite(row.tilt) and np.isfinite(row.azimuth):
                tilt, az, method = float(row.tilt), float(row.azimuth), LIDAR
            elif status == 'flat' and np.isfinite(row.tilt):
                tilt, az, method = float(row.tilt), ext.compute_azimuth(feat), LIDAR_FLAT
            else:
                tilt, az, method = ext.compute_tilt(feat), ext.compute_azimuth(feat), LUT_FALLBACK
            surface = ext.compute_surface(feat, tilt)
            recs.append({
                'tile_name'  : row.tile_name,
                'tilt'       : tilt,
                'azimuth'    : az,
                'surface'    : surface,
                'kWp'        : ext.compute_installed_capacity(feat, tilt, surface),
                'char_method': method,
                'dsm_status' : status,
                'lidar_date' : getattr(row, date_col, None) if date_col in ts.columns else None,
                'geometry'   : ts.geometry.values[i],
            })
        return pd.DataFrame(recs)

    # ------------------------------------------------------------------

    def filter(self, df):
        """kWp window, then the BD TOPO building check."""
        n0 = len(df)
        df = df[(df['kWp'] > self.kwp_min) & (df['kWp'] < self.kwp_max)].copy()
        print('kWp window ]{}, {}[: {} / {} installations kept.'.format(
            self.kwp_min, self.kwp_max, len(df), n0))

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
            os.path.join(self.outputs_dir, 'characteristics_{}.csv'.format(self.dpt)), index=False)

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
                    'char_method'    : row.char_method,
                },
            })
        path = os.path.join(self.outputs_dir, 'arrays_characteristics_{}.geojson'.format(self.dpt))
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
