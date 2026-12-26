# -*- coding: utf-8 -*-

"""
CHARACTERIZATION

Measures tilt, azimuth, surface and kWp of every detected polygon, through
the chain: primary surface model (LiDAR) -> fallback surface model (Correl)
-> imputation. Also handles the split of polygons covering several roof
planes and the recharacterization of rows whose building is newer than the
surface model.

The entry point is the Characterizer class:

    characterizer = Characterizer(configuration, region)
    df, context   = characterizer.characterize(gdf)

`context` holds the state the post-processing needs (original polygons,
LiDAR tilt reference for imputation).
"""

import sys
import threading
import time

sys.path.append('../src')

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import config
import fallback
import splits
from timing import TIMINGS

from pypvroof import installed_capacity
from pypvroof.bulk import characterize_roofs


# Theil-Sen statuses that come with a tilt (azimuth undefined when flat)
ESTIMATED = ('ok', 'flat')
# statuses worth querying again: transient service failures
RETRY = ('service_error', 'error')
# status of a plane left without a value while its polygon has measured planes
UNMEASURED_PART = 'too_few_points'
# LiDAR (or Correl) plane steeper than max_lidar_tilt: not kept
TOO_STEEP = 'too_steep'
# LiDAR older than the building: characterized again with the Correl
UPDATED = 'updated'
# status of the polygons when the region has no surface model
NO_SERVICE = 'no_service'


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


def measure(polygons, service, split, workers, retries=1, max_stage_s=None,
            heartbeat_s=60.0, label='LiDAR'):
    """
    pypvroof characterization of polygons (GeoDataFrame, index = polygon_id),
    with the polygons that met a transient service error queried again up to
    `retries` times. Returns the pypvroof rows (parent_id = polygon_id).

    The pypvroof call runs in a daemon thread so the stage is observable and
    bounded: a heartbeat line every `heartbeat_s` seconds while it runs, and a
    hard deadline `max_stage_s` (seconds, whole stage including retries) that
    aborts with TimeoutError. Why: a degraded service can trickle data and
    keep every read timeout reset, so the pypvroof per-request timeout never
    fires and the stage hangs silently (seen live on the GUGiK WCS). The
    daemon thread dies with the process; the resume state is kept for a rerun.
    """
    if service is None or not len(polygons):     # no surface model (or nothing to measure): unmeasured
        return gpd.GeoDataFrame({'parent_id': polygons.index.values, 'part': 0, 'status': NO_SERVICE,
                                 'tilt': np.nan, 'azimuth': np.nan},
                                geometry=polygons.geometry.values, crs=polygons.crs)

    def run(sub):
        ts = characterize_roofs(sub[['geometry']], service, split=split, workers=workers)
        ts['geometry'] = [_polygonal(g) for g in ts.geometry]
        return ts[ts.geometry.notna()]

    started = time.monotonic()

    def run_guarded(sub):
        box = {}

        def target():
            try:
                box['result'] = run(sub)
            except Exception as e:      # noqa: BLE001 - re-raised in the caller thread
                box['error'] = e

        t = threading.Thread(target=target, daemon=True)
        t.start()
        while True:
            t.join(heartbeat_s)
            if not t.is_alive():
                break
            elapsed = time.monotonic() - started
            if max_stage_s and elapsed >= max_stage_s:
                raise TimeoutError(
                    '{} stage exceeded max_stage_s={}s after {:.0f}s ({} polygons, '
                    'service={}) - service probably degraded; aborting, resume state '
                    'kept for a rerun'.format(label, max_stage_s, elapsed, len(sub), service))
            print('{} characterization: still running after {:.0f}s ({} polygons, '
                  'service={})...'.format(label, elapsed, len(sub), service), flush=True)
        if 'error' in box:
            raise box['error']
        return box['result']

    ts = run_guarded(polygons)
    for attempt in range(retries):
        failed = ts.loc[ts['status'].isin(RETRY), 'parent_id'].unique()
        if not len(failed):
            break
        print('{}: {} polygons with a service error, querying again ({}/{})...'.format(
            service, len(failed), attempt + 1, retries))
        again = run_guarded(polygons.loc[failed])
        ts = pd.concat([ts[~ts['parent_id'].isin(failed)], again], ignore_index=True)
    return ts.reset_index(drop=True)


def combine(polygons, lidar, correl=None, max_tilt=None, date_col=None):
    """
    Measured rows of the chain LiDAR -> Correl, one row per roof plane.

    polygons : GeoDataFrame of the input polygons (index = polygon_id,
               tile_name, geometry)
    lidar    : pypvroof rows of the LiDAR pass (parent_id, part, status,
               tilt, azimuth, meta_date_fin_acquisition...)
    correl   : pypvroof rows of the Correl pass on (a subset of) the polygons
               without a LiDAR estimate, or None
    max_tilt : Correl tilts above it are not kept (correl_status 'too_steep')
    date_col : name of the pypvroof metadata column holding the acquisition
               date of the primary surface model (region.dsm_date_column)
    Returns a GeoDataFrame with polygon_id, part, tile_name, tilt, azimuth,
    tilt_method, azimuth_method, lidar_status, correl_status, lidar_date.
    """
    lidar = lidar.copy()
    est = lidar['status'].isin(ESTIMATED) & np.isfinite(lidar['tilt'].astype(float))
    measured_poly = est.groupby(lidar['parent_id']).transform('any')

    # planes of measured polygons: keep, unmeasured planes -> too_few_points
    rows = lidar[measured_poly].copy()
    unmeasured = ~est[measured_poly] & (rows['status'] != TOO_STEEP)    # too_steep stays as is
    rows.loc[unmeasured, 'status'] = UNMEASURED_PART
    rows['source'] = np.where(est[measured_poly], fallback.LIDAR, None)

    # polygons without any LiDAR estimate: back to the original polygon, one
    # row, with the LiDAR status (of its largest part when it was split)
    rest = lidar[~measured_poly].copy()
    rest['_a'] = rest.geometry.area
    rest = rest.sort_values('_a', ascending=False).drop_duplicates('parent_id')
    empty = gpd.GeoDataFrame({
        'parent_id': rest['parent_id'].values, 'part': 0, 'status': rest['status'].values,
        'tilt': np.nan, 'azimuth': np.nan, 'source': None,
    }, geometry=polygons.loc[rest['parent_id'].values].geometry.values, crs=polygons.crs)
    empty[date_col] = None
    empty['correl_status'] = None

    if correl is not None and len(correl):
        c = correl.drop_duplicates('parent_id').set_index('parent_id')
        hit = empty['parent_id'].isin(c.index)
        cs = c.loc[empty.loc[hit, 'parent_id']]
        empty.loc[hit, 'correl_status'] = cs['status'].values
        ok = hit.copy()
        ok[hit] = (cs['status'].isin(ESTIMATED) & np.isfinite(cs['tilt'].astype(float))).values
        if max_tilt is not None:
            steep = hit.copy()
            steep[hit] = (ok[hit].values & (cs['tilt'].astype(float) > max_tilt).values)
            empty.loc[steep, 'correl_status'] = TOO_STEEP
            ok &= ~steep
        cs_ok = c.loc[empty.loc[ok, 'parent_id']]
        empty.loc[ok, 'tilt'] = cs_ok['tilt'].astype(float).values
        empty.loc[ok, 'azimuth'] = np.where(cs_ok['status'] == 'ok', cs_ok['azimuth'].astype(float), np.nan)
        empty.loc[ok, 'source'] = fallback.CORREL

    rows['correl_status'] = None
    cols = ['parent_id', 'part', 'status', 'tilt', 'azimuth', 'source', date_col,
            'correl_status', 'geometry']
    for col in cols:
        if col not in rows.columns:
            rows[col] = None
    out = pd.concat([rows[cols], empty[cols]], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry='geometry', crs=polygons.crs)
    out = out.sort_values(['parent_id', 'part']).reset_index(drop=True)

    tilt = out['tilt'].astype(float).where(out['source'].notna())
    flat_or_none = (out['source'].isna()) | \
        ((out['source'] == fallback.LIDAR) & (out['status'] != 'ok')) | \
        ((out['source'] == fallback.CORREL) & (out['correl_status'] != 'ok'))
    azimuth = out['azimuth'].astype(float).where(~flat_or_none)
    res = gpd.GeoDataFrame({
        'polygon_id'    : out['parent_id'].values,
        'part'          : out['part'].astype(int).values,
        'tile_name'     : polygons.loc[out['parent_id'].values, 'tile_name'].values,
        'tilt'          : tilt.values,
        'azimuth'       : azimuth.values,
        'tilt_method'   : out['source'].values,
        'azimuth_method': np.where(np.isfinite(azimuth), out['source'], None).astype(object),
        'lidar_status'  : out['status'].values,
        'correl_status' : out['correl_status'].values,
        'lidar_date'    : np.where(out['source'] == fallback.LIDAR, out[date_col], None),
    }, geometry=out.geometry.values, crs=polygons.crs)
    res['n_parts'] = res.groupby('polygon_id')['part'].transform('size').values
    return res


class Characterizer:
    """
    Characterization of the detected polygons: tilt, azimuth, surface, kWp.

    Steps:
      1. Primary surface model (LiDAR or LOD2), with split into roof planes
      2. Fallback surface model (Correl) on the polygons left without a value
      3. Split rules (merge back over-split polygons)
      4. Imputation (department median tilt, bbox azimuth, region default)
      5. Surface and kWp
    """

    def __init__(self, configuration, region):
        self.region          = region
        self.crs             = region.crs
        self.dsm_service     = region.dsm_primary              # None = no surface model
        self.correl_service  = region.dsm_fallback or 'none'
        self.date_col        = region.dsm_date_column or 'meta_date_fin_acquisition'
        self.default_tilt    = region.default_tilt
        self.dsm_workers     = region.dsm_workers or 8
        self.dsm_retries     = int(configuration.get('dsm_retries', 1))
        # Hard budget of a surface-model stage (seconds). config.yml
        # 'dsm_max_stage_s' wins over the profile's dsm.max_stage_s.
        # Default 4 h: generous because legitimate stages can be long (fr-lidar
        # scales with the department size — 166 s already on a 3x3 km test
        # bbox in campaign c20261226), while still bounding an infinite hang
        # from a trickling service. Regions with fast services can lower it
        # via dsm.max_stage_s in their profile.
        ms = configuration.get('dsm_max_stage_s') or getattr(region, 'dsm_max_stage_s', None)
        self.max_stage_s     = float(ms) if ms is not None else 14400.0
        self.enable_split    = bool(configuration.get('enable_split', True))
        self.fallback_min_area = float(configuration.get('fallback_min_area', 4.0))
        self.capacity_method = config.choice(configuration, 'capacity_method', 'linear',
                                             ('linear', 'clustered'))
        self.kwp_per_m2      = float(configuration.get('kwp_per_m2', 0.1319))
        self.ic_clusters     = int(configuration.get('ic_clusters', 4))

        self.tilt_fallback    = config.choice(configuration, 'tilt_fallback', 'dpt_size_median',
                                              ('none', 'dpt_size_median'))
        self.azimuth_fallback = config.choice(configuration, 'azimuth_fallback', 'bbox', ('none', 'bbox'))
        self.fallback_min_group  = int(configuration.get('fallback_min_group', 30))
        self.bbox_min_elongation = float(configuration.get('bbox_min_elongation', 1.3))

        max_tilt = configuration.get('max_lidar_tilt', 60.0)
        self.max_lidar_tilt = None if max_tilt in (None, '', 'none') else float(max_tilt)

        self.split_rules      = bool(configuration.get('split_rules', True))
        self.split_params     = config.split_params(configuration)

        # kWp window: needed by recharacterize_outdated for the re-filter
        self.kwp_min, self.kwp_max = config.kwp_window(configuration)

    # ------------------------------------------------------------------

    def characterize(self, gdf):
        """
        One row per installation (roof plane), with tilt, azimuth, surface,
        kWp, lat, lon, the traceability columns and the geometry (working CRS).

        Returns (df, context): the characterized rows and a dict holding the
        state the post-processing needs ('polygons', 'tilt_ref').
        """
        if self.dsm_service == 'auto':
            c = gdf.geometry.union_all().centroid if len(gdf) else None
            ll = gpd.GeoSeries([c], crs=gdf.crs).to_crs(4326).iloc[0] if c is not None else None
            self.dsm_service = self.region.resolve_dsm('auto', (ll.x, ll.y) if ll is not None else None)
            print('Surface model (auto): {}.'.format(self.dsm_service or 'none covers the zone'))
        if self.correl_service == 'auto':
            self.correl_service = 'none'
        print('LiDAR characterization of {} polygons (service={}, split={}, {} threads, '
              'max_stage_s={})...'.format(
                  len(gdf), self.dsm_service, self.enable_split, self.dsm_workers,
                  self.max_stage_s))
        with TIMINGS.stage('aggregation/lidar'):
            lidar = measure(gdf, self.dsm_service, self.enable_split, self.dsm_workers,
                            self.dsm_retries, max_stage_s=self.max_stage_s, label='LiDAR')
        lidar = self._cap_tilt(lidar)

        correl = None
        if self.correl_service != 'none':
            est = lidar['status'].isin(ESTIMATED).groupby(lidar['parent_id']).any()
            todo = est.index[~est.values]
            todo = todo[gdf.loc[todo].geometry.area.values >= self.fallback_min_area]
            if len(todo):
                print('Correl characterization of {} polygons without a LiDAR estimate (too steep '
                      'included) (service={}, no split)...'.format(len(todo), self.correl_service))
                with TIMINGS.stage('aggregation/correl'):
                    correl = measure(gdf.loc[todo], self.correl_service, False,
                                     self.dsm_workers, self.dsm_retries,
                                     max_stage_s=self.max_stage_s, label='Correl')

        out = combine(gdf, lidar, correl, self.max_lidar_tilt, self.date_col)
        if self.split_rules and self.enable_split:
            out, counts = splits.resolve(out, gdf, **self.split_params)
            if counts:
                print('Split polygons: {} (kept split: opposite, flat; merged back: same; '
                      'merged and flagged for review: other, multi; merged, to be dropped '
                      'unless on a roof: max).'.format(counts))
        else:
            out['split_category'], out['review'], out['plane_surface'] = None, False, np.nan
        area = out.geometry.area.values                       # projected, m2
        tilt = out['tilt'].astype(float).values
        azimuth = out['azimuth'].astype(float).values
        tilt_method = out['tilt_method'].values.astype(object)
        azimuth_method = out['azimuth_method'].values.astype(object)

        if self.tilt_fallback == 'dpt_size_median':
            tilt, filled = fallback.fill_tilt(area, tilt, self.fallback_min_group,
                                              ref=(tilt_method == fallback.LIDAR))
            tilt_method = np.where(pd.notna(filled), filled, tilt_method).astype(object)
        tilt, tilt_method = self._default_tilt(tilt, tilt_method)
        if self.azimuth_fallback == 'bbox':
            # only the rows with no measurement at all; flat planes stay empty
            unmeasured = pd.isna(out['tilt_method']).values
            azimuth, filled = fallback.fill_azimuth(out.geometry.values, azimuth, unmeasured,
                                                    self.bbox_min_elongation)
            azimuth_method = np.where(pd.notna(filled), filled, azimuth_method).astype(object)

        out['tilt'], out['azimuth'] = tilt, azimuth
        out['tilt_method'], out['azimuth_method'] = tilt_method, azimuth_method
        # kept for a second characterization in the post-processing (LiDAR older than the building)
        lid = (tilt_method == fallback.LIDAR)
        tilt_ref = (area[lid], tilt[lid])
        out['surface'] = area / np.cos(np.radians(tilt))      # NaN where no tilt
        merged = out['plane_surface'].notna().values           # merged split: sum of its planes
        out.loc[merged, 'surface'] = out.loc[merged, 'plane_surface']
        out = out.drop(columns='plane_surface')

        # kWp from the surface (capacity_method: linear, or pypvroof's clustered regression)
        out['kWp'] = self._kwp(out['surface'])
        self._lonlat(out)
        out['installation_id'] = np.arange(len(out))
        for col in ('on_building', 'on_parking', 'in_solar_farm'):
            out[col] = None

        tm = pd.Series(out['tilt_method']).fillna('none').value_counts().to_dict()
        am = pd.Series(out['azimuth_method']).fillna('none').value_counts().to_dict()
        print('Characterization: {} installations from {} polygons; tilt {}, azimuth {}.'.format(
            len(out), len(gdf), tm, am))
        context = {'polygons': gdf, 'tilt_ref': tilt_ref}
        return out, context

    # ------------------------------------------------------------------

    def _default_tilt(self, tilt, tilt_method):
        """Rows still without a tilt (nothing measured in the run): region default_tilt, if any."""
        tilt = np.asarray(tilt, float)
        if self.default_tilt is None or self.tilt_fallback == 'none':
            return tilt, tilt_method
        miss = ~np.isfinite(tilt)
        tilt = np.where(miss, self.default_tilt, tilt)
        tilt_method = np.where(miss, fallback.DEFAULT, tilt_method).astype(object)
        return tilt, tilt_method

    def _cap_tilt(self, lidar):
        """LiDAR planes steeper than max_lidar_tilt: status 'too_steep', no tilt / azimuth."""
        if self.max_lidar_tilt is None or lidar.empty:
            return lidar
        steep = lidar['status'].isin(ESTIMATED) & (lidar['tilt'].astype(float) > self.max_lidar_tilt)
        if steep.any():
            lidar = lidar.copy()
            lidar.loc[steep, 'status'] = TOO_STEEP
            lidar.loc[steep, ['tilt', 'azimuth']] = np.nan
        print('LiDAR planes steeper than {} deg: {} (not kept, Correl then imputation).'.format(
            self.max_lidar_tilt, int(steep.sum())))
        return lidar

    def _kwp(self, surface):
        """
        kWp from the surface (NaN where no surface): kwp_per_m2 x surface
        ('linear'), or pypvroof's clustered regression ('clustered').
        """
        surface = np.asarray(surface, dtype=float)
        if self.capacity_method == 'clustered':
            return installed_capacity(surface, 'clustered', clusters=self.ic_clusters).tolist()
        return (self.kwp_per_m2 * surface).tolist()

    @staticmethod
    def _lonlat(df):
        c = df.geometry.centroid.to_crs(4326)              # centroid in the working CRS
        df['lon'], df['lat'] = c.x.values, c.y.values

    def recharacterize_outdated(self, df, building_date, bulk, context):
        """
        Rows measured with a LiDAR older than their building (BD TOPO
        date_creation later than lidar_date, bulk days ignored): their whole
        polygon is characterized again with the Correl (no split), then
        imputed when the Correl gives nothing; one row per polygon,
        lidar_status 'updated'. The kWp window is applied again to these rows.

        context : {'polygons': gdf, 'tilt_ref': (area, tilt)} from characterize()
        """
        bstr = df['installation_id'].map(building_date)
        bdate = pd.to_datetime(bstr, errors='coerce', format='%Y-%m-%d')
        ldate = pd.to_datetime(df['lidar_date'], errors='coerce')
        newer = ((df['tilt_method'] == fallback.LIDAR) & ldate.notna() & bdate.notna()
                 & ~bstr.isin(bulk) & (bdate > ldate))
        pids = pd.unique(df.loc[newer, 'polygon_id'])
        print('LiDAR older than the building: {} rows, {} polygons characterized again '
              '({} bulk days ignored).'.format(int(newer.sum()), len(pids), len(bulk)))
        if not len(pids):
            return df

        polys = context['polygons'].loc[pids]
        c = measure(polys, self.correl_service, False, self.dsm_workers, self.dsm_retries,
                    max_stage_s=self.max_stage_s, label='Correl (recharacterize)')
        c = c.drop_duplicates('parent_id').set_index('parent_id').reindex(pids)
        status = c['status'].values.astype(object)
        ctilt = c['tilt'].astype(float).values
        ok = pd.Series(status).isin(ESTIMATED).values & np.isfinite(ctilt)
        steep = ok & (ctilt > self.max_lidar_tilt) if self.max_lidar_tilt is not None else np.zeros(len(ok), bool)
        ok &= ~steep
        area = polys.geometry.area.values
        tilt = np.where(ok, ctilt, np.nan)
        azimuth = np.where(ok & (status == 'ok'), c['azimuth'].astype(float).values, np.nan)
        tilt_method = np.where(ok, fallback.CORREL, None).astype(object)
        azimuth_method = np.where(np.isfinite(azimuth), fallback.CORREL, None).astype(object)
        if self.tilt_fallback == 'dpt_size_median':
            ref_area, ref_tilt = context['tilt_ref']
            n = len(ref_area)
            filled, method = fallback.fill_tilt(np.r_[ref_area, area], np.r_[ref_tilt, tilt],
                                                self.fallback_min_group,
                                                ref=np.r_[np.ones(n, bool), np.zeros(len(area), bool)])
            tilt, method = filled[n:], method[n:]
            tilt_method = np.where(pd.notna(method), method, tilt_method).astype(object)
        tilt, tilt_method = self._default_tilt(tilt, tilt_method)
        if self.azimuth_fallback == 'bbox':
            azimuth, filled = fallback.fill_azimuth(polys.geometry.values, azimuth, ~ok,
                                                    self.bbox_min_elongation)
            azimuth_method = np.where(pd.notna(filled), filled, azimuth_method).astype(object)

        old = df[df['polygon_id'].isin(pids)]
        new = old.sort_values('installation_id').drop_duplicates('polygon_id').set_index('polygon_id').loc[pids]
        new = gpd.GeoDataFrame(new.reset_index(), geometry=polys.geometry.values, crs=df.crs)
        new['part'], new['n_parts'], new['split_category'] = 0, 1, None
        new['tilt'], new['azimuth'] = tilt, azimuth
        new['tilt_method'], new['azimuth_method'] = tilt_method, azimuth_method
        new['lidar_status'] = UPDATED
        new['correl_status'] = np.where(steep, TOO_STEEP, status).astype(object)
        new['surface'] = area / np.cos(np.radians(tilt))
        new['kWp'] = self._kwp(new['surface'])
        self._lonlat(new)
        new['review'] = old.groupby('polygon_id')['review'].any().reindex(pids).fillna(False).values.astype(bool)
        kept = config.kwp_kept(new['kWp'], self.kwp_min, self.kwp_max)
        print('Characterized again: {} with the Correl, {} imputed; {} dropped by the kWp window.'.format(
            int(ok.sum()), int((~ok).sum()), int((~kept).sum())))
        out = pd.concat([df[~df['polygon_id'].isin(pids)], new[kept][df.columns]], ignore_index=True)
        return gpd.GeoDataFrame(out, geometry='geometry', crs=df.crs)
