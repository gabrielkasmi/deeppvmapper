# -*- coding: utf-8 -*-

"""
AGGREGATION

Takes arrays_{dpt}_{year}.geojson produced by segmentation (detections merged
within and across tiles), characterizes every polygon, post-processes the
installations and writes the outputs:

  - characteristics_{dpt}_{year}.csv            one row per installation
  - arrays_characteristics_{dpt}_{year}.geojson same rows and columns, with
                                                their polygons

One row = one installation = one continuous set of modules lying on one roof
plane. A polygon covering several roof planes is split by the LiDAR (each
plane becomes its own row, own installation_id, own geometry; polygon_id,
part and n_parts link the planes of a polygon). The link to the building
(rnb_id) and the commune are attached downstream.

Characterization (tilt, azimuth; then surface and kWp), applied to the
polygons of arrays, each step only on what the previous one left empty:
  1. LiDAR HD  — IGN LiDAR HD surface model (pypvroof Theil-Sen), with the
                 split into roof planes. A plane left without a value while
                 other planes of its polygon are measured is set to
                 too_few_points. Service errors are retried before falling
                 back.
     A LiDAR plane steeper than max_lidar_tilt (60 deg: beyond, mostly
                 facades and fitting artefacts on small polygons) is not kept:
                 lidar_status 'too_steep'.
  2. Correl    — IGN MNS Correl (computed from the BD ORTHO images, so
                 available wherever the images are), on the original polygon,
                 without split (its noise creates spurious planes), for the
                 polygons with no LiDAR estimate (>= fallback_min_area m2).
                 A Correl tilt above max_lidar_tilt is not kept either
                 (correl_status 'too_steep').
  3. Imputation — tilt: median LiDAR tilt of the department in the same class
                 of projected area; azimuth: normal to the long side of the
                 rotated bounding box (elongated polygons only). See fallback.py.
Both surface models use the same estimator and the same threshold: a plane
below 5 deg is 'flat', with an empty azimuth (undefined, not missing, never
imputed). Then surface = projected area / cos(tilt), and kWp = kwp_per_m2 x
surface (capacity_method 'linear', default; kwp_per_m2 = 0.1319 in
config.yml, the slope through the origin of the capacity on the surface on
BDAPPV). capacity_method 'clustered' uses pypvroof's clustered regression
instead (ic_clusters surface classes, one coefficient each).
Traceability: tilt_method ('lidar' | 'correl' | 'dpt_size_median' |
'dpt_median'), azimuth_method ('lidar' | 'correl' | 'bbox'), lidar_status
(LiDAR status: why there is no LiDAR value), correl_status (status of the
Correl pass, empty when not queried), lidar_date.

Split polygons (split_rules, scripts/src/splits.py): two opposite or two flat
planes stay split; two planes of the same orientation are merged back; other
pairs and 3+ planes are merged back and flagged review=True; polygons at
the plane cap (split_max_planes) are merged back, to be dropped by the
post-processing (mostly ground-mounted plants). The category (working column split_category)
is not exported: n_parts > 1 marks a kept split, review the rows to check.

Post-processing, on each output row (plane):
  1. kWp window: rows with kWp <= kwp_min (or >= kwp_max when set) are dropped.
  2. Solar farms: rows on a BD TOPO ground-mounted / agrivoltaic or floating
     PV plant are dropped (in_solar_farm). Rooftop plants are kept.
  3. Buildings: a row is kept when it lies on a BD TOPO building
     (on_building) or on a car park, OSM or BD TOPO (on_parking, solar
     carports, which BD TOPO does not map as buildings). Unknown (service down) is kept.
     LiDAR older than the building (lidar_outdated_check): the same WFS query
     returns the date_creation of the building each row overlaps most. A
     LiDAR-measured row whose building was created after the LiDAR
     acquisition (lidar_date) is characterized again: its whole polygon goes
     to the Correl (no split), then imputation when the Correl gives nothing;
     lidar_status 'updated', lidar_date keeps the date of the
     outdated LiDAR. Bulk days (more than bulk_date_share of the fetched
     buildings created the same day: database loads) are ignored. The kWp
     window is applied again to the rows characterized again. Skipped when
     the building check is off or BD TOPO did not answer for the tile.
     Polygons at the plane cap (split_category 'max', mostly ground plants)
     are kept only on a BD TOPO building, on a car park or in a BD TOPO
     rooftop PV plant (max_split_filter), even with building_filter flag/off;
     the ones kept are flagged review=True.
  4. Carports (carport_merge): the installations on a car park and off
     buildings are merged into one row per car park (scripts/src/carports.py):
     MultiPolygon of the detected polygons, summed surface, weighted median
     tilt, weighted circular mean azimuth, kWp recomputed.
     is_carport (exported): on a car park and not on a building, the rule of
     the merge; empty when the car parks are unknown.
BD TOPO is queried on the WFS per tile (cached in temp_dir); the OSM car parks
come from the Geofabrik regional extract (downloaded into temp_dir).
Sources: IGN (BD ORTHO, LiDAR HD, MNS Correl, BD TOPO), (c) OpenStreetMap
contributors (ODbL).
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
import carports
import fallback
import splits
from region import load_region
from timing import TIMINGS

from pypvroof import installed_capacity
from pypvroof.bulk import characterize_roofs


COLUMNS = ['installation_id', 'polygon_id', 'part', 'n_parts',
           'surface', 'tilt', 'azimuth', 'kWp', 'lat', 'lon', 'tile_name',
           'tilt_method', 'azimuth_method', 'lidar_status', 'correl_status', 'lidar_date',
           'on_building', 'on_parking', 'is_carport', 'in_solar_farm', 'review']
# working columns (e.g. split_category, used by the post-processing) are
# left out of the outputs: export writes COLUMNS only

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
DATE_COL = 'meta_date_fin_acquisition'   # France (fr-lidar); other regions: region.dsm_date_column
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


def _choice(configuration, key, default, allowed):
    value = configuration.get(key)
    value = default if value is None else value
    if value not in allowed:
        raise ValueError('{} must be one of {}, got {!r}'.format(key, allowed, value))
    return value


def measure(polygons, service, split, workers, retries=1):
    """
    pypvroof characterization of polygons (GeoDataFrame, index = polygon_id),
    with the polygons that met a transient service error queried again up to
    `retries` times. Returns the pypvroof rows (parent_id = polygon_id).
    """
    if service is None or not len(polygons):     # no surface model (or nothing to measure): unmeasured
        return gpd.GeoDataFrame({'parent_id': polygons.index.values, 'part': 0, 'status': NO_SERVICE,
                                 'tilt': np.nan, 'azimuth': np.nan},
                                geometry=polygons.geometry.values, crs=polygons.crs)

    def run(sub):
        ts = characterize_roofs(sub[['geometry']], service, split=split, workers=workers)
        ts['geometry'] = [_polygonal(g) for g in ts.geometry]
        return ts[ts.geometry.notna()]

    ts = run(polygons)
    for attempt in range(retries):
        failed = ts.loc[ts['status'].isin(RETRY), 'parent_id'].unique()
        if not len(failed):
            break
        print('{}: {} polygons with a service error, querying again ({}/{})...'.format(
            service, len(failed), attempt + 1, retries))
        again = run(polygons.loc[failed])
        ts = pd.concat([ts[~ts['parent_id'].isin(failed)], again], ignore_index=True)
    return ts.reset_index(drop=True)


def combine(polygons, lidar, correl=None, max_tilt=None, date_col=DATE_COL):
    """
    Measured rows of the chain LiDAR -> Correl, one row per roof plane.

    polygons : GeoDataFrame of the input polygons (index = polygon_id,
               tile_name, geometry)
    lidar    : pypvroof rows of the LiDAR pass (parent_id, part, status,
               tilt, azimuth, meta_date_fin_acquisition...)
    correl   : pypvroof rows of the Correl pass on (a subset of) the polygons
               without a LiDAR estimate, or None
    max_tilt : Correl tilts above it are not kept (correl_status 'too_steep')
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


class Aggregation:
    """
    Steps:
      1. initialize     — load arrays GeoJSON
      2. characterize   — LiDAR -> Correl -> imputation; surface, kWp
      3. postprocess    — kWp window, solar farms, buildings / car parks
      4. export         — characteristics CSV + GeoJSON (same columns)
    """

    def __init__(self, configuration, dpt):
        self.temp_dir      = configuration.get('temp_dir')
        self.outputs_dir   = configuration.get('outputs_dir')
        self.dpt           = dpt
        self.output_tag    = configuration.get('output_tag') or dpt   # '{dpt}_{year}'

        # what is country-specific (CRS, surface models, reference layers)
        # comes from the region profile (regions/{name}.yml, default 'fr')
        self.region        = load_region(configuration)
        self.crs           = self.region.crs
        self.dsm_service   = self.region.dsm_primary              # None = no surface model
        self.correl_service = self.region.dsm_fallback or 'none'
        self.date_col      = self.region.dsm_date_column or DATE_COL
        self.default_tilt  = self.region.default_tilt
        self.dsm_workers   = int(configuration.get('dsm_workers', 8))
        self.dsm_retries   = int(configuration.get('dsm_retries', 1))
        self.enable_split  = bool(configuration.get('enable_split', True))
        self.fallback_min_area = float(configuration.get('fallback_min_area', 4.0))
        self.capacity_method = _choice(configuration, 'capacity_method', 'linear',
                                       ('linear', 'clustered'))
        self.kwp_per_m2    = float(configuration.get('kwp_per_m2', 0.1319))
        self.ic_clusters   = int(configuration.get('ic_clusters', 4))

        self.tilt_fallback    = _choice(configuration, 'tilt_fallback', 'dpt_size_median',
                                        ('none', 'dpt_size_median'))
        self.azimuth_fallback = _choice(configuration, 'azimuth_fallback', 'bbox', ('none', 'bbox'))
        self.fallback_min_group  = int(configuration.get('fallback_min_group', 30))
        self.bbox_min_elongation = float(configuration.get('bbox_min_elongation', 1.3))

        max_tilt = configuration.get('max_lidar_tilt', 60.0)
        self.max_lidar_tilt = None if max_tilt in (None, '', 'none') else float(max_tilt)
        self.lidar_outdated_check = bool(configuration.get('lidar_outdated_check', True))
        self.bulk_date_share = float(configuration.get('bulk_date_share', 0.005))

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

        self.split_rules      = bool(configuration.get('split_rules', True))
        self.split_params     = dict(
            max_planes=int(configuration.get('split_max_planes', 16)),
            opposite_deg=float(configuration.get('split_opposite_deg', 150.0)),
            same_deg=float(configuration.get('split_same_deg', 30.0)))
        self.max_split_mode   = _choice(configuration, 'max_split_filter', 'drop', ('drop', 'flag'))
        self.carport_merge    = bool(configuration.get('carport_merge', True))
        self._park_geoms      = []

    # ------------------------------------------------------------------

    def initialize(self):
        """arrays_{dpt}_{year}.geojson as a GeoDataFrame in the working CRS (index = polygon_id)."""
        print('Loading data for department {}...'.format(self.dpt))
        with open(os.path.join(self.outputs_dir, 'arrays_{}.geojson'.format(self.output_tag))) as f:
            arrays = geojson.load(f)
        geoms, tiles = [], []
        for feat in arrays['features']:
            ring = feat['geometry']['coordinates'][0]
            geoms.append(_polygonal(shape(feat['geometry'])) if len(ring) >= 3 else None)
            tiles.append(feat['properties'].get('tile', ''))
        gdf = gpd.GeoDataFrame({'tile_name': tiles}, geometry=geoms, crs=4326)
        gdf = gdf[gdf.geometry.notna()].to_crs(self.crs)
        # reprojection can (rarely) invalidate a ring again
        gdf['geometry'] = [_polygonal(g) for g in gdf.geometry]
        gdf = gdf[gdf.geometry.notna()].reset_index(drop=True)
        gdf.index.name = 'polygon_id'
        return gdf

    # ------------------------------------------------------------------

    def _measure_lod2(self, gdf):
        """Tilt and azimuth from the roof faces of LOD2 building models (lod2.py)."""
        import lod2
        spec = self.region.dsm_lod2 or {}
        if not spec.get('url'):
            raise ValueError("dsm.primary 'lod2' needs dsm.lod2.url in the region profile")
        path = lod2.local_path(spec['url'], self.region.downloads_dir)
        x0, y0, x1, y1 = gdf.total_bounds
        faces = lod2.load_faces(path, spec.get('layer'), (x0 - 50, y0 - 50, x1 + 50, y1 + 50), spec.get('date'))
        print('LOD2: {} roof faces.'.format(len(faces)), flush=True)
        return lod2.measure(gdf, faces, self.enable_split, self.date_col)

    def characterize(self, gdf):
        """
        One row per installation (roof plane), with tilt, azimuth, surface,
        kWp, lat, lon, the traceability columns and the geometry (Lambert 93).
        """
        if self.dsm_service == 'auto':
            c = gdf.geometry.union_all().centroid if len(gdf) else None
            ll = gpd.GeoSeries([c], crs=gdf.crs).to_crs(4326).iloc[0] if c is not None else None
            self.dsm_service = self.region.resolve_dsm('auto', (ll.x, ll.y) if ll is not None else None)
            print('Surface model (auto): {}.'.format(self.dsm_service or 'none covers the zone'))
        if self.correl_service == 'auto':
            self.correl_service = 'none'
        print('LiDAR characterization of {} polygons (service={}, split={}, {} threads)...'.format(
            len(gdf), self.dsm_service, self.enable_split, self.dsm_workers))
        with TIMINGS.stage('aggregation/lidar'):
            if self.dsm_service == 'lod2':
                lidar = self._measure_lod2(gdf)
            else:
                lidar = measure(gdf, self.dsm_service, self.enable_split, self.dsm_workers, self.dsm_retries)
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
                                     self.dsm_workers, self.dsm_retries)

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
        self._polygons = gdf
        lid = (tilt_method == fallback.LIDAR)
        self._tilt_ref = (area[lid], tilt[lid])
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
        return out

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

    def _kwp_kept(self, kwp):
        """True where kWp is in the window ]kwp_min, kwp_max[ or unknown."""
        kwp = pd.Series(kwp, dtype=float)
        ok = kwp > self.kwp_min
        if self.kwp_max is not None:
            ok &= kwp < self.kwp_max
        return (kwp.isna() | ok).values

    def _recharacterize_outdated(self, df, building_date, bulk):
        """
        Rows measured with a LiDAR older than their building (BD TOPO
        date_creation later than lidar_date, bulk days ignored): their whole
        polygon is characterized again with the Correl (no split), then
        imputed when the Correl gives nothing; one row per polygon,
        lidar_status 'updated'. The kWp window is applied again to these rows.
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

        polys = self._polygons.loc[pids]
        c = measure(polys, self.correl_service, False, self.dsm_workers, self.dsm_retries)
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
            ref_area, ref_tilt = self._tilt_ref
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
        kept = self._kwp_kept(new['kWp'])
        print('Characterized again: {} with the Correl, {} imputed; {} dropped by the kWp window.'.format(
            int(ok.sum()), int((~ok).sum()), int((~kept).sum())))
        out = pd.concat([df[~df['polygon_id'].isin(pids)], new[kept][df.columns]], ignore_index=True)
        return gpd.GeoDataFrame(out, geometry='geometry', crs=df.crs)

    def _by_tile(self, df):
        by_tile = {}
        for iid, tile, geom in zip(df['installation_id'], df['tile_name'], df.geometry):
            by_tile.setdefault(tile, []).append((iid, geom))
        return by_tile

    def postprocess(self, df):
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
        dated = (self.lidar_outdated_check and self.correl_service != 'none' and hasattr(self, '_tilt_ref')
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
                df = self._recharacterize_outdated(df, stats['building_date'], stats['bulk_days'])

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

    def _kwp(self, surface):
        """
        kWp from the surface (NaN where no surface): kwp_per_m2 x surface
        ('linear'), or pypvroof's clustered regression ('clustered').
        """
        surface = np.asarray(surface, dtype=float)
        if self.capacity_method == 'clustered':
            return installed_capacity(surface, 'clustered', clusters=self.ic_clusters).tolist()
        return (self.kwp_per_m2 * surface).tolist()

    def _layers(self, role):
        """Reference layer sources of a role, from the region profile."""
        return self.region.layers(role, zone=self.dpt, cache_dir=self.temp_dir)

    @staticmethod
    def _lonlat(df):
        c = df.geometry.centroid.to_crs(4326)              # centroid in the working CRS
        df['lon'], df['lat'] = c.x.values, c.y.values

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
            merged.loc[m, 'kWp'] = self._kwp(merged.loc[m, 'surface'])
            sub = merged[m].copy()
            self._lonlat(sub)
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

    # ------------------------------------------------------------------

    @staticmethod
    def _is_carport(df):
        """On a car park and not on a building (the carport merge rule); None when car parks are unknown."""
        cp = (df['on_parking'] == True) & (df['on_building'] != True)      # noqa: E712
        return cp.astype(object).where(df['on_parking'].notna(), None)

    def export(self, df):
        df = df.sort_values('installation_id').copy()
        df['is_carport'] = self._is_carport(df)
        pd.DataFrame(df[COLUMNS]).to_csv(
            os.path.join(self.outputs_dir, 'characteristics_{}.csv'.format(self.output_tag)), index=False)

        def val(v):
            if v is None or (not isinstance(v, str) and pd.isna(v)):
                return None
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            if isinstance(v, (int, np.integer)):
                return int(v)
            if isinstance(v, (float, np.floating)):
                return float(v)
            return str(v)

        features = []
        wgs = df.to_crs(4326).geometry.values
        for geom, row in zip(wgs, df[COLUMNS].itertuples(index=False)):
            features.append({
                'type'      : 'Feature',
                'geometry'  : mapping(geom),        # shapely rings are closed
                'properties': {c: val(v) for c, v in zip(COLUMNS, row)},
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
        df = self.postprocess(df)
        with TIMINGS.stage('aggregation/export'):
            self.export(df)
