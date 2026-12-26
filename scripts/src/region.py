# -*- coding: utf-8 -*-

"""
Region profile: where each input of the pipeline comes from.

The pipeline itself is country-agnostic; what is specific to a country (CRS,
imagery layout and download, surface models, reference vector layers, OSM
extract, zone codes) lives in a profile, regions/{name}.yml, selected by
`region:` in config.yml (default 'fr', the historical IGN behaviour).

    region = load_region(configuration)
    region.crs                    # working CRS (EPSG code, metres)
    region.layers('buildings')    # [VectorLayer, ...] (layers.py)
    region.dsm_primary            # pypvroof service name, 'auto' or None

See docs/country-agnostic.md for the contract of each section.
"""

import hashlib
import os
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGIONS_DIR = os.path.join(ROOT, 'regions')
ROLES = ('buildings', 'parkings', 'solar_farms', 'rooftop_plants')
# Eurostat GISCO NUTS 2021, level 3, 1:1M, lon/lat: departements in France,
# cantons in Switzerland, provinces / arrondissements / COROP elsewhere.
NUTS3_URL = ('https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/'
             'NUTS_RG_01M_2021_4326_LEVL_3.geojson')


def _none(v):
    return None if v in (None, '', 'none', 'None', False) else v


def profile_path(name):
    """regions/{name}.yml, or name itself when it is a path to a .yml."""
    if name.endswith(('.yml', '.yaml')) or os.sep in name:
        return name if os.path.isabs(name) or os.path.isfile(name) else os.path.join(ROOT, name)
    return os.path.join(REGIONS_DIR, '{}.yml'.format(name))


class Region:

    def __init__(self, profile, configuration=None):
        configuration = configuration or {}
        self.profile = profile
        self.name = profile.get('name', '?')
        crs = configuration.get('crs') or profile.get('crs')
        if not crs:
            raise ValueError("region '{}': no working CRS (set crs in the profile or config.yml: "
                             "a projected CRS in metres, the one of the imagery)".format(self.name))
        self.crs = int(crs)

        zone = profile.get('zone') or {}
        self.zone_label = zone.get('label', 'zone')
        self._zone_normalize = zone.get('normalize', 'none')
        self.zones = zone.get('polygons') or {}

        im = profile.get('imagery') or {}
        # native GSD of the imagery (m), declared only: the tiles are read as
        # they are, the models run whatever the GSD they were trained at
        self.gsd = float(im['gsd']) if im.get('gsd') else None
        self.tile_index = configuration.get('tile_index') or im.get('tile_index', 'raster-folder')
        self.bands = list(im.get('bands') or [1, 2, 3])
        self.download = im.get('download') or {'kind': 'none'}

        dsm = profile.get('dsm') or {}
        # config.yml keys win over the profile (an explicit 'none' too)
        prim = configuration.get('dsm_service')
        fall = configuration.get('dsm_fallback_service')
        self.dsm_primary = _none(prim if prim is not None else dsm.get('primary'))
        self.dsm_fallback = _none(fall if fall is not None else dsm.get('fallback'))
        self.dsm_date_column = _none(dsm.get('date_column'))
        # config.yml 'dsm_workers' wins over the profile's dsm.workers when set
        # (empty / absent = the profile's value)
        dw = configuration.get('dsm_workers') or dsm.get('workers')
        self.dsm_workers = int(dw) if dw is not None else None
        # Hard budget (seconds) of a surface-model stage: a degraded service can
        # trickle data and defeat the per-request timeout. config.yml
        # 'dsm_max_stage_s' wins over the profile's dsm.max_stage_s; absent =
        # the code default in characterization.Characterizer.
        ms = configuration.get('dsm_max_stage_s') or dsm.get('max_stage_s')
        self.dsm_max_stage_s = float(ms) if ms is not None else None
        dt = configuration.get('default_tilt', dsm.get('default_tilt'))
        self.default_tilt = None if _none(dt) is None else float(dt)

        self.osm_extract = _none((profile.get('osm') or {}).get('extract'))
        self._layer_specs = profile.get('layers') or {}
        unknown = set(self._layer_specs) - set(ROLES)
        if unknown:
            raise ValueError("region '{}': unknown layer roles {} (known: {})".format(
                self.name, sorted(unknown), ROLES))
        self._layers = {}
        # national datasets of the 'download' layers: kept across zones and runs
        self.downloads_dir = configuration.get('downloads_dir') or os.path.join(ROOT, 'downloads')

    # ------------------------------------------------------------------

    def normalize_zone(self, raw):
        """Zone code as used in file names ('013' -> '13' for the French departments)."""
        z = str(raw).strip()
        if self._zone_normalize == 'strip_zeros':
            z = z.upper()
            return z.lstrip('0') or '0'
        if self._zone_normalize == 'upper':
            return z.upper()
        return z

    def zone_geometry(self, zone, buffer_m=0, cache_dir=None):
        """
        Polygon (lon/lat) of a zone, from the zone polygons of the profile
        (zone.polygons: {source: nuts3} or {url, id}), buffered by buffer_m
        metres. The polygon file is downloaded once into cache_dir.
        """
        import geopandas as gpd
        if not self.zones:
            raise ValueError("region '{}' has no zone polygons (zone.polygons): give the bbox "
                             "(--bbox lon_min,lat_min,lon_max,lat_max)".format(self.name))
        if self.zones.get('source') == 'nuts3':
            url, field = NUTS3_URL, 'NUTS_ID'
        else:
            url, field = self.zones['url'], self.zones['id']
        cache_dir = os.path.join(cache_dir or os.path.join(ROOT, 'temp'), 'zones')
        ext = '.zip' if url.split('?')[0].lower().endswith('.zip') else '.geojson'   # zip: zipped shapefile
        path = os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest()[:12] + ext)
        if not os.path.isfile(path):
            import net
            net.save(url, path, timeout=600)
        gdf = gpd.read_file(('zip://' + path) if ext == '.zip' else path).to_crs(4326)
        ids = gdf[field].astype(str).str.upper()
        sel = gdf[ids == self.normalize_zone(zone).upper()]
        if sel.empty:
            prefix = str(self.zones.get('prefix', ''))
            known = sorted(i for i in ids if i.startswith(prefix))
            raise ValueError("zone {!r} not in the zone polygons of region '{}' ({}{})".format(
                zone, self.name, ', '.join(known[:40]), ', ...' if len(known) > 40 else ''))
        geom = sel.geometry.union_all()
        if buffer_m:
            geom = (gpd.GeoSeries([geom], crs=4326).to_crs(self.crs).buffer(buffer_m)
                    .to_crs(4326).iloc[0])
        return geom

    def layers(self, role, zone=None, cache_dir=None):
        """VectorLayer sources of a role ([] when the region has none)."""
        import layers as _layers
        if role not in ROLES:
            raise ValueError('unknown layer role {!r}'.format(role))
        key = (role, zone, cache_dir)
        if key not in self._layers:
            self._layers[key] = [
                _layers.build(spec, crs=self.crs, osm_extract=self.osm_extract, zone=zone,
                              cache_dir=cache_dir, role=role, index=i,
                              osm_filters=self.osm_filters(), downloads_dir=self.downloads_dir)
                for i, spec in enumerate(self._layer_specs.get(role) or [])]
        return self._layers[key]

    def osm_filters(self):
        """{filter key: spec} of every OSM layer of the profile (extracted in one pass)."""
        import osm
        return {osm.filter_key(s): s for r in ROLES for s in (self._layer_specs.get(r) or [])
                if s.get('kind') == 'osm'}

    def has_layers(self, role):
        return bool(self._layer_specs.get(role))

    def layer_has_date(self, role):
        return any(s.get('date') for s in (self._layer_specs.get(role) or []))

    def resolve_dsm(self, name, lonlat=None):
        """
        pypvroof service name for a profile value: 'auto' -> the most specific
        catalogue service covering lonlat (None when none covers it).
        """
        if name != 'auto':
            return name
        if lonlat is None:
            return None
        from pypvroof.catalog import services_at
        hits = services_at(*lonlat)
        return hits[0] if hits else None

    def describe(self):
        return {'region': self.name, 'crs': self.crs, 'gsd': self.gsd, 'tile_index': self.tile_index,
                'dsm_primary': self.dsm_primary, 'dsm_fallback': self.dsm_fallback,
                'layers': {r: [s.get('kind') for s in (self._layer_specs.get(r) or [])] for r in ROLES}}


def output_tag(zone, year, source_images_dir, region_name):
    """Suffix of the output files: '{region}_{zone}_{year}' (e.g.
    'characteristics_fr_13_2026.csv'), so that two vintages of a zone do not
    overwrite each other and outputs of different countries never collide.

    Single definition, shared by main.py (which writes the files) and run.py
    (whose STEPS=3 skip checks must match them). The zone is already
    normalized (Region.normalize_zone); the year comes from the argument,
    else from the image folder name (D013_2026); without either,
    '{region}_{zone}' alone.
    """
    if not year and source_images_dir:
        m = re.search(r'_(\d{4})$', os.path.basename(os.path.normpath(str(source_images_dir))))
        year = m.group(1) if m else None
    tag = '{}_{}'.format(zone, year) if year else str(zone)
    return '{}_{}'.format(region_name, tag)


def load_region(configuration):
    """Region of a run: configuration['region'] (name or path), default 'fr'."""
    # Make REGIONS_DIR available to sources/ for loading custom modules
    import sources
    sources.REGIONS_DIR = REGIONS_DIR

    name = configuration.get('region') or 'fr'
    path = profile_path(str(name))
    if not os.path.isfile(path):
        raise ValueError('region profile not found: {} (available: {})'.format(
            path, sorted(f[:-4] for f in os.listdir(REGIONS_DIR) if f.endswith('.yml'))))
    with open(path, encoding='utf-8') as f:
        profile = yaml.safe_load(f) or {}
    return Region(profile, configuration)
