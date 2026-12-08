# -*- coding: utf-8 -*-

"""
Reference vector layers (buildings, car parks, PV plants), whatever the source.

Every source answers the same contract, used by buildings.flag_overlap:

    layer.fetch(bbox, session=None) -> [(geometry, {'id': ..., 'date': 'YYYY-MM-DD' | None}), ...]

bbox and geometries in the WORKING CRS of the region (projected, metres).
`date` is filled only when the profile names a date attribute (used for the
"surface model older than the building" check).

Kinds (one entry of a role in the region profile):

  wfs   any OGC WFS 2.0 serving GeoJSON (IGN Geoplateforme, PDOK, most
        national geoportals): url, typename, geometry (attribute name of the
        geometry, for the CQL bbox), id, date, cql (server-side attribute
        filter, CQL / GeoServer flavour), where ({attribute: [values]},
        client-side), sort_by (paging order, default id), page_size,
        srs (request CRS, default the working CRS), polygons_only
  osm   tag filter on the region's OpenStreetMap extract: tags, not_tags
        (see osm.tag_matcher); all OSM layers come out of one pass
  file  any OGR-readable file or URL (GeoPackage, FlatGeobuf, GeoParquet,
        Shapefile, /vsicurl/...): path, layer, id, date, where; e.g. a
        national building database downloaded once, Overture / Microsoft /
        Google building footprints exported for the zone
"""

import random
import threading
import time

import numpy as np
import requests
import shapely
from shapely.geometry import shape

USER_AGENT = 'deeppvmapper'


class LayerServiceError(RuntimeError):
    """A source that did not answer (the polygons of the tile are left unknown)."""


def _date(v):
    """'YYYY-MM-DD' from a date / datetime string or a year (int), None otherwise."""
    if v is None or v == '':
        return None
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and np.isfinite(v)):
        y = int(v)
        return '{:04d}-01-01'.format(y) if 1000 <= y <= 3000 else None
    s = str(v)[:10]
    if len(s) == 4 and s.isdigit():
        return s + '-01-01'
    return s or None


def _keep(props, where):
    return all(props.get(k) in set(v if isinstance(v, (list, tuple)) else [v]) for k, v in where.items())


class VectorLayer:
    kind = None

    def __init__(self, spec, crs, role='layer', index=0):
        self.spec = spec
        self.crs = int(crs)
        self.role = role
        self.id_field = spec.get('id')
        self.date_field = spec.get('date')
        self.where = spec.get('where') or {}
        self.polygons_only = bool(spec.get('polygons_only', False))
        self.label = '{} ({})'.format(role, spec.get('typename') or spec.get('path') or self.kind)
        # cache folder name of flag_overlap (one per source)
        self.cache_name = '{}_{}_{}'.format(role, index, self.kind)

    @property
    def has_date(self):
        return bool(self.date_field)

    def _attrs(self, props):
        return {'id': props.get(self.id_field) if self.id_field else None,
                'date': _date(props.get(self.date_field)) if self.date_field else None}

    def _post(self, feats):
        """[(geometry, raw properties)] -> filtered [(geometry, attrs)]."""
        out = []
        for g, p in feats:
            if g is None or g.is_empty:
                continue
            if self.where and not _keep(p, self.where):
                continue
            if self.polygons_only and g.geom_type not in ('Polygon', 'MultiPolygon'):
                continue
            out.append((g, self._attrs(p)))
        return out

    def fetch(self, bbox, session=None):
        raise NotImplementedError


class WFSLayer(VectorLayer):
    kind = 'wfs'

    def __init__(self, spec, crs, role='layer', index=0, timeout=60, retries=4, backoff=2.0):
        super().__init__(spec, crs, role, index)
        self.url = spec['url']
        self.typename = spec['typename']
        self.geometry_field = spec.get('geometry', 'geometry')
        self.cql = spec.get('cql')
        self.sort_by = spec.get('sort_by') or self.id_field
        self.page_size = int(spec.get('page_size', 5000))
        self.srs = int(spec.get('srs') or crs)
        self.timeout, self.retries, self.backoff = timeout, retries, backoff
        if self.srs != self.crs:
            from pyproj import Transformer
            self._to_srs = Transformer.from_crs(self.crs, self.srs, always_xy=True)
            self._from_srs = Transformer.from_crs(self.srs, self.crs, always_xy=True)
        props = [self.geometry_field] + [f for f in (self.id_field, self.date_field) if f] + list(self.where)
        self.properties = ','.join(dict.fromkeys(props))

    def _get_json(self, session, params):
        """GET with retries on network errors, HTTP 429 and 5xx."""
        for attempt in range(self.retries + 1):
            try:
                r = session.get(self.url, params=params, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                retryable = r.status_code == 429 or r.status_code >= 500
                err = 'HTTP {}'.format(r.status_code)
            except (requests.RequestException, ValueError) as e:
                retryable, err = True, repr(e)
            if not retryable or attempt == self.retries:
                raise LayerServiceError(err)
            time.sleep(self.backoff * 2 ** attempt * (1 + random.random()))

    def fetch(self, bbox, session=None):
        session = session or requests.Session()
        session.headers.setdefault('User-Agent', USER_AGENT)
        if self.srs != self.crs:
            bbox = shapely.bounds(shapely.transform(
                shapely.box(*bbox).segmentize(10.0),
                lambda xy: np.column_stack(self._to_srs.transform(xy[:, 0], xy[:, 1]))))
        params = {
            'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature',
            'TYPENAMES': self.typename, 'SRSNAME': 'EPSG:{}'.format(self.srs),
            'OUTPUTFORMAT': 'application/json', 'PROPERTYNAME': self.properties,
            'COUNT': self.page_size,
        }
        if self.sort_by:   # a stable order is required for consistent paging
            params['SORTBY'] = self.sort_by
        if self.cql:       # GeoServer does not combine BBOX and CQL_FILTER: bbox inside the CQL
            params['CQL_FILTER'] = "({}) AND BBOX({},{},{},{},{},'EPSG:{}')".format(
                self.cql, self.geometry_field, *bbox, self.srs)
        else:
            params['BBOX'] = '{},{},{},{},urn:ogc:def:crs:EPSG::{}'.format(*bbox, self.srs)
        feats, start = [], 0
        while True:
            page = self._get_json(session, dict(params, STARTINDEX=start))
            got = page.get('features', [])
            for f in got:
                if f.get('geometry'):
                    g = shapely.force_2d(shape(f['geometry']))
                    if self.srs != self.crs:
                        g = shapely.transform(g, lambda xy: np.column_stack(
                            self._from_srs.transform(xy[:, 0], xy[:, 1])))
                    feats.append((g, f.get('properties') or {}))
            if len(got) < self.page_size:
                return self._post(feats)
            start += self.page_size


class _IndexedLayer(VectorLayer):
    """Sources loaded once (whole zone) then queried by bbox in memory."""

    def __init__(self, spec, crs, role='layer', index=0):
        super().__init__(spec, crs, role, index)
        self._lock = threading.Lock()
        self._geoms = None

    def _load(self):
        raise NotImplementedError

    def fetch(self, bbox, session=None):
        with self._lock:
            if self._geoms is None:
                try:
                    feats = self._post(self._load())
                except LayerServiceError:
                    raise
                except Exception as e:
                    raise LayerServiceError(repr(e))
                self._geoms = np.asarray([g for g, _ in feats], dtype=object)
                self._attrs_list = [a for _, a in feats]
                self._tree = shapely.STRtree(self._geoms) if len(self._geoms) else None
        if self._tree is None:
            return []
        idx = self._tree.query(shapely.box(*bbox), predicate='intersects')
        return [(self._geoms[i], self._attrs_list[i]) for i in sorted(idx)]


class OSMLayer(_IndexedLayer):
    kind = 'osm'

    def __init__(self, spec, crs, role='layer', index=0, extract=None, zone=None,
                 cache_dir=None, filters=None):
        super().__init__(spec, crs, role, index)
        import osm
        self.extract, self.zone, self.cache_dir = extract, zone, cache_dir
        self.key = osm.filter_key(spec)
        self.filters = dict(filters or {}, **{self.key: spec})
        self.label = '{} (OSM {})'.format(role, spec.get('tags'))

    def _load(self):
        import osm
        if not self.cache_dir:
            raise LayerServiceError('no cache folder for the OSM extract')
        geoms = osm.layer_geometries(self.extract, self.zone, self.cache_dir, self.filters,
                                     self.key, self.crs)
        return [(g, {}) for g in geoms]


class FileLayer(_IndexedLayer):
    kind = 'file'

    def _load(self):
        import geopandas as gpd
        kw = {'layer': self.spec['layer']} if self.spec.get('layer') else {}
        gdf = gpd.read_file(self.spec['path'], **kw)
        if gdf.crs is None:
            raise LayerServiceError('{}: no CRS'.format(self.spec['path']))
        gdf = gdf.to_crs(self.crs)
        gdf['geometry'] = shapely.force_2d(gdf.geometry.values)
        props = gdf.drop(columns='geometry').to_dict('records')
        return list(zip(gdf.geometry.values, props))


def build(spec, crs, osm_extract=None, zone=None, cache_dir=None, role='layer', index=0,
          osm_filters=None):
    kind = spec.get('kind')
    if kind == 'wfs':
        return WFSLayer(spec, crs, role, index)
    if kind == 'osm':
        import os
        return OSMLayer(spec, crs, role, index, extract=osm_extract, zone=zone,
                        cache_dir=os.path.join(cache_dir, 'osm') if cache_dir else None,
                        filters=osm_filters)
    if kind == 'file':
        return FileLayer(spec, crs, role, index)
    raise ValueError('unknown layer kind {!r} (wfs, osm, file)'.format(kind))
