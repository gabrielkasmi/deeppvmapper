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
        srs (request CRS, default the working CRS), polygons_only,
        output_format (default application/json; a GML one for services
        without GeoJSON, e.g. the German ALKIS WFS, read with GDAL)
  osm   tag filter on the region's OpenStreetMap extract: tags, not_tags
        (see osm.tag_matcher); all OSM layers come out of one pass
  arcgis  a layer of an ArcGIS REST MapServer / FeatureServer (query, GeoJSON,
        paged), for geoportals without a WFS (e.g. the Walloon PICC): url
        (.../MapServer/{layer}), id, date, where, page_size (the service's
        maxRecordCount, default 1000)
  download  same as wfs, on a national dataset a country only publishes as a
        file (e.g. swissTLM3D): url (file or .zip), member (file inside the
        zip, default the first .gpkg), layer, id, date, where. Downloaded
        once into downloads_dir, then read by bbox (spatial index)
  Every kind: fields, other attributes returned with id and date (e.g. the
  download link of a tile index, see sources/files.py)
  catastro-atom  Spanish Cadastre buildings, per municipality from its ATOM
        service (layers_catastro.py)
"""

import io
import json
import os
import random
import threading
import time

import numpy as np
import requests
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import shape

from net import USER_AGENT, circuit_check, circuit_result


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
        self.fields = list(spec.get('fields') or [])
        self.polygons_only = bool(spec.get('polygons_only', False))
        self.label = '{} ({})'.format(role, spec.get('typename') or spec.get('layer') or self.kind)
        # cache folder name of flag_overlap (one per source)
        self.cache_name = '{}_{}_{}'.format(role, index, self.kind)

    @property
    def has_date(self):
        return bool(self.date_field)

    def _attrs(self, props):
        return dict({f: props.get(f) for f in self.fields},
                    id=props.get(self.id_field) if self.id_field else None,
                    date=_date(props.get(self.date_field)) if self.date_field else None)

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


def _gml_page(content):
    """A GML GetFeature response as a GeoJSON-like page ({'features': [...]}), read with GDAL."""
    import pyogrio  # heavy: only needed for GML output_format
    if b'ExceptionReport' in content[:2000]:
        raise ValueError(content[:500].decode('utf-8', 'replace'))
    if b':member>' not in content and b'featureMember' not in content:
        return {'features': []}
    try:
        return json.loads(pyogrio.read_dataframe(io.BytesIO(content)).to_json(default=str))  # dates as text
    except Exception as e:
        raise ValueError('unreadable GML: {!r}'.format(e))


def _north_first(epsg):
    """True when the CRS lists northing (or latitude) first, as EPSG:3301 or EPSG:4326."""
    axes = CRS.from_epsg(int(epsg)).axis_info
    return bool(axes) and axes[0].direction.lower() in ('north', 'south')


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
        self.output_format = spec.get('output_format', 'application/json')
        self.timeout, self.retries, self.backoff = timeout, retries, backoff
        if self.srs != self.crs:
            self._to_srs = Transformer.from_crs(self.crs, self.srs, always_xy=True)
            self._from_srs = Transformer.from_crs(self.srs, self.crs, always_xy=True)
        props = [self.geometry_field] + [f for f in (self.id_field, self.date_field) if f] + list(self.where) \
            + self.fields
        self.properties = ','.join(dict.fromkeys(props))

    def _get_json(self, session, params):
        """GET with retries on network errors, HTTP 429 and 5xx, behind the per-host
        circuit breaker of net.py: a down host fails fast instead of retrying on
        every tile (LayerServiceError keeps the caller's degradation path).
        Circuit semantics: ANY HTTP answer means the host is alive (a 500 can be
        a normal business answer); only network errors count towards the circuit."""
        for attempt in range(self.retries + 1):
            try:
                circuit_check(self.url)
            except RuntimeError as e:
                raise LayerServiceError(str(e)) from e
            try:
                r = session.get(self.url, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                circuit_result(self.url, False)
                retryable, err = True, repr(e)
            else:
                circuit_result(self.url, True)   # any HTTP answer: the host is alive
                if r.status_code == 200:
                    try:
                        return r.json() if 'json' in self.output_format else _gml_page(r.content)
                    except ValueError as e:
                        retryable, err = True, repr(e)   # bad payload: retry, host stays alive
                else:
                    retryable = r.status_code == 429 or r.status_code >= 500
                    err = 'HTTP {}'.format(r.status_code)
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
        # Local copy of the page size: a server cap detected below applies to
        # this fetch only — the layer instance is shared between the threads
        # of buildings.flag_overlap, mutating self.page_size would leak the
        # cap into the other tiles' fetches.
        page_size = self.page_size
        params = {
            'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature',
            'TYPENAMES': self.typename, 'SRSNAME': 'EPSG:{}'.format(self.srs),
            'OUTPUTFORMAT': self.output_format, 'PROPERTYNAME': self.properties,
            'COUNT': page_size,
        }
        if self.sort_by:   # a stable order is required for consistent paging
            params['SORTBY'] = self.sort_by
        if self.cql:       # GeoServer does not combine BBOX and CQL_FILTER: bbox inside the CQL
            params['CQL_FILTER'] = "({}) AND BBOX({},{},{},{},{},'EPSG:{}')".format(
                self.cql, self.geometry_field, *bbox, self.srs)
        else:   # the URN form follows the CRS axis order (north first in e.g. EPSG:3301)
            b = (bbox[1], bbox[0], bbox[3], bbox[2]) if _north_first(self.srs) else tuple(bbox)
            params['BBOX'] = '{},{},{},{},urn:ogc:def:crs:EPSG::{}'.format(*b, self.srs)
        feats, start, page = [], 0, None
        while True:
            if page is None:
                page = self._get_json(session, dict(params, STARTINDEX=start))
            got, page = page.get('features', []), None
            for f in got:
                if f.get('geometry'):
                    g = shapely.force_2d(shape(f['geometry']))
                    if self.srs != self.crs:
                        g = shapely.transform(g, lambda xy: np.column_stack(
                            self._from_srs.transform(xy[:, 0], xy[:, 1])))
                    feats.append((g, f.get('properties') or {}))
            if len(got) < page_size:
                # A short page is the last one, unless the server caps the page
                # size below COUNT (PDOK: 1000): a round count is checked once
                # against the next page, and the cap adopted if it has features.
                if not got or len(got) % 100:
                    return self._post(feats)
                page = self._get_json(session, dict(params, STARTINDEX=start + len(got)))
                if not page.get('features'):
                    return self._post(feats)
                print('[{}] server caps pages at {} features (asked {}).'.format(
                    self.label, len(got), page_size), flush=True)
                page_size = len(got)
            start += page_size


class ArcGISLayer(WFSLayer):
    kind = 'arcgis'

    def __init__(self, spec, crs, role='layer', index=0, **kw):
        spec = dict(spec, typename=spec.get('typename') or spec['url'].rstrip('/').split('/services/')[-1])
        super().__init__(dict(spec, page_size=spec.get('page_size', 1000)), crs, role, index, **kw)
        self.url = spec['url'].rstrip('/') + '/query'
        self.out_fields = ','.join(dict.fromkeys(
            f for f in [self.id_field, self.date_field] + list(self.where) + self.fields if f))

    def fetch(self, bbox, session=None):
        session = session or requests.Session()
        session.headers.setdefault('User-Agent', USER_AGENT)
        params = {'f': 'geojson', 'where': '1=1', 'outFields': self.out_fields or 'OBJECTID',
                  'geometry': '{},{},{},{}'.format(*bbox), 'geometryType': 'esriGeometryEnvelope',
                  'inSR': self.crs, 'outSR': self.crs, 'spatialRel': 'esriSpatialRelIntersects',
                  'orderByFields': 'OBJECTID', 'resultRecordCount': self.page_size}
        feats, start = [], 0
        while True:
            page = self._get_json(session, dict(params, resultOffset=start))
            if 'error' in page:
                raise LayerServiceError(str(page['error']))
            got = page.get('features') or []
            for f in got:
                if f.get('geometry'):
                    feats.append((shapely.force_2d(shape(f['geometry'])), f.get('properties') or {}))
            more = page.get('exceededTransferLimit') or (page.get('properties') or {}).get('exceededTransferLimit')
            if not got or not more:
                return self._post(feats)
            start += len(got)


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
                 cache_dir=None, filters=None, downloads_dir=None):
        super().__init__(spec, crs, role, index)
        import osm  # local: circular import (osm.py -> region.py -> layers.py)
        self.extract, self.zone, self.cache_dir, self.downloads_dir = extract, zone, cache_dir, downloads_dir
        self.key = osm.filter_key(spec)
        self.filters = dict(filters or {}, **{self.key: spec})
        self.label = '{} (OSM {})'.format(role, spec.get('tags'))

    def _load(self):
        import osm  # local: circular import
        if not self.cache_dir:
            raise LayerServiceError('no cache folder for the OSM extract')
        geoms = osm.layer_geometries(self.extract, self.zone, self.cache_dir, self.filters,
                                     self.key, self.crs, self.downloads_dir)
        return [(g, {}) for g in geoms]


class DownloadLayer(VectorLayer):
    """A national dataset downloaded once (file or zip), queried by bbox like a WFS."""
    kind = 'download'
    def __init__(self, spec, crs, role='layer', index=0, downloads_dir=None):
        super().__init__(spec, crs, role, index)
        self.url = spec['url']
        self.layer = spec.get('layer')
        self.member = spec.get('member')
        self.downloads_dir = downloads_dir
        self.columns = list(dict.fromkeys(
            f for f in [self.id_field, self.date_field] + list(self.where) + self.fields if f))
        self._path = None
        self._to_file = None
        self._rename = None     # file column -> spec name (case-insensitive match)

    def _local_path(self):
        """Path of the dataset on disk: the file, or its member in the zip (default: a .gpkg, else a .shp)."""
        import net  # local: avoid circular import at module load
        if self._path:
            return self._path
        try:
            folder = net.cached(self.url, self.downloads_dir, folder=True)
        except Exception as e:
            raise LayerServiceError(repr(e))
        files = sorted(os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs if f != '.done')
        hits = ([f for f in files if f.endswith(self.member)] if self.member else
                [f for f in files if f.lower().endswith('.gpkg')] or [f for f in files if f.lower().endswith('.shp')]
                or files)
        if not hits:
            raise LayerServiceError('{} not found in {}'.format(self.member or 'a .gpkg', folder))
        self._path = hits[0]
        return self._path

    def fetch(self, bbox, session=None):
        import pyogrio  # heavy: only needed for 'download' layer kind
        try:
            path = self._local_path()
            if self._rename is None:
                info = pyogrio.read_info(path, layer=self.layer)
                fcrs = CRS.from_user_input(info['crs'])
                self._to_file = (None if fcrs.to_epsg() == self.crs else
                                 Transformer.from_crs(self.crs, fcrs, always_xy=True))
                lut = {f.lower(): f for f in info['fields']}
                missing = [c for c in self.columns if c.lower() not in lut]
                if missing:
                    raise LayerServiceError('{}: no column {} (columns: {})'.format(
                        self.layer, missing, ', '.join(info['fields'])))
                self._rename = {lut[c.lower()]: c for c in self.columns}
            qbox = bbox
            if self._to_file is not None:
                qbox = shapely.bounds(shapely.transform(
                    shapely.box(*bbox).segmentize(10.0),
                    lambda xy: np.column_stack(self._to_file.transform(xy[:, 0], xy[:, 1]))))
            gdf = pyogrio.read_dataframe(path, layer=self.layer, bbox=tuple(qbox),
                                         columns=list(self._rename)).rename(columns=self._rename)
        except LayerServiceError:
            raise
        except Exception as e:
            raise LayerServiceError(repr(e))
        if gdf.empty:
            return []
        if self._to_file is not None:
            gdf = gdf.to_crs(self.crs)
        geoms = shapely.force_2d(gdf.geometry.values)
        props = gdf.drop(columns=gdf.geometry.name).to_dict('records')
        return self._post(list(zip(geoms, props)))


def build(spec, crs, osm_extract=None, zone=None, cache_dir=None, role='layer', index=0,
          osm_filters=None, downloads_dir=None):
    kind = spec.get('kind')
    if kind == 'wfs':
        return WFSLayer(spec, crs, role, index)
    if kind == 'arcgis':
        return ArcGISLayer(spec, crs, role, index)
    if kind == 'osm':
        return OSMLayer(spec, crs, role, index, extract=osm_extract, zone=zone,
                        cache_dir=os.path.join(cache_dir, 'osm') if cache_dir else None,
                        filters=osm_filters, downloads_dir=downloads_dir)
    if kind == 'download':
        return DownloadLayer(spec, crs, role, index, downloads_dir=downloads_dir)
    if kind == 'catastro-atom':
        from layers_catastro import CatastroLayer  # local: optional (Spain only)
        return CatastroLayer(spec, crs, role, index, downloads_dir=downloads_dir)
    raise ValueError('unknown layer kind {!r} (wfs, arcgis, osm, download, catastro-atom)'.format(kind))
