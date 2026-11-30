# -*- coding: utf-8 -*-

"""
Checks of the detections against BD TOPO, queried on the fly from the IGN
Geoplateforme WFS -- no BD TOPO download:

  - buildings   (BDTOPO_V3:batiment)                          -> on_building
  - solar farms (BDTOPO_V3:zone_d_activite_ou_d_interet, nature
                 'Centrale electrique', ground-mounted / agrivoltaic and
                 floating PV plants; rooftop plants are not included)  -> in_solar_farm

One query per IGN tile that holds detections, on the bounding box of its
detections (plus a margin), paged by 5,000 features. A polygon is "on" a
layer when at least `min_overlap` of its area lies on its features grown by
`buffer_m` (absorbs the ~1 m misregistration between the orthophoto and
BD TOPO, and L-shaped roofs that a centroid test would miss).

Fail-soft: a tile whose query still fails after the retries gets None
(unknown) for its polygons instead of stopping the run. Responses are cached
in temp_dir so a resumed run does not query again.

Note: the WFS serves the CURRENT BD TOPO edition, not the one matching the
orthophoto year. Acceptable for a noise filter.
"""

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import shapely
from shapely.geometry import shape

WFS_URL    = 'https://data.geopf.fr/wfs/ows'
LAYER      = 'BDTOPO_V3:batiment'
ZONES      = 'BDTOPO_V3:zone_d_activite_ou_d_interet'
# BD TOPO nature_detaillee of the PV plants that are NOT on buildings
SOLAR_FARMS = ('Centrale photovolta\u00efque sol ou agrivolta\u00efque',
               'Centrale photovolta\u00efque flottante')
TRANSPORT  = 'BDTOPO_V3:equipement_de_transport'   # car parks: nature 'Parking'
ROOFTOP_PLANTS = ('Centrale photovolta\u00efque sur b\u00e2ti',)
PAGE_SIZE  = 5000          # server-side cap of the Geoplateforme WFS
USER_AGENT = 'deeppvmapper'


class BuildingServiceError(RuntimeError):
    pass


def _get_json(session, params, timeout, retries, backoff):
    """GET with retries on network errors, HTTP 429 and 5xx."""
    for attempt in range(retries + 1):
        try:
            r = session.get(WFS_URL, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            retryable = r.status_code == 429 or r.status_code >= 500
            err = 'HTTP {}'.format(r.status_code)
        except (requests.RequestException, ValueError) as e:
            retryable, err = True, repr(e)
        if not retryable or attempt == retries:
            raise BuildingServiceError(err)
        time.sleep(backoff * 2 ** attempt * (1 + random.random()))


def fetch_features(bbox, layer, session=None, cql=None, properties='geometrie,cleabs',
                   timeout=60, retries=4, backoff=2.0):
    """
    Features of a WFS layer intersecting bbox = (minx, miny, maxx, maxy) in
    EPSG:2154, optionally restricted by a CQL filter on the attributes.
    Returns a list of (2D shapely geometry in EPSG:2154, properties dict).
    """
    session = session or requests.Session()
    session.headers.setdefault('User-Agent', USER_AGENT)
    params = {
        'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature',
        'TYPENAMES': layer, 'SRSNAME': 'EPSG:2154',
        'OUTPUTFORMAT': 'application/json', 'PROPERTYNAME': properties,
        # a stable order is required for consistent paging
        'SORTBY': 'cleabs', 'COUNT': PAGE_SIZE,
    }
    if cql:   # the WFS does not combine BBOX and CQL_FILTER: bbox inside the CQL
        params['CQL_FILTER'] = "({}) AND BBOX(geometrie,{},{},{},{},'EPSG:2154')".format(cql, *bbox)
    else:
        params['BBOX'] = '{},{},{},{},urn:ogc:def:crs:EPSG::2154'.format(*bbox)
    out, start = [], 0
    while True:
        page = _get_json(session, dict(params, STARTINDEX=start), timeout, retries, backoff)
        feats = page.get('features', [])
        for f in feats:
            if f.get('geometry'):
                out.append((shapely.force_2d(shape(f['geometry'])), f.get('properties') or {}))
        if len(feats) < PAGE_SIZE:
            return out
        start += PAGE_SIZE


def fetch_buildings(bbox, session=None, **kw):
    """BD TOPO building footprints intersecting bbox (EPSG:2154 geometries)."""
    return [g for g, _ in fetch_features(bbox, LAYER, session=session, **kw)]


def fetch_pv_plants(bbox, natures, session=None, **kw):
    """BD TOPO power plants intersecting bbox whose nature_detaillee is in natures."""
    feats = fetch_features(bbox, ZONES, session=session, cql="nature='Centrale \u00e9lectrique'",
                           properties='geometrie,cleabs,nature_detaillee', **kw)
    return [g for g, p in feats if p.get('nature_detaillee') in natures]


def fetch_solar_farms(bbox, session=None, **kw):
    """BD TOPO ground-mounted / agrivoltaic and floating PV plants intersecting bbox."""
    return fetch_pv_plants(bbox, SOLAR_FARMS, session=session, **kw)


def fetch_parkings(bbox, session=None, **kw):
    """BD TOPO car parks (polygons) intersecting bbox; checked together with the OSM ones."""
    feats = fetch_features(bbox, TRANSPORT, session=session, cql="nature='Parking'", **kw)
    return [g for g, _ in feats if g.geom_type in ('Polygon', 'MultiPolygon')]


def fetch_rooftop_plants(bbox, session=None, **kw):
    """BD TOPO rooftop PV plants (centrale sur bati) intersecting bbox."""
    return fetch_pv_plants(bbox, ROOFTOP_PLANTS, session=session, **kw)


def overlap_share(polygons, buildings, buffer_m):
    """Share of each polygon's area lying on the (buffered) buildings."""
    shares = np.zeros(len(polygons))
    if not buildings:
        return shares
    grown = shapely.buffer(np.asarray(buildings, dtype=object), buffer_m)
    tree  = shapely.STRtree(grown)
    for i, poly in enumerate(polygons):
        if poly is None or poly.is_empty or poly.area == 0:
            continue
        idx = tree.query(poly, predicate='intersects')
        if len(idx):
            try:
                covered = shapely.union_all(grown[idx]).intersection(poly).area
            except shapely.errors.GEOSException:      # invalid input: repair and retry
                covered = shapely.make_valid(shapely.union_all(shapely.make_valid(grown[idx]))) \
                    .intersection(shapely.make_valid(poly)).area
            shares[i] = covered / poly.area
    return shares


def flag_overlap(polygons_by_tile, fetch, cache_dir, buffer_m=1.0, min_overlap=0.5,
                 margin_m=50.0, workers=4, label='buildings'):
    """
    polygons_by_tile : {tile: [(key, shapely polygon in EPSG:2154), ...]}
    fetch            : bbox -> list of geometries (EPSG:2154), e.g. fetch_buildings
    Returns ({key: True | False | None}, stats). None = service unavailable
    for that tile (kept, flagged unknown).
    """
    os.makedirs(cache_dir, exist_ok=True)

    def work(item):
        tile, entries = item
        polys = [p for _, p in entries]
        cache = os.path.join(cache_dir, '{}.json'.format(tile))
        try:
            if os.path.isfile(cache):
                with open(cache) as f:
                    feats = [shapely.from_wkb(bytes.fromhex(h)) for h in json.load(f)]
            else:
                minx, miny, maxx, maxy = shapely.total_bounds(np.asarray(polys, dtype=object))
                bbox = (minx - margin_m, miny - margin_m, maxx + margin_m, maxy + margin_m)
                # one Session per tile: requests sessions are not thread-safe
                with requests.Session() as session:
                    feats = fetch(bbox, session=session)
                with open(cache + '.tmp', 'w') as f:
                    json.dump([shapely.to_wkb(b, hex=True) for b in feats], f)
                os.replace(cache + '.tmp', cache)
        except BuildingServiceError as e:
            print('[{}] tile {}: service unavailable ({}), {} polygons left '
                  'unflagged'.format(label, tile, e, len(entries)), flush=True)
            return tile, [(k, None) for k, _ in entries], None
        shares = overlap_share(polys, feats, buffer_m)
        return tile, [(k, bool(s >= min_overlap)) for (k, _), s in zip(entries, shares)], len(feats)

    flags, n_feats, failed = {}, 0, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tile, res, nb in ex.map(work, polygons_by_tile.items()):
            flags.update(res)
            if nb is None:
                failed.append(tile)
            else:
                n_feats += nb
    stats = {'tiles': len(polygons_by_tile), 'tiles_failed': failed, 'features_fetched': n_feats}
    return flags, stats


def flag_on_building(polygons_by_tile, cache_dir, buffer_m=1.0, min_overlap=0.5,
                     margin_m=50.0, workers=4):
    """on_building flags (see flag_overlap)."""
    flags, stats = flag_overlap(polygons_by_tile, fetch_buildings, cache_dir, buffer_m,
                                min_overlap, margin_m, workers, 'buildings')
    stats['buildings_fetched'] = stats['features_fetched']
    return flags, stats


def flag_in_solar_farm(polygons_by_tile, cache_dir, buffer_m=0.0, min_overlap=0.5,
                       margin_m=50.0, workers=4):
    """in_solar_farm flags (see flag_overlap)."""
    return flag_overlap(polygons_by_tile, fetch_solar_farms, cache_dir, buffer_m,
                        min_overlap, margin_m, workers, 'solar farms')


def flag_in_rooftop_plant(polygons_by_tile, cache_dir, buffer_m=0.0, min_overlap=0.5,
                          margin_m=50.0, workers=4):
    """In a BD TOPO rooftop PV plant (see flag_overlap)."""
    return flag_overlap(polygons_by_tile, fetch_rooftop_plants, cache_dir, buffer_m,
                        min_overlap, margin_m, workers, 'rooftop plants')


def flag_on_parking(polygons_by_tile, cache_dir, buffer_m=1.0, min_overlap=0.5,
                    margin_m=50.0, workers=4):
    """On a BD TOPO car park (see flag_overlap); combined with the OSM car parks."""
    return flag_overlap(polygons_by_tile, fetch_parkings, cache_dir, buffer_m,
                        min_overlap, margin_m, workers, 'BD TOPO car parks')


def cached_features(cache_dir, tiles):
    """Geometries cached by flag_overlap for these tiles (tiles without a cache skipped)."""
    out = []
    for tile in tiles:
        path = os.path.join(cache_dir, '{}.json'.format(tile))
        if os.path.isfile(path):
            with open(path) as f:
                out += [shapely.from_wkb(bytes.fromhex(h)) for h in json.load(f)]
    return out
