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

The building check can also return, for each polygon on a building, the
date_creation of the building it overlaps most (creation of the object in the
BD TOPO, filled for nearly all buildings; date_d_apparition, the construction
date, is rarely filled for recent buildings), plus the 'bulk days' of the
fetched buildings: days on which a large share of them was created at once
(database loads, not constructions). Used to spot the buildings more recent
than the LiDAR acquisition (aggregation, lidar_status 'updated').

Note: the WFS serves the CURRENT BD TOPO edition, not the one matching the
orthophoto year. Acceptable for a noise filter.
"""

import json
import os
import random
import time
from collections import Counter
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


def fetch_buildings_dated(bbox, session=None, **kw):
    """
    BD TOPO building footprints intersecting bbox, with their attributes:
    list of (geometry, {'cleabs', 'date_creation' ('YYYY-MM-DD' or None)}).
    """
    feats = fetch_features(bbox, LAYER, session=session, properties='geometrie,cleabs,date_creation', **kw)
    return [(g, {'cleabs': p.get('cleabs'), 'date_creation': (p.get('date_creation') or '')[:10] or None})
            for g, p in feats]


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


def overlap_share(polygons, buildings, buffer_m, best=False):
    """
    Share of each polygon's area lying on the (buffered) buildings. With
    best=True, also the index (in buildings) of the building each polygon
    overlaps most, -1 when none: returns (shares, best_index).
    """
    shares = np.zeros(len(polygons))
    best_idx = np.full(len(polygons), -1)
    if not buildings:
        return (shares, best_idx) if best else shares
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
            if best:
                try:
                    each = shapely.area(shapely.intersection(grown[idx], poly))
                except shapely.errors.GEOSException:
                    each = shapely.area(shapely.intersection(shapely.make_valid(grown[idx]), shapely.make_valid(poly)))
                best_idx[i] = int(idx[int(np.argmax(each))])
    return (shares, best_idx) if best else shares


def _read_cache(path):
    """(geometries, attributes or None) of a tile cache; attributes only in the dated format."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):              # {'wkb': [...], 'attrs': [...]}
        return [shapely.from_wkb(bytes.fromhex(h)) for h in data['wkb']], data['attrs']
    return [shapely.from_wkb(bytes.fromhex(h)) for h in data], None


def flag_overlap(polygons_by_tile, fetch, cache_dir, buffer_m=1.0, min_overlap=0.5,
                 margin_m=50.0, workers=4, label='buildings', with_attrs=False):
    """
    polygons_by_tile : {tile: [(key, shapely polygon in EPSG:2154), ...]}
    fetch            : bbox -> list of geometries (EPSG:2154), e.g. fetch_buildings;
                       with with_attrs, a list of (geometry, attributes dict)
    Returns ({key: True | False | None}, stats). None = service unavailable
    for that tile (kept, flagged unknown). With with_attrs, stats also holds
    'attrs' ({key: attributes of the feature the polygon overlaps most, for the
    polygons flagged True}) and 'all_attrs' (attributes of every fetched feature).
    """
    os.makedirs(cache_dir, exist_ok=True)

    def work(item):
        tile, entries = item
        polys = [p for _, p in entries]
        cache = os.path.join(cache_dir, '{}.json'.format(tile))
        try:
            feats, attrs = _read_cache(cache) if os.path.isfile(cache) else (None, None)
            if feats is None or (with_attrs and attrs is None):    # no cache, or one without attributes
                minx, miny, maxx, maxy = shapely.total_bounds(np.asarray(polys, dtype=object))
                bbox = (minx - margin_m, miny - margin_m, maxx + margin_m, maxy + margin_m)
                # one Session per tile: requests sessions are not thread-safe
                with requests.Session() as session:
                    got = fetch(bbox, session=session)
                feats, attrs = ([g for g, _ in got], [a for _, a in got]) if with_attrs else (got, None)
                wkb = [shapely.to_wkb(b, hex=True) for b in feats]
                with open(cache + '.tmp', 'w') as f:
                    json.dump({'wkb': wkb, 'attrs': attrs} if with_attrs else wkb, f)
                os.replace(cache + '.tmp', cache)
        except BuildingServiceError as e:
            print('[{}] tile {}: service unavailable ({}), {} polygons left '
                  'unflagged'.format(label, tile, e, len(entries)), flush=True)
            return tile, [(k, None) for k, _ in entries], None, {}, []
        if not with_attrs:
            shares = overlap_share(polys, feats, buffer_m)
            return tile, [(k, bool(s >= min_overlap)) for (k, _), s in zip(entries, shares)], len(feats), {}, []
        shares, best = overlap_share(polys, feats, buffer_m, best=True)
        on = [(k, bool(s >= min_overlap)) for (k, _), s in zip(entries, shares)]
        best_attrs = {k: attrs[b] for (k, flag), b in zip(on, best) if flag and b >= 0}
        return tile, on, len(feats), best_attrs, attrs

    flags, n_feats, failed, best_attrs, all_attrs = {}, 0, [], {}, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tile, res, nb, ba, aa in ex.map(work, polygons_by_tile.items()):
            flags.update(res)
            best_attrs.update(ba)
            all_attrs += aa
            if nb is None:
                failed.append(tile)
            else:
                n_feats += nb
    stats = {'tiles': len(polygons_by_tile), 'tiles_failed': failed, 'features_fetched': n_feats}
    if with_attrs:
        stats['attrs'], stats['all_attrs'] = best_attrs, all_attrs
    return flags, stats


def bulk_days(attrs, min_share=0.005, field='date_creation'):
    """
    Days on which more than min_share of the buildings (unique cleabs) were
    created in the BD TOPO: database loads, whose date_creation says nothing
    about the construction. Returns a set of 'YYYY-MM-DD'.
    """
    unique = {a.get('cleabs'): a.get(field) for a in attrs if a}
    days = Counter(d for d in unique.values() if d)
    n = len(unique)
    return {d for d, c in days.items() if n and c > min_share * n}


def flag_on_building(polygons_by_tile, cache_dir, buffer_m=1.0, min_overlap=0.5,
                     margin_m=50.0, workers=4, dates=False, bulk_share=0.005):
    """
    on_building flags (see flag_overlap). With dates=True, stats also holds
    'building_date' ({key: date_creation 'YYYY-MM-DD' of the building the
    polygon overlaps most, for the polygons on a building}) and 'bulk_days'
    (see bulk_days), from the same WFS query: no extra call.
    """
    if not dates:
        flags, stats = flag_overlap(polygons_by_tile, fetch_buildings, cache_dir, buffer_m,
                                    min_overlap, margin_m, workers, 'buildings')
    else:
        flags, stats = flag_overlap(polygons_by_tile, fetch_buildings_dated, cache_dir, buffer_m,
                                    min_overlap, margin_m, workers, 'buildings', with_attrs=True)
        stats['building_date'] = {k: a.get('date_creation') for k, a in stats.pop('attrs').items()}
        stats['bulk_days'] = bulk_days(stats.pop('all_attrs'), bulk_share)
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
            out += _read_cache(path)[0]
    return out
