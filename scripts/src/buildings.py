# -*- coding: utf-8 -*-

"""
Building check of the detections against BD TOPO, queried on the fly from the
IGN Geoplateforme WFS (layer BDTOPO_V3:batiment) -- no BD TOPO download.

One query per IGN tile that holds detections, on the bounding box of its
detections (plus a margin), paged by 5,000 buildings. A polygon is "on a
building" when at least `min_overlap` of its area lies on BD TOPO buildings
grown by `buffer_m` (absorbs the ~1 m misregistration between the
orthophoto and BD TOPO, and L-shaped roofs that a centroid test would miss).

Fail-soft: a tile whose query still fails after the retries gets
on_building = None (unknown) for its polygons instead of stopping the run.
Responses are cached in temp_dir so a resumed run does not query again.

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


def fetch_buildings(bbox, session=None, timeout=60, retries=4, backoff=2.0):
    """
    BD TOPO building footprints intersecting bbox = (minx, miny, maxx, maxy)
    in EPSG:2154. Returns a list of 2D shapely geometries (EPSG:2154).
    """
    session = session or requests.Session()
    session.headers.setdefault('User-Agent', USER_AGENT)
    params = {
        'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature',
        'TYPENAMES': LAYER, 'SRSNAME': 'EPSG:2154',
        'OUTPUTFORMAT': 'application/json', 'PROPERTYNAME': 'geometrie,cleabs',
        # a stable order is required for consistent paging
        'SORTBY': 'cleabs', 'COUNT': PAGE_SIZE,
        'BBOX': '{},{},{},{},urn:ogc:def:crs:EPSG::2154'.format(*bbox),
    }
    geoms, start = [], 0
    while True:
        page = _get_json(session, dict(params, STARTINDEX=start), timeout, retries, backoff)
        feats = page.get('features', [])
        for f in feats:
            if f.get('geometry'):
                geoms.append(shapely.force_2d(shape(f['geometry'])))
        if len(feats) < PAGE_SIZE:
            return geoms
        start += PAGE_SIZE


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
            covered = shapely.union_all(grown[idx]).intersection(poly).area
            shares[i] = covered / poly.area
    return shares


def flag_on_building(polygons_by_tile, cache_dir, buffer_m=1.0, min_overlap=0.5,
                     margin_m=50.0, workers=4):
    """
    polygons_by_tile : {tile: [(key, shapely polygon in EPSG:2154), ...]}
    Returns ({key: True | False | None}, stats). None = building service
    unavailable for that tile (kept, flagged unknown).
    """
    os.makedirs(cache_dir, exist_ok=True)

    def work(item):
        tile, entries = item
        polys = [p for _, p in entries]
        cache = os.path.join(cache_dir, '{}.json'.format(tile))
        try:
            if os.path.isfile(cache):
                with open(cache) as f:
                    buildings = [shapely.from_wkb(bytes.fromhex(h)) for h in json.load(f)]
            else:
                minx, miny, maxx, maxy = shapely.total_bounds(np.asarray(polys, dtype=object))
                bbox = (minx - margin_m, miny - margin_m, maxx + margin_m, maxy + margin_m)
                # one Session per tile: requests sessions are not thread-safe
                with requests.Session() as session:
                    buildings = fetch_buildings(bbox, session=session)
                with open(cache, 'w') as f:
                    json.dump([shapely.to_wkb(b, hex=True) for b in buildings], f)
        except BuildingServiceError as e:
            print('[buildings] tile {}: service unavailable ({}), {} polygons left '
                  'unflagged'.format(tile, e, len(entries)), flush=True)
            return tile, [(k, None) for k, _ in entries], None
        shares = overlap_share(polys, buildings, buffer_m)
        return tile, [(k, bool(s >= min_overlap)) for (k, _), s in zip(entries, shares)], len(buildings)

    flags, n_buildings, failed = {}, 0, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tile, res, nb in ex.map(work, polygons_by_tile.items()):
            flags.update(res)
            if nb is None:
                failed.append(tile)
            else:
                n_buildings += nb
    stats = {'tiles': len(polygons_by_tile), 'tiles_failed': failed,
             'buildings_fetched': n_buildings}
    return flags, stats
