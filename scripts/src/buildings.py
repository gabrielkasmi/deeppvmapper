# -*- coding: utf-8 -*-

"""
Checks of the detections against reference vector layers -- buildings, car
parks, PV plants -- whatever their source (see layers.py and the region
profile: IGN BD TOPO WFS for France, a national WFS, OpenStreetMap, a file):

  - buildings      -> on_building (+ the date of the building, when the
                      source has one)
  - parkings       -> on_parking (solar carports)
  - solar_farms    -> in_solar_farm (ground-mounted / floating PV plants)
  - rooftop_plants -> keeps the polygons split at the plane cap

One query per image tile that holds detections, on the bounding box of its
detections (plus a margin). A polygon is "on" a layer when at least
`min_overlap` of its area lies on its features grown by `buffer_m` (absorbs
the ~1 m misregistration between the orthophoto and the vector data, and
L-shaped roofs that a centroid test would miss). Several sources of one role
are combined with OR (True when any says so, None only when all failed).

Fail-soft: a tile whose query still fails after the retries gets None
(unknown) for its polygons instead of stopping the run. Responses are cached
in temp_dir (one folder per source) so a resumed run does not query again.

The building check can also return, for each polygon on a building, the date
of the building it overlaps most (BD TOPO date_creation: creation of the
object in the database; PDOK BAG bouwjaar: construction year...), plus the
'bulk days' of the fetched buildings: days on which a large share of them was
created at once (database loads, not constructions). Used to spot the
buildings more recent than the surface model (aggregation, lidar_status
'updated').

Note: the online services serve their CURRENT edition, not the one matching
the orthophoto year. Acceptable for a noise filter.
"""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import shapely

from layers import LayerServiceError


class BuildingServiceError(RuntimeError):
    pass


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
    polygons_by_tile : {tile: [(key, shapely polygon in the working CRS), ...]}
    fetch            : bbox -> list of geometries (working CRS), e.g. a VectorLayer fetch;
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
        except (BuildingServiceError, LayerServiceError) as e:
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


def bulk_days(attrs, min_share=0.005, field='date', id_field='id'):
    """
    Days on which more than min_share of the buildings (unique ids) were
    created: database loads, whose date says nothing about the construction.
    Returns a set of 'YYYY-MM-DD'. Sources whose date is a construction date
    (not a database date) set bulk_days: false in the profile and are left
    out by flag_role.
    """
    unique = {a.get(id_field): a.get(field) for a in attrs if a}
    days = Counter(d for d in unique.values() if d)
    n = len(unique)
    return {d for d, c in days.items() if n and c > min_share * n}


def _combine(results):
    """OR of the flags of several sources: True if any, None when all unknown, else False."""
    out = {}
    for flags in results:
        for k, v in flags.items():
            prev = out.get(k, None)
            if v is True or prev is True:
                out[k] = True
            elif v is False or prev is False:
                out[k] = False
            else:
                out[k] = None
    return out


def flag_role(polygons_by_tile, layers, cache_dir, buffer_m=1.0, min_overlap=0.5,
              margin_m=50.0, workers=4, with_attrs=False):
    """
    Flags of one role from its sources (layers.VectorLayer list), combined
    with OR. Each source has its own cache folder under cache_dir. With
    with_attrs, stats['attrs'] / stats['all_attrs'] come from the sources
    that carry a date (the first source flagging a polygon wins).
    """
    results, failed, n_feats, attrs, all_attrs = [], set(), 0, {}, []
    for layer in layers:
        dated = with_attrs and layer.has_date
        fetch = layer.fetch if dated else (lambda bbox, session=None, _l=layer: [g for g, _ in _l.fetch(bbox, session)])
        flags, stats = flag_overlap(polygons_by_tile, fetch, os.path.join(cache_dir, layer.cache_name),
                                    buffer_m, min_overlap, margin_m, workers, layer.label,
                                    with_attrs=dated)
        results.append(flags)
        failed |= set(stats['tiles_failed'])
        n_feats += stats['features_fetched']
        if dated:
            for k, a in stats['attrs'].items():
                attrs.setdefault(k, a)
            if layer.spec.get('bulk_days', True):
                all_attrs += stats['all_attrs']
    flags = _combine(results) if results else {k: None for e in polygons_by_tile.values() for k, _ in e}
    stats = {'tiles': len(polygons_by_tile), 'tiles_failed': sorted(failed), 'features_fetched': n_feats,
             'sources': [l.label for l in layers]}
    if with_attrs:
        stats['attrs'], stats['all_attrs'] = attrs, all_attrs
    return flags, stats


def flag_on_building(polygons_by_tile, cache_dir, buffer_m=1.0, min_overlap=0.5,
                     margin_m=50.0, workers=4, dates=False, bulk_share=0.005, layers=()):
    """
    on_building flags (see flag_role). With dates=True, stats also holds
    'building_date' ({key: date 'YYYY-MM-DD' of the building the polygon
    overlaps most, for the polygons on a dated building}) and 'bulk_days'
    (see bulk_days), from the same queries: no extra call.
    """
    flags, stats = flag_role(polygons_by_tile, layers, cache_dir, buffer_m, min_overlap,
                             margin_m, workers, with_attrs=dates)
    if dates:
        stats['building_date'] = {k: a.get('date') for k, a in stats.pop('attrs').items()}
        stats['bulk_days'] = bulk_days(stats.pop('all_attrs'), bulk_share)
    stats['buildings_fetched'] = stats['features_fetched']
    return flags, stats


def flag_in_solar_farm(polygons_by_tile, cache_dir, buffer_m=0.0, min_overlap=0.5,
                       margin_m=50.0, workers=4, layers=()):
    """in_solar_farm flags (see flag_role)."""
    return flag_role(polygons_by_tile, layers, cache_dir, buffer_m, min_overlap, margin_m, workers)


def flag_in_rooftop_plant(polygons_by_tile, cache_dir, buffer_m=0.0, min_overlap=0.5,
                          margin_m=50.0, workers=4, layers=()):
    """In a rooftop PV plant (see flag_role)."""
    return flag_role(polygons_by_tile, layers, cache_dir, buffer_m, min_overlap, margin_m, workers)


def flag_on_parking(polygons_by_tile, cache_dir, buffer_m=1.0, min_overlap=0.5,
                    margin_m=50.0, workers=4, layers=()):
    """
    On a car park, any source (see flag_role). stats['geometries'] holds the
    car parks fetched by every source (cached), for the carport merge.
    """
    flags, stats = flag_role(polygons_by_tile, layers, cache_dir, buffer_m, min_overlap, margin_m, workers)
    stats['geometries'] = [g for l in layers for g in
                           cached_features(os.path.join(cache_dir, l.cache_name), polygons_by_tile.keys())]
    return flags, stats


def cached_features(cache_dir, tiles):
    """Geometries cached by flag_overlap for these tiles (tiles without a cache skipped)."""
    out = []
    for tile in tiles:
        path = os.path.join(cache_dir, '{}.json'.format(tile))
        if os.path.isfile(path):
            out += _read_cache(path)[0]
    return out
