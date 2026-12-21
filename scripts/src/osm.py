# -*- coding: utf-8 -*-

"""
OpenStreetMap layers (car parks, and for the regions without a national
database buildings and PV plants), read from a Geofabrik extract.

The extract (.osm.pbf) is downloaded once into downloads_dir and kept there
for the next zones and runs (delete it to get a newer one); every OSM layer
of the region profile is extracted from it in ONE pass (tag filters, see
layers.OSMLayer), each kept as a small cache in the working CRS in the
zone's temp folder. A resumed run reads the caches again.

Extract: a Geofabrik path ('europe/switzerland'), a full .osm.pbf URL,
'fr-departments' (the Geofabrik region of a French department: Geofabrik
splits France by the former regions), or {zone code prefix: one of these}
(the longest prefix of the zone code wins, e.g. NUTS-2 -> Geofabrik region).

The pipeline input stays the orthophoto: these are auxiliary layers for the
post-processing, downloaded to avoid querying an online service per tile.
OSM data (c) OpenStreetMap contributors, ODbL.

    python osm.py 13 --cache temp/D013_2026/osm               # prefetch (run.sh), France
    python osm.py any --cache temp/x/osm --region regions/ch.yml --downloads-dir downloads
"""

import hashlib
import json
import os
import time

import numpy as np
import shapely
from pyproj import Transformer

GEOFABRIK = 'https://download.geofabrik.de/{}-latest.osm.pbf'

# Geofabrik regions of France (former regions) -> departments
REGIONS = {
    'alsace': ['67', '68'],
    'aquitaine': ['24', '33', '40', '47', '64'],
    'auvergne': ['3', '15', '43', '63'],
    'basse-normandie': ['14', '50', '61'],
    'bourgogne': ['21', '58', '71', '89'],
    'bretagne': ['22', '29', '35', '56'],
    'centre': ['18', '28', '36', '37', '41', '45'],
    'champagne-ardenne': ['8', '10', '51', '52'],
    'corse': ['2A', '2B'],
    'franche-comte': ['25', '39', '70', '90'],
    'haute-normandie': ['27', '76'],
    'ile-de-france': ['75', '77', '78', '91', '92', '93', '94', '95'],
    'languedoc-roussillon': ['11', '30', '34', '48', '66'],
    'limousin': ['19', '23', '87'],
    'lorraine': ['54', '55', '57', '88'],
    'midi-pyrenees': ['9', '12', '31', '32', '46', '65', '81', '82'],
    'nord-pas-de-calais': ['59', '62'],
    'pays-de-la-loire': ['44', '49', '53', '72', '85'],
    'picardie': ['2', '60', '80'],
    'poitou-charentes': ['16', '17', '79', '86'],
    'provence-alpes-cote-d-azur': ['4', '5', '6', '13', '83', '84'],
    'rhone-alpes': ['1', '7', '26', '38', '42', '69', '73', '74'],
    'guadeloupe': ['971'],
    'martinique': ['972'],
    'guyane': ['973'],
    'reunion': ['974'],
    'mayotte': ['976'],
}
DPT_REGION = {d: r for r, dpts in REGIONS.items() for d in dpts}


def region_of(dpt):
    """Geofabrik region of a French department code ('13', '013', '2A'...)."""
    key = str(dpt).strip().upper().lstrip('0') or '0'
    if key not in DPT_REGION:
        raise ValueError('No Geofabrik region for department {!r}'.format(dpt))
    return DPT_REGION[key]


def extract_url(extract, zone=None):
    """URL of the .osm.pbf for a profile's osm.extract value."""
    if not extract:
        raise ValueError('no OSM extract set for this region (osm.extract in the profile)')
    if isinstance(extract, dict):   # {zone code prefix: extract}: the longest prefix of the zone
        keys = [k for k in extract if str(zone or '').upper().startswith(str(k).upper())]
        if not keys:
            raise ValueError('no OSM extract for zone {} (osm.extract: {})'.format(zone, sorted(extract)))
        extract = extract[max(keys, key=len)]
    if extract == 'fr-departments':
        return GEOFABRIK.format('europe/france/{}'.format(region_of(zone)))
    if extract.startswith(('http://', 'https://')):
        return extract
    return GEOFABRIK.format(extract.strip('/'))


# ---------------------------------------------------------------------------
# Tag filters
# ---------------------------------------------------------------------------

def _values(v):
    return None if v in ('*', None) else ({str(x) for x in v} if isinstance(v, (list, tuple, set)) else {str(v)})


def tag_matcher(tags=None, not_tags=None):
    """
    Predicate on an OSM tag mapping: every key of `tags` present with one of
    its values ('*' = any value), no key of `not_tags` with one of its values.
    """
    req = [(k, _values(v)) for k, v in (tags or {}).items()]
    excl = [(k, _values(v)) for k, v in (not_tags or {}).items()]

    def match(t):
        for k, vals in req:
            v = t.get(k)
            if v is None or (vals is not None and v not in vals):
                return False
        for k, vals in excl:
            v = t.get(k)
            if v is not None and (vals is None or v in vals):
                return False
        return True
    return match


def filter_key(spec):
    """Stable name of a tag filter (cache file name)."""
    s = json.dumps({'tags': spec.get('tags') or {}, 'not_tags': spec.get('not_tags') or {}}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def extract_areas(pbf, filters, crs):
    """
    One pass over the extract: {key: [geometry in crs]} of the areas (closed
    ways, multipolygons) matching each filter {key: spec}.
    """
    import osmium

    wkb = osmium.geom.WKBFactory()
    matchers = {k: tag_matcher(s.get('tags'), s.get('not_tags')) for k, s in filters.items()}

    class Handler(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.out = {k: [] for k in filters}

        def area(self, a):
            tags = {t.k: t.v for t in a.tags}
            hit = [k for k, m in matchers.items() if m(tags)]
            if not hit:
                return
            try:
                g = shapely.from_wkb(bytes.fromhex(wkb.create_multipolygon(a)))
            except Exception:                       # broken OSM geometry
                return
            for k in hit:
                self.out[k].append(g)

    h = Handler()
    h.apply_file(pbf, locations=True, idx='flex_mem')
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    out = {}
    for k, geoms in h.out.items():
        geoms = np.asarray(geoms, dtype=object)
        if len(geoms):
            geoms = shapely.transform(geoms, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
            geoms = shapely.make_valid(geoms)
        out[k] = [g for g in geoms if g is not None and not g.is_empty]
    return out


def _cache_path(cache_dir, key):
    return os.path.join(cache_dir, 'osm_{}.wkb.npy'.format(key))


def _write(path, geoms, crs):
    # WKB in a .npy file: no extra dependency (geopandas' parquet needs pyarrow,
    # absent from the image), and an empty list round-trips. The CRS is the
    # working CRS of the run, known to the reader.
    tmp = '{}.tmp{}.npy'.format(path, os.getpid())
    np.save(tmp, np.asarray(shapely.to_wkb(np.asarray(list(geoms), dtype=object)), dtype=object),
            allow_pickle=True)
    os.replace(tmp, path)


def _read(path):
    return list(shapely.from_wkb(np.load(path, allow_pickle=True)))


def layer_geometries(extract, zone, cache_dir, filters, key, crs, downloads_dir):
    """
    Geometries of the filter `key` (one of `filters`, {key: spec}), from its
    cache in cache_dir, else extracted with every other uncached filter in one
    pass over the extract (downloaded once into downloads_dir).
    """
    import net
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_dir, key)
    if os.path.isfile(path):
        return _read(path)
    todo = {k: s for k, s in filters.items() if not os.path.isfile(_cache_path(cache_dir, k))}
    t0 = time.time()
    pbf = net.cached(extract_url(extract, zone), os.path.join(downloads_dir, 'osm'))
    got = extract_areas(pbf, todo, crs)
    for k, geoms in got.items():
        _write(_cache_path(cache_dir, k), geoms, crs)
    print('[osm] {} ({:.0f} s).'.format(
        ', '.join('{} {}'.format(len(g), k) for k, g in got.items()), time.time() - t0), flush=True)
    return got[key]


def prefetch(zone, cache_dir, region):
    """Extract every OSM layer of the region (run.sh prefetch)."""
    filters = region.osm_filters()
    if not filters:
        print('[osm] no OSM layer in region {}.'.format(region.name))
        return
    layer_geometries(region.osm_extract, zone, cache_dir, filters, next(iter(filters)), region.crs,
                     region.downloads_dir)


if __name__ == '__main__':
    import argparse
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from region import load_region
    p = argparse.ArgumentParser(description='Prefetch the OSM layers of a zone.')
    p.add_argument('zone')
    p.add_argument('--cache', required=True, help='cache directory (temp_dir/osm)')
    p.add_argument('--region', default='fr', help='region profile (name or path)')
    p.add_argument('--downloads-dir', default=None, help='extracts kept across zones (default <repo>/downloads)')
    a = p.parse_args()
    reg = load_region({'region': a.region, 'downloads_dir': a.downloads_dir})
    prefetch(reg.normalize_zone(a.zone), a.cache, reg)
