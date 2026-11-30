# -*- coding: utf-8 -*-

"""
OpenStreetMap car parks, used by the post-processing to keep the solar
carports (ombrieres): they stand on car parks, which BD TOPO does not map as
buildings.

Source: the Geofabrik regional extract (.osm.pbf, 0.1 to 0.6 GB; Geofabrik
splits France by the former regions) of the department, downloaded once into
temp_dir and deleted once the car parks are extracted, like the other
temporary files. The car parks (amenity=parking, as areas) are kept as a
small cache (WKB, Lambert 93) next to it, so a resumed run reads them again
without downloading.

The pipeline input stays the BD ORTHO: this is an auxiliary layer for the
post-processing, downloaded to avoid querying an online service per tile.
OSM data (c) OpenStreetMap contributors, ODbL.

    python osm.py 13 --cache temp/D013_2026/osm      # prefetch (run.sh)
"""

import json
import os
import time
import urllib.request

import numpy as np
import shapely
from pyproj import Transformer

GEOFABRIK  = 'https://download.geofabrik.de/europe/france/{0}/{0}-latest.osm.pbf'
USER_AGENT = 'deeppvmapper'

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
    """Geofabrik region of a department code ('13', '013', '2A'...)."""
    key = str(dpt).strip().upper().lstrip('0') or '0'
    if key not in DPT_REGION:
        raise ValueError('No Geofabrik region for department {!r}'.format(dpt))
    return DPT_REGION[key]


def download(region, path, retries=3):
    """Download the regional extract to path (atomic: .part then rename)."""
    url = GEOFABRIK.format(region)
    tmp = '{}.part{}'.format(path, os.getpid())   # unique: prefetch and run may overlap
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, path)
            return path
        except Exception as e:                      # network errors, HTTP 5xx
            if attempt == retries:
                raise RuntimeError('OSM extract {} unavailable: {!r}'.format(url, e))
            time.sleep(5 * 2 ** attempt)


def extract_parkings(pbf):
    """Car parks (amenity=parking, closed ways and multipolygons) as Lambert 93 geometries."""
    import osmium

    wkb = osmium.geom.WKBFactory()

    class Handler(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.geoms = []

        def area(self, a):
            if a.tags.get('amenity') != 'parking':
                return
            try:
                self.geoms.append(shapely.from_wkb(bytes.fromhex(wkb.create_multipolygon(a))))
            except Exception:                       # broken OSM geometry
                pass

    h = Handler()
    h.apply_file(pbf, locations=True, idx='flex_mem')
    geoms = np.asarray(h.geoms, dtype=object)
    if not len(geoms):
        return []
    tr = Transformer.from_crs(4326, 2154, always_xy=True)
    geoms = shapely.transform(geoms, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
    geoms = shapely.make_valid(geoms)
    return [g for g in geoms if g is not None and not g.is_empty]


def parkings(dpt, cache_dir, keep_pbf=False):
    """
    OSM car parks of the department's region (Lambert 93 geometries), from the
    cache in cache_dir, else downloaded and extracted (the .osm.pbf is then
    deleted unless keep_pbf).
    """
    region = region_of(dpt)
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, 'parkings_{}.json'.format(region))
    if os.path.isfile(cache):
        with open(cache) as f:
            return [shapely.from_wkb(bytes.fromhex(h)) for h in json.load(f)]

    pbf = os.path.join(cache_dir, '{}-latest.osm.pbf'.format(region))
    t0 = time.time()
    if not os.path.isfile(pbf):
        print('[osm] downloading the {} extract (Geofabrik)...'.format(region), flush=True)
        download(region, pbf)
    geoms = extract_parkings(pbf)
    tmp = '{}.tmp{}'.format(cache, os.getpid())
    with open(tmp, 'w') as f:
        json.dump([shapely.to_wkb(g, hex=True) for g in geoms], f)
    os.replace(tmp, cache)
    if not keep_pbf and os.path.isfile(pbf):
        os.remove(pbf)
    print('[osm] {} car parks in {} ({:.0f} s).'.format(len(geoms), region, time.time() - t0), flush=True)
    return geoms


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Prefetch the OSM car parks of a department.')
    p.add_argument('dpt')
    p.add_argument('--cache', required=True, help='cache directory (temp_dir/osm)')
    a = p.parse_args()
    parkings(a.dpt, a.cache)
