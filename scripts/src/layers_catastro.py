# -*- coding: utf-8 -*-
"""
Reference layer 'catastro-atom' (region es): the INSPIRE buildings of the
Spanish Cadastre (Dirección General del Catastro), from its ATOM download
service, one zip per municipality (GML, in the UTM zone of the province).

The Catastro WFS answers GML only, without paging, refuses boxes over 4 km²
and takes over a minute for 0.5 km² in towns: the municipality files are
faster (Sevilla: 35 MB, 58 723 buildings read in ~6 s). The national feed
lists one feed per province with its bbox, each province feed one zip per
municipality with its bbox: a query reads the municipalities whose bbox
meets it, each downloaded once into downloads_dir and kept in memory. The
Basque Country and Navarre (foral cadastres) are not in the service.

spec: feed (national ATOM feed), member (suffix of the GML in the zip,
default building.gml), id, date (GML attributes).
"""
import os
import re
import threading
import urllib.parse

import numpy as np
import requests
import shapely

from layers import USER_AGENT, LayerServiceError, VectorLayer

_NUM = re.compile(r'-?\d+(?:\.\d+)?')


def entries(xml):
    """[(href, lon/lat box)] of the entries of an ATOM feed (enclosure link, georss:polygon in lat lon)."""
    out = []
    for e in re.findall(r'<entry>(.*?)</entry>', xml, re.S):
        href = re.search(r'rel="enclosure"\s+href="([^"]+)"', e)
        poly = re.search(r'<georss:polygon>(.*?)</georss:polygon>', e, re.S)
        if not href or not poly:
            continue
        v = [float(x) for x in _NUM.findall(poly.group(1))]
        lat, lon = v[0::2], v[1::2]
        out.append((href.group(1).strip(), shapely.box(min(lon), min(lat), max(lon), max(lat))))
    return out


class CatastroLayer(VectorLayer):
    kind = 'catastro-atom'

    def __init__(self, spec, crs, role='layer', index=0, downloads_dir=None):
        super().__init__(spec, crs, role, index)
        from pyproj import Transformer
        self.feed = spec['feed']
        self.member = spec.get('member', 'building.gml')
        self.downloads_dir = downloads_dir
        self.label = '{} (Catastro)'.format(role)
        self._to_ll = Transformer.from_crs(self.crs, 4326, always_xy=True)
        self._lock = threading.Lock()
        self._provinces = None      # [(feed url, box)]
        self._munis = {}            # province feed -> [(zip url, box)]
        self._loaded = {}           # zip url -> (geoms, attrs, STRtree or None)

    def _get(self, url, path=None):
        url = urllib.parse.quote(url, safe=':/?&=%')      # municipality names have spaces
        try:
            r = requests.get(url, timeout=300, headers={'User-Agent': USER_AGENT}, stream=bool(path))
            r.raise_for_status()
            if not path:
                return r.content.decode('latin-1')
            with open(path + '.part', 'wb') as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
            os.replace(path + '.part', path)
        except requests.RequestException as e:
            raise LayerServiceError('{}: {!r}'.format(url, e))

    def _load(self, url):
        import pyogrio
        if not self.downloads_dir:
            raise LayerServiceError('no downloads_dir for the Catastro buildings')
        folder = os.path.join(self.downloads_dir, 'catastro')
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, os.path.basename(url))
        if not os.path.isfile(path):
            self._get(url, path)
        import zipfile
        with zipfile.ZipFile(path) as z:
            member = next((n for n in z.namelist() if n.endswith(self.member)), None)
        if member is None:
            raise LayerServiceError('{}: no *{} in the zip'.format(path, self.member))
        cols = [c for c in (self.id_field, self.date_field) if c]
        gdf = pyogrio.read_dataframe('/vsizip/{}/{}'.format(path, member), columns=cols)
        if gdf.crs is not None and gdf.crs.to_epsg() != self.crs:
            gdf = gdf.to_crs(self.crs)
        feats = self._post(list(zip(shapely.force_2d(gdf.geometry.values),
                                    gdf.drop(columns=gdf.geometry.name).to_dict('records'))))
        geoms = np.asarray([g for g, _ in feats], dtype=object)
        return geoms, [a for _, a in feats], shapely.STRtree(geoms) if len(geoms) else None

    def fetch(self, bbox, session=None):
        q = shapely.box(*shapely.bounds(shapely.transform(
            shapely.box(*bbox), lambda xy: np.column_stack(self._to_ll.transform(xy[:, 0], xy[:, 1])))))
        with self._lock:
            try:
                if self._provinces is None:
                    self._provinces = entries(self._get(self.feed))
                todo = []
                for feed, box in self._provinces:
                    if box.intersects(q):
                        if feed not in self._munis:
                            self._munis[feed] = entries(self._get(feed))
                        todo += [u for u, b in self._munis[feed] if b.intersects(q)]
                for u in todo:
                    if u not in self._loaded:
                        self._loaded[u] = self._load(u)
                        print('[{}] {}: {} buildings.'.format(self.label, os.path.basename(u),
                                                             len(self._loaded[u][0])), flush=True)
            except LayerServiceError:
                raise
            except Exception as e:
                raise LayerServiceError(repr(e))
        out, box = [], shapely.box(*bbox)
        for u in todo:
            geoms, attrs, tree = self._loaded[u]
            if tree is not None:
                out += [(geoms[i], attrs[i]) for i in sorted(tree.query(box, predicate='intersects'))]
        return out
