# -*- coding: utf-8 -*-
"""
Imagery source 'zip-index': tiles inside a large zip, one zip per zone or
group of zones, e.g. the New York State orthoimagery (one zip per borough,
6.7 GB for Queens) or the Walloon orthophotos (one zip per province, up to
41 GB). The tiles intersecting the zone are read from the remote zip with
HTTP range requests; with `whole: true` (servers without range requests) the
zip is downloaded once into downloads_dir and read from there, so later
zones of the same zip cost nothing. Tiles are picked with the tile index
(shapefile) of the zip, or else by the extent of each raster (georeferenced
or with a world file).

spec: urls {year: {zone code or prefix: url}} (the longest prefix wins: BE33
for the arrondissements BE33x), name_field (index field holding the tile
name), suffix ('.jp2'), whole.
"""

import io
import os
import threading
import urllib.request
import zipfile

import net
from .fetch import RASTER_EXT, Tile, extract, stem, url_name


class RemoteFile(io.RawIOBase):
    """A remote file read with HTTP range requests (for zipfile)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': net.USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        with net.open_url(self.url, headers={'Range': 'bytes={}-{}'.format(self.pos, self.pos + n - 1)}) as r:
            if getattr(r, 'status', 200) != 206:
                # A server that ignores Range answers 200 with the WHOLE file:
                # refuse it instead of growing the buffer by gigabytes.
                raise RuntimeError('{}: server ignored the Range request (HTTP {})'.format(
                    self.url, getattr(r, 'status', 200)))
            data = r.read()
        if len(data) > n:
            raise RuntimeError('{}: Range answer larger than requested'.format(self.url))
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def remote_zip(url):
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 8 << 20))


def _by_index(zf, names, field, suffix, zone, work):
    import geopandas as gpd
    shp = next(n for n in names if n.lower().endswith('.shp'))
    index = gpd.read_file(extract(zf, shp, work))
    by_base = {os.path.basename(n).lower(): n for n in names}
    return [by_base[(str(v) + suffix).lower()] for v in zone.intersecting(index)[field]
            if (str(v) + suffix).lower() in by_base]


def _by_extent(path, names, zone):
    """Rasters of a local zip whose extent meets the zone (no CRS: the working one)."""
    import rasterio
    import shapely
    hits = []
    for n in names:
        if n.lower().endswith(RASTER_EXT):
            with rasterio.open('/vsizip/{}/{}'.format(path, n)) as ds:
                if shapely.box(*ds.bounds).intersects(zone.in_crs(ds.crs or zone.crs)):
                    hits.append(n)
    return hits


def tiles(spec, zone):
    by_zone = zone.for_year(spec.get('urls'))
    url = zone.for_zone(by_zone)
    if not url:
        raise RuntimeError('no imagery zip for zone {} in {} (zones: {})'.format(zone.code, zone.year, sorted(by_zone)))
    if spec.get('whole'):       # no range requests: the whole zip, once
        if not zone.downloads_dir:
            raise RuntimeError('no downloads_dir for {}'.format(url))
        local = net.cached(url, os.path.join(zone.downloads_dir, 'zips'), name=url_name(url), progress=True)
        zf = zipfile.ZipFile(local)
    else:
        local, zf = None, remote_zip(url)
    names = zf.namelist()
    if any(n.lower().endswith('.shp') for n in names):
        members = _by_index(zf, names, spec.get('name_field', 'Image'), spec.get('suffix', '.jp2'), zone,
                            zone.scratch('index'))
    elif local:
        members = _by_extent(local, names, zone)
    else:
        raise RuntimeError('{}: no tile index (.shp) in the zip'.format(url))
    print('{}: {} tiles intersecting the zone.'.format(os.path.basename(url), len(members)), flush=True)
    lock = threading.Lock()         # one reader of the zip at a time

    def get(work, m):
        with lock:
            return extract(zf, m, work)
    return [Tile(stem(os.path.basename(m)), get=lambda work, m=m: get(work, m), year=zone.year) for m in members]
