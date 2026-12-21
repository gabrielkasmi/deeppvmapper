# -*- coding: utf-8 -*-
"""
Imagery source 'wcs': an OGC WCS 2.0 coverage (GeoServer) cut into a regular
grid of tiles in the profile CRS, one GetCoverage per cell at the native
resolution, e.g. the Brussels UrbIS orthophoto (5 cm, urbisgrid WCS).

Each tile is asked as an RGB GeoTIFF compressed in JPEG (GeoServer's
rangesubset and geotiff:compression parameters: ~5 MB instead of 100 MB for
a 250 m tile at 5 cm). A cell outside the coverage (HTTP 404), or inside its
extent but without data (GeoServer: HTTP 500 "Unable to read a coverage"),
is skipped.

spec (imagery.download): url (the WCS endpoint), coverages ({year: coverage
id}), size_m (tile size; small enough for the server to answer in time),
bands (range subset, default RED_BAND,GREEN_BAND,BLUE_BAND), axes (subset
axis labels, default X Y), workers.
"""
import os
import urllib.error
import urllib.parse
import urllib.request

NO_DATA = b'Unable to read a coverage'


def tile_url(spec, coverage, x, y, size):
    ax, ay = spec.get('axes', ['X', 'Y'])
    q = [('service', 'WCS'), ('version', '2.0.1'), ('request', 'GetCoverage'), ('coverageId', coverage),
         ('format', 'image/tiff'), ('rangesubset', spec.get('bands', 'RED_BAND,GREEN_BAND,BLUE_BAND')),
         ('geotiff:compression', 'JPEG'), ('geotiff:jpeg_quality', '90'),
         ('subset', '{}({},{})'.format(ax, x, x + size)), ('subset', '{}({},{})'.format(ay, y, y + size))]
    return spec['url'] + ('&' if '?' in spec['url'] else '?') + urllib.parse.urlencode(q, safe='(),:')


def _no_data(url):
    """True when the server answers that the cell holds no data."""
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'deeppvmapper'}), timeout=300)
    except urllib.error.HTTPError as e:
        return e.code == 500 and NO_DATA in e.read()
    return False


def download(spec, crs, year, geom, output_dir):
    from concurrent.futures import ThreadPoolExecutor
    from sources import _download_stream, grid_cells
    coverages = spec.get('coverages') or {}
    coverage = coverages.get(int(year)) or coverages.get(str(year))
    if not coverage:
        raise RuntimeError('no WCS coverage for {} (imagery.download.coverages: {})'.format(year, sorted(coverages)))
    size = int(spec.get('size_m', 250))
    cells = grid_cells(geom, crs, size)
    print('{} grid cells of {} m ({}).'.format(len(cells), size, coverage), flush=True)

    def one(cell):
        x, y = cell
        path = os.path.join(output_dir, '{}_{}_{}.tif'.format(coverage.split(':')[-1], x, y))
        url = tile_url(spec, coverage, x, y, size)
        try:
            if not _download_stream(url, path):
                return None
        except RuntimeError:
            if _no_data(url):
                return None
            raise
        with open(path, 'rb') as f:
            if f.read(4) not in (b'II*\x00', b'MM\x00*'):      # a service exception answered with 200
                os.remove(path)
                raise RuntimeError('{}: not a GeoTIFF'.format(url))
        return path

    got = 0
    with ThreadPoolExecutor(int(spec.get('workers', 4))) as ex:
        for i, path in enumerate(ex.map(one, cells), 1):
            if path:
                got += 1
                print('  [{}/{}] {}'.format(i, len(cells), os.path.basename(path)), flush=True)
    print('{} tiles downloaded, {} cells outside the coverage or without data.'.format(got, len(cells) - got), flush=True)
    if not got:
        raise RuntimeError('no tile of {} in the zone'.format(coverage))
