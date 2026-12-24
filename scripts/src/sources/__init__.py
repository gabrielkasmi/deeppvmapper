# -*- coding: utf-8 -*-
"""
Imagery sources: download the orthophoto tiles of a zone to a local folder
(the pipeline always runs on local tiles), as set by imagery.download in the
region profile. Each source is a catalogue listing the tiles of the zone;
fetch.fetch_all gets them, kept as the source delivers them (see fetch.py).

Generic kinds (in this package):
  files        one downloadable file per tile, found by a catalogue: grid,
               listing, index or stac (files.py)
  service      a WMS or WCS cut into a grid of tiles (service.py)
  zip-index    tiles inside a large zip, read remotely or downloaded once (zips.py)
  none         tiles already in source_images_dir

Country-specific kinds (profile-local modules):
  custom       a module at regions/{profile}/source.py implementing
               tiles(spec, zone) -> [Tile, ...]; see docs/adding-a-country.md
               Used by countries whose access pattern fits no generic kind
               (e.g. Estonia's per-sheet listing, Flanders' order API,
               France's 7z archives).
"""

import importlib.util
import os

from . import files, service, zips
from .fetch import fetch_all
from .zone import Zone

ZONE_BUFFER_M = 500     # the zone polygons are generalized (NUTS 1:1M): keep the border tiles
CATALOGS = {'files': files.tiles, 'service': service.tiles, 'zip-index': zips.tiles}
DEFAULT_WORKERS = {'service': 4}

# Directory of the region profiles (regions/), set by region.py at load time.
REGIONS_DIR = None


def _load_custom_module(module_path):
    """Load a custom source module from regions/{module_path}."""
    if REGIONS_DIR is None:
        raise RuntimeError('REGIONS_DIR not set: cannot load custom source modules')
    path = os.path.join(REGIONS_DIR, module_path)
    if not os.path.isfile(path):
        raise RuntimeError('custom source module not found: {}'.format(path))
    spec = importlib.util.spec_from_file_location('custom_source_{}'.format(
        os.path.basename(module_path).replace('.py', '')), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def download(region, zone, year, output_dir, bbox=None):
    """Download the tiles of a zone (or of a lon/lat bbox) into output_dir."""
    spec = region.download or {'kind': 'none'}
    kind = spec.get('kind', 'none')
    os.makedirs(output_dir, exist_ok=True)

    if kind == 'none':
        raise RuntimeError("region {}: no imagery download (imagery.download.kind 'none'): put the tiles "
                           "in source_images_dir".format(region.name))

    if kind == 'custom':
        mod = _load_custom_module(spec['module'])
        # Two entry points: download(zone, year, output_dir, spec) for sources
        # that manage their own loop (e.g. one archive per zone), or
        # tiles(spec, zone) -> [Tile, ...] for the shared fetch_all loop.
        if hasattr(mod, 'download'):
            return mod.download(zone, year, output_dir, spec)
        import shapely
        geom = shapely.box(*bbox) if bbox else region.zone_geometry(zone, buffer_m=ZONE_BUFFER_M)
        z = Zone(str(zone), int(year), geom, region.crs, output_dir, region.downloads_dir)
        fetch_all(mod.tiles(spec, z), z, spec.get('workers', 2))
        return

    if kind not in CATALOGS:
        raise ValueError('unknown imagery source {!r} ({}, custom, none)'.format(
            kind, ', '.join(CATALOGS)))
    import shapely
    geom = shapely.box(*bbox) if bbox else region.zone_geometry(zone, buffer_m=ZONE_BUFFER_M)
    z = Zone(str(zone), int(year), geom, region.crs, output_dir, region.downloads_dir)
    fetch_all(CATALOGS[kind](spec, z), z, spec.get('workers', DEFAULT_WORKERS.get(kind, 2)))


def latest_imagery_year(region, zone, bbox=None):
    """Latest imagery year available for a zone (bbox in lon/lat if given).

    Resolves against the region profile's imagery.download spec, for the
    catalogues that support it (files.latest_year: stac for now). The resolved
    year is concrete: callers use it for folder/output naming BEFORE any
    download, so the rest of the pipeline only ever sees a real year. Raises
    RuntimeError when the source cannot resolve a 'latest' year."""
    spec = region.download or {'kind': 'none'}
    kind = spec.get('kind', 'none')
    if kind != 'files':
        raise RuntimeError("region {}: imagery kind {!r} cannot resolve a 'latest' year yet; "
                           "set the year explicitly (zone:year)".format(region.name, kind))
    import shapely
    geom = shapely.box(*bbox) if bbox else region.zone_geometry(zone, buffer_m=ZONE_BUFFER_M)
    return files.latest_year(spec, geom)
