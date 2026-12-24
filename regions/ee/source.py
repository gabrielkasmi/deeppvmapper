# -*- coding: utf-8 -*-
"""
Custom imagery source for Estonia (region ee): the Estonian orthophoto of
Maa- ja Ruumiamet, 5 x 5 km map sheets of the 1:10 000 Basic Map (L-EST97,
EPSG:3301), one zipped GeoTIFF (YCbCr JPEG, 20 cm, 16 cm in towns) per sheet
and flight.

The file name carries the flight dates (63843_OF_RGB_GeoTIFF_2025_05_10-05_11.zip)
and cannot be built: it is read from the listing page of each sheet. Sheets
are flown every two to four years: per sheet, the newest flight of the year
or before (sources.zone.newest).

Profile spec (imagery.download):
    kind: custom
    module: ee/source.py
    index: <zip of the 5 km sheet index, field NR, downloaded once>
    listing: <URL template, {sheet} {product}>
    file: <URL template, {sheet} {product} {file}>
    product: <product name>
    workers: <int>  # parallel listing fetches below (default 4); the fetch_all
                    # loop parallelism is read by sources/__init__ (default 2)
"""

import re
from concurrent.futures import ThreadPoolExecutor

import net
from sources.fetch import Tile, stem
from sources.zone import newest


def flights(names, sheet):
    """(file, year) of the GeoTIFF flights of a sheet in its listing."""
    rx = re.compile(r'^{}_OF_RGB_GeoTIFF_(\d{{4}})\S*\.zip$'.format(re.escape(sheet)))
    return sorted((n, int(m.group(1))) for n in set(names) for m in [rx.match(n)] if m)


def tiles(spec, zone):
    import geopandas as gpd
    index = gpd.read_file('zip://' + net.cached(spec['index'], zone.downloads_dir))
    sheets = zone.intersecting(index).to_crs(zone.crs)
    print('{} map sheets of 5 km.'.format(len(sheets)), flush=True)

    def listing(sheet):
        html = net.get(spec['listing'].format(sheet=sheet, product=spec['product'])).decode('utf-8', 'replace')
        return re.findall(r'>([0-9]+_OF_[^<>\s]+\.zip)<', html)

    nums = [str(n) for n in sheets['NR']]
    with ThreadPoolExecutor(int(spec.get('workers', 4))) as ex:
        pages = list(ex.map(listing, nums))
    out = [Tile(stem(f), spec['file'].format(sheet=n, product=spec['product'], file=f), year=y, geom=g)
           for n, g, page in zip(nums, sheets.geometry, pages) for f, y in flights(page, n)]
    return newest(out, zone.area, zone.year)
