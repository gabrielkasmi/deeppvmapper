# -*- coding: utf-8 -*-
"""The zone of a download: what every imagery catalogue needs to know about it."""

import math
import os
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.prepared
from pyproj import Transformer


def _to(geom, src, dst):
    tr = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(geom, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))


@dataclass
class Zone:
    code: str                   # zone code (department, NUTS-3, commune...)
    year: int
    geom: object                # polygon, lon/lat
    crs: int                    # working CRS (EPSG)
    out: str                    # folder of the tiles
    downloads_dir: str = None   # files kept across zones and runs
    _in_crs: object = field(default=None, repr=False)

    @property
    def area(self):
        """The zone in the working CRS."""
        if self._in_crs is None:
            self._in_crs = _to(self.geom, 4326, self.crs)
        return self._in_crs

    def in_crs(self, crs):
        """The zone in crs: an EPSG code or the CRS of a raster (rasterio)."""
        if not isinstance(crs, int):
            from .fetch import same_crs
            if same_crs(crs, self.crs):
                return self.area
            crs = crs.to_wkt()
        return self.area if crs == self.crs else _to(self.geom, 4326, crs)

    def cells(self, size):
        """(xmin, ymin) of the size m cells of the working CRS grid intersecting the zone."""
        g = shapely.prepared.prep(self.area)
        x0, y0, x1, y1 = self.area.bounds
        xs = range(int(math.floor(x0 / size)) * size, int(math.ceil(x1 / size)) * size, size)
        ys = range(int(math.floor(y0 / size)) * size, int(math.ceil(y1 / size)) * size, size)
        return [(x, y) for x in xs for y in ys if g.intersects(shapely.box(x, y, x + size, y + size))]

    def intersecting(self, gdf):
        """Rows of a GeoDataFrame intersecting the zone."""
        return gdf[gdf.intersects(_to(self.geom, 4326, gdf.crs))]

    def for_year(self, by_year, what='imagery.download.urls'):
        """Value of a {year: value} mapping of the profile for the zone's year."""
        by_year = by_year or {}
        v = by_year.get(int(self.year), by_year.get(str(self.year)))
        if v is None:
            raise RuntimeError('no imagery for {} ({}: {})'.format(self.year, what, sorted(by_year, key=str)))
        return v

    def for_zone(self, by_zone):
        """Value of a {zone code or code prefix: value} mapping (the longest prefix wins), None if none."""
        z = str(self.code).upper()
        keys = [k for k in by_zone if z.startswith(str(k).upper())]
        return by_zone[max(keys, key=lambda k: len(str(k)))] if keys else None

    def scratch(self, name):
        """A work folder under the tile folder, removed by fetch_all."""
        p = os.path.join(self.out, '_work', name)
        os.makedirs(p, exist_ok=True)
        return p


def newest(tiles, area, year, lookback=None):
    """
    Per place, the newest tile flown in `year` or before (for a same year:
    finest pixel first, then the last name, i.e. the later flight in names
    that carry its date), at most `lookback` years back: a tile is kept when its
    part of the zone (area, working CRS) is not already covered by the tiles
    kept (2% margin). Tiles without a year are all kept.
    """
    dated = [t for t in tiles if t.year is not None and t.year <= int(year)
             and (lookback is None or t.year > int(year) - int(lookback))]
    dated.sort(key=lambda t: t.name, reverse=True)
    dated.sort(key=lambda t: (-t.year, t.pixel or 0))       # stable: the later name first within
    kept, covered = [t for t in tiles if t.year is None], shapely.Polygon()
    for t in dated:
        part = t.geom.intersection(area)
        if part.is_empty or part.difference(covered).area < 0.02 * part.area:
            continue
        kept.append(t)
        covered = covered.union(t.geom)
    return kept
