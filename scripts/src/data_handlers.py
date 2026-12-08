# -*- coding: utf-8 -*-

import numpy as np
import cv2
import geojson
import os

import shapely
from pyproj import Transformer


# ---------------------------------------------------------------------------
# Polygon aggregation  (vectorised with cv2.fillPoly — replaces pixel loop)
# ---------------------------------------------------------------------------

def aggregate_polygons(arrays, grid):
    """
    Merges adjacent detection polygons that share raster pixels.

    Replaces the old itertools.product pixel loop with cv2.fillPoly:
    same output, ~100× faster on real data.

    arrays : list of {'PX': [[x,y],...], 'LAMB93': [[x,y],...]}
    grid   : (geotransform, width, height) of the parent tile at the target
             GSD (imagery.TileIndex.grid)
    """
    (ulx, xres, _, uly, _, yres), width, height = grid

    mask = np.zeros((height, width), dtype=np.uint8)

    for array in arrays:
        pts = np.array(array['PX'], dtype=np.int32)
        if pts.shape[0] < 3:
            continue
        cv2.fillPoly(mask, [pts], 1)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    outputs = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        px   = contour.squeeze(1)
        lamb = np.empty(px.shape, dtype=np.float64)
        lamb[:, 0] = px[:, 0] * xres + ulx
        lamb[:, 1] = px[:, 1] * yres + uly
        outputs.append({'PX': px.tolist(), 'LAMB93': lamb.tolist()})

    return outputs


def merge_across_tiles(merged, tol=0.3):
    """
    Merges the polygons of an installation cut by a tile border.

    aggregate_polygons() merges the detections within a tile (across its
    thumbnails), on a mask of that tile: an installation straddling two
    tiles comes out as two polygons, one per tile, touching along the border.
    Polygons of different tiles closer than `tol` metres (working CRS; one
    pixel is 0.2 m) are merged into one; the merged polygon is attached to
    the tile that holds most of its area.

    merged : {tile: {idx: {'PX': ..., 'LAMB93': [[x, y], ...]}}}
    Returns (same structure, number of polygons merged away). 'PX' is dropped
    for the merged polygons (pixel coordinates of one tile only).
    """
    keys, geoms = [], []
    for tile, polys in merged.items():
        for idx, item in polys.items():
            ring = item['LAMB93']
            if len(ring) < 3:
                continue
            g = shapely.make_valid(shapely.Polygon(ring))
            if g.is_empty or g.area == 0:
                continue
            keys.append((tile, idx))
            geoms.append(g)
    if not geoms:
        return merged, 0
    geoms = np.asarray(geoms, dtype=object)
    tiles = np.asarray([k[0] for k in keys], dtype=object)

    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate='dwithin', distance=tol)
    keep = (left < right) & (tiles[left] != tiles[right])
    left, right = left[keep], right[keep]
    if not len(left):
        return merged, 0

    parent = np.arange(len(geoms))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(left, right):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for i in set(left) | set(right):
        groups.setdefault(find(i), []).append(i)

    out = {tile: dict(polys) for tile, polys in merged.items()}
    n_before = n_after = 0
    for members in groups.values():
        n_before += len(members)
        # close the seam: grow, union, shrink back
        union = shapely.union_all(shapely.buffer(geoms[members], tol)).buffer(-tol)
        main_tile = tiles[max(members, key=lambda i: geoms[i].area)]
        for i in members:
            del out[keys[i][0]][keys[i][1]]
        parts = [union] if union.geom_type == 'Polygon' else \
                [p for p in getattr(union, 'geoms', []) if p.geom_type == 'Polygon']
        for p in parts:
            if p.is_empty:
                continue
            out[main_tile]['x{}'.format(n_after)] = {'LAMB93': [list(c) for c in p.exterior.coords]}
            n_after += 1
    return out, n_before - n_after


# ---------------------------------------------------------------------------
# GeoJSON export
# ---------------------------------------------------------------------------

def convert_polygon_coordinates(merged_coordinates, epsg=2154):
    """Working CRS (epsg) → WGS84 for all polygons."""
    transformer = Transformer.from_crs(int(epsg), 4326, always_xy=True)
    converted   = {}
    for tile in merged_coordinates:
        converted[tile] = {}
        for inst, item in merged_coordinates[tile].items():
            coords_in  = np.array(item['LAMB93'])
            coords_out = np.empty(coords_in.shape)
            for i, c in enumerate(transformer.itransform(coords_in)):
                coords_out[i] = c
            converted[tile][inst] = coords_out
    return converted


def export_to_geojson(merged_coordinates, tag, directory, epsg=2154):
    """Exports merged polygon dict as arrays_{tag}.geojson (tag = '{dpt}_{year}'), in WGS 84."""
    converted = convert_polygon_coordinates(merged_coordinates, epsg)
    features  = []
    for tile in converted:
        for inst in converted[tile]:
            ring = [(c[0], c[1]) for c in converted[tile][inst]]
            if ring and ring[0] != ring[-1]:
                ring.append(ring[0])        # GeoJSON rings must be closed
            polygon = geojson.Polygon([ring])
            features.append(geojson.Feature(geometry=polygon,
                                            properties={'tile': tile}))
    fc = geojson.FeatureCollection(features)
    with open(os.path.join(directory, 'arrays_{}.geojson'.format(tag)), 'w') as f:
        geojson.dump(fc, f)
