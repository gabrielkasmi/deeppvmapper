# -*- coding: utf-8 -*-

"""
Tile-level geometry helpers.

Key functions:
  save_geotiff         — writes a patch as a geo-referenced GeoTIFF
  masks_to_coordinates — converts segmentation masks to polygons (working CRS)
  sort_polygons        — assigns polygons to their parent tile (STRtree-accelerated)

The pixel <-> working CRS conversions are the single definitions of
imagery.px_to_geo / imagery.geo_to_px.
"""

import os
import numpy as np
import cv2
from shapely.geometry import Polygon
from shapely.strtree import STRtree

import imagery

try:
    from osgeo import gdal, osr
except ImportError:
    import gdal
    import osr


# ---------------------------------------------------------------------------
# GeoTIFF I/O
# ---------------------------------------------------------------------------

def save_geotiff(R, G, B, xNN, yNN, patch_size, geotransform, filename, epsg):
    """
    Saves a patch as a GeoTIFF in the working CRS (epsg, the region's).

    R, G, B      : (patch_size, patch_size) uint8 arrays
    xNN, yNN     : pixel-space centre of the patch (float)
    patch_size   : int
    geotransform : GDAL geotransform of the parent tile
    filename     : output path
    """
    xs, ys = imagery.px_to_geo(geotransform,
                               [xNN - patch_size / 2, xNN + patch_size / 2],
                               [yNN - patch_size / 2, yNN + patch_size / 2])
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    res_x = (xmax - xmin) / float(patch_size)
    res_y = (ymax - ymin) / float(patch_size)

    geotrans = (xmin, res_x, 0, ymax, 0, -res_y)

    dst = gdal.GetDriverByName('GTiff').Create(
        filename, patch_size, patch_size, 3, gdal.GDT_Byte
    )
    dst.SetGeoTransform(geotrans)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(int(epsg))
    dst.SetProjection(srs.ExportToWkt())
    dst.GetRasterBand(1).WriteArray(R)
    dst.GetRasterBand(2).WriteArray(G)
    dst.GetRasterBand(3).WriteArray(B)
    dst.FlushCache()
    dst = None


# ---------------------------------------------------------------------------
# Segmentation mask → polygon coordinates
# ---------------------------------------------------------------------------

def masks_to_coordinates(outputs, img_names, img_dir):
    """
    Converts binary segmentation masks to polygon coordinates in the working CRS.

    outputs   : np.ndarray (N, H, W) binary masks
    img_names : list of N GeoTIFF filenames
    img_dir   : directory containing those GeoTIFFs

    Returns {img_name: {polygon_id: ndarray (K, 2), working CRS}}
    """
    polygons = {}
    _id = 0

    for i, name in enumerate(img_names):
        mask      = outputs[i]
        polygons[name] = {}

        gt = gdal.Open(os.path.join(img_dir, name)).GetGeoTransform()

        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            _id += 1
            pts = contour.squeeze(1).astype(float)
            pts[:, 0], pts[:, 1] = imagery.px_to_geo(gt, pts[:, 0], pts[:, 1])
            polygons[name][_id] = pts

    return polygons


def sort_polygons(polygons, index):
    """
    Assigns each detected polygon to its parent tile (the one whose footprint
    contains it). Uses an STRtree for fast spatial lookup instead of
    O(polygons x tiles).

    index : imagery.TileIndex (footprints and native grids of the tiles)

    Returns {tile_name: {polygon_id: {'LAMB93': [...], 'PX': [...]}}}
    ('LAMB93' historically: coordinates in the working CRS of the region;
    'PX': pixel coordinates in the native grid of the tile)
    """
    all_items = []   # (img_name, polygon_id, Polygon object, raw ndarray)
    for img in polygons:
        for pid, ann in polygons[img].items():
            if ann.shape[0] > 2:
                all_items.append((img, pid, Polygon(ann), ann))
    if not all_items:
        return {}

    poly_objects = [item[2] for item in all_items]
    tree = STRtree(poly_objects)

    def lamb_to_px(coord, gt):
        x, y = imagery.geo_to_px(gt, coord[0], coord[1])
        return int(x), int(y)

    raw_polygons = {}
    for tile, Tile in index.footprints().items():
        gt = index.grid(tile)[0]
        raw_polygons[tile] = {}
        for idx in tree.query(Tile):           # shapely 2.x returns indices
            cand = poly_objects[idx]
            if Tile.contains(cand):
                img, pid, cand, ann = all_items[idx]
                raw_polygons[tile][pid] = {
                    'LAMB93': ann.tolist(),
                    'PX':     [lamb_to_px(pt, gt) for pt in ann],
                }

    return {t: v for t, v in raw_polygons.items() if v}
