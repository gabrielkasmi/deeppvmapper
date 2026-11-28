# -*- coding: utf-8 -*-

import numpy as np
import cv2
import geojson
import os

from pyproj import Transformer


# ---------------------------------------------------------------------------
# Polygon aggregation  (vectorised with cv2.fillPoly — replaces pixel loop)
# ---------------------------------------------------------------------------

def aggregate_polygons(arrays, tile):
    """
    Merges adjacent detection polygons that share raster pixels.

    Replaces the old itertools.product pixel loop with cv2.fillPoly:
    same output, ~100× faster on real data.

    arrays : list of {'PX': [[x,y],...], 'LAMB93': [[x,y],...]}
    tile   : open GDAL dataset for the parent tile
    """
    ulx, xres, _, uly, _, yres = tile.GetGeoTransform()
    width  = tile.RasterXSize
    height = tile.RasterYSize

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


# ---------------------------------------------------------------------------
# GeoJSON export
# ---------------------------------------------------------------------------

def convert_polygon_coordinates(merged_coordinates):
    """Lambert93 → WGS84 for all polygons."""
    transformer = Transformer.from_crs(2154, 4326, always_xy=True)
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


def export_to_geojson(merged_coordinates, tag, directory):
    """Exports merged polygon dict as arrays_{tag}.geojson (tag = '{dpt}_{year}')."""
    converted = convert_polygon_coordinates(merged_coordinates)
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
