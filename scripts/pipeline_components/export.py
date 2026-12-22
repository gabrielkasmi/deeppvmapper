# -*- coding: utf-8 -*-

"""
EXPORT

Writes the final outputs:
  - characteristics_{tag}.csv            one row per installation
  - arrays_characteristics_{tag}.geojson same rows and columns, with polygons

The column list (COLUMNS) defines the output schema. Working columns used
during the pipeline (e.g. split_category) are left out.
"""

import os

import geojson
import numpy as np
import pandas as pd
from shapely.geometry import mapping


COLUMNS = ['installation_id', 'polygon_id', 'part', 'n_parts',
           'surface', 'tilt', 'azimuth', 'kWp', 'lat', 'lon', 'tile_name',
           'tilt_method', 'azimuth_method', 'lidar_status', 'correl_status', 'lidar_date',
           'on_building', 'on_parking', 'is_carport', 'in_solar_farm', 'review']


def export(df, output_tag, outputs_dir, is_carport):
    """
    Write the characteristics CSV and GeoJSON.

    df         : GeoDataFrame of the installations (working CRS)
    output_tag : '{zone}_{year}' suffix of the output files
    outputs_dir: directory of the outputs
    is_carport : Series of the is_carport flag (on a car park, off buildings)
    """
    df = df.sort_values('installation_id').copy()
    df['is_carport'] = is_carport
    pd.DataFrame(df[COLUMNS]).to_csv(
        os.path.join(outputs_dir, 'characteristics_{}.csv'.format(output_tag)), index=False)

    def val(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return None
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(v)
        return str(v)

    features = []
    wgs = df.to_crs(4326).geometry.values
    for geom, row in zip(wgs, df[COLUMNS].itertuples(index=False)):
        features.append({
            'type'      : 'Feature',
            'geometry'  : mapping(geom),        # shapely rings are closed
            'properties': {c: val(v) for c, v in zip(COLUMNS, row)},
        })
    path = os.path.join(outputs_dir, 'arrays_characteristics_{}.geojson'.format(output_tag))
    with open(path, 'w') as f:
        geojson.dump(geojson.FeatureCollection(features), f)
    print('Exported {} installations.'.format(len(df)))
