# -*- coding: utf-8 -*-

"""
AGGREGATION — orchestration

Takes arrays_{zone}_{year}.geojson produced by segmentation (detections
merged within and across tiles), characterizes every polygon, post-processes
the installations and writes the outputs:

  - characteristics_{zone}_{year}.csv            one row per installation
  - arrays_characteristics_{zone}_{year}.geojson same rows and columns, with
                                                  their polygons

The actual work is delegated to specialized modules:
  - characterization.py  — tilt, azimuth, surface, kWp (LiDAR -> Correl -> imputation)
  - postprocessing.py    — kWp window, solar farm / building / car park filters, carport merge
  - export.py            — CSV + GeoJSON writing

One row = one installation = one continuous set of modules lying on one roof
plane. A polygon covering several roof planes is split by the surface model
(each plane becomes its own row, own installation_id, own geometry; polygon_id,
part and n_parts link the planes of a polygon).
"""

import os
import sys

sys.path.append('../src')

import geojson
import geopandas as gpd
from shapely.geometry import shape

import buildings  # noqa: F401  (re-exported for tests)
from region import load_region
from timing import TIMINGS

from characterization import NO_SERVICE, Characterizer, _polygonal  # noqa: F401
from export import COLUMNS, export  # noqa: F401
from postprocessing import PostProcessor


class Aggregation:
    """
    Orchestrates the aggregation pipeline.

    Steps:
      1. initialize     — load arrays GeoJSON
      2. characterize   — surface models -> imputation; surface, kWp
      3. postprocess    — kWp window, solar farms, buildings / car parks
      4. export         — characteristics CSV + GeoJSON (same columns)
    """

    def __init__(self, configuration, dpt):
        self.temp_dir      = configuration.get('temp_dir')
        self.outputs_dir   = configuration.get('outputs_dir')
        self.dpt           = dpt
        self.output_tag    = configuration.get('output_tag') or dpt   # '{zone}_{year}'

        # what is country-specific (CRS, surface models, reference layers)
        # comes from the region profile (regions/{name}.yml, default 'fr')
        self.region        = load_region(configuration)
        self.crs           = self.region.crs

        self.characterizer  = Characterizer(configuration, self.region)
        self.postprocessor  = PostProcessor(configuration, self.region, self.characterizer)

    # ------------------------------------------------------------------

    def initialize(self):
        """arrays_{zone}_{year}.geojson as a GeoDataFrame in the working CRS (index = polygon_id)."""
        print('Loading data for zone {}...'.format(self.dpt))
        with open(os.path.join(self.outputs_dir, 'arrays_{}.geojson'.format(self.output_tag))) as f:
            arrays = geojson.load(f)
        geoms, tiles = [], []
        for feat in arrays['features']:
            ring = feat['geometry']['coordinates'][0]
            geoms.append(_polygonal(shape(feat['geometry'])) if len(ring) >= 3 else None)
            tiles.append(feat['properties'].get('tile', ''))
        gdf = gpd.GeoDataFrame({'tile_name': tiles}, geometry=geoms, crs=4326)
        gdf = gdf[gdf.geometry.notna()].to_crs(self.crs)
        # reprojection can (rarely) invalidate a ring again
        gdf['geometry'] = [_polygonal(g) for g in gdf.geometry]
        gdf = gdf[gdf.geometry.notna()].reset_index(drop=True)
        gdf.index.name = 'polygon_id'
        return gdf

    # ------------------------------------------------------------------

    def run(self):
        with TIMINGS.stage('aggregation/initialize'):
            gdf = self.initialize()
        df, context = self.characterizer.characterize(gdf)
        df = self.postprocessor.postprocess(df, context)
        with TIMINGS.stage('aggregation/export'):
            is_carport = self.postprocessor._is_carport(df)
            export(df, self.output_tag, self.outputs_dir, is_carport)
