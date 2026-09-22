"""
make_aoi_boundary.py

Creates the Area of Interest (AOI) boundary used to clip every dataset
(DEM, rainfall, rivers, historical floods) to Lakhimpur + Dhemaji.

IMPORTANT: This currently builds a PLACEHOLDER rectangular boundary from
the approximate bounding box we used to download the DEM. It is NOT the
real district boundary. Replace Data/Boundary/LakhimpurDhemaji_boundary.shp
with an official district polygon (e.g. from GADM: gadm.org -> India ->
Assam -> level-2 districts, filtered to Lakhimpur and Dhemaji) as soon as
you have one, then re-run the clipping step (clip_raster.py) on all
datasets -- the placeholder bbox is intentionally larger/coarser than the
real district shape.

Usage:
    python make_aoi_boundary.py
"""

import geopandas as gpd
from shapely.geometry import box
import os

# Approximate bounding box used for the original DEM/rainfall/river downloads
NORTH, SOUTH, WEST, EAST = 27.9, 26.9, 93.6, 95.3

OUT_PATH = "Data/Boundary/LakhimpurDhemaji_boundary.shp"


def make_placeholder_boundary(out_path: str = OUT_PATH) -> gpd.GeoDataFrame:
    geom = box(WEST, SOUTH, EAST, NORTH)  # shapely box(minx, miny, maxx, maxy)
    gdf = gpd.GeoDataFrame(
        {"name": ["Lakhimpur_Dhemaji_placeholder"]},
        geometry=[geom],
        crs="EPSG:4326",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gdf.to_file(out_path)
    print(f"[make_aoi_boundary] Placeholder boundary written to {out_path}")
    print(f"[make_aoi_boundary] Bounds: N={NORTH} S={SOUTH} W={WEST} E={EAST}")
    print("[make_aoi_boundary] WARNING: this is a rectangle, not the real district shape.")
    return gdf


if __name__ == "__main__":
    make_placeholder_boundary()
