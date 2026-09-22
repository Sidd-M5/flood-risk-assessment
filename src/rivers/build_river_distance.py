"""Clip HydroRIVERS and calculate a DEM-grid nearest-river-distance raster."""

from __future__ import annotations

import os
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt


def build_river_distance(rivers_path: str, boundary_path: str, reference_path: str,
                         clipped_path: str, distance_path: str) -> str:
    boundary = gpd.read_file(boundary_path)
    # pyogrio requires a plain tuple rather than GeoPandas' NumPy bounds array.
    bbox = tuple(float(value) for value in boundary.to_crs("EPSG:4326").total_bounds)
    rivers = gpd.read_file(rivers_path, bbox=bbox)
    if rivers.crs != boundary.crs:
        boundary = boundary.to_crs(rivers.crs)
    clipped = gpd.clip(rivers, boundary)
    if clipped.empty:
        raise ValueError("No HydroRIVERS features intersect the study-area boundary.")
    os.makedirs(os.path.dirname(clipped_path), exist_ok=True)
    clipped.to_file(clipped_path)

    with rasterio.open(reference_path) as reference:
        projected = clipped.to_crs(reference.crs)
        river_pixels = rasterize(
            ((geometry, 1) for geometry in projected.geometry if geometry is not None),
            out_shape=(reference.height, reference.width), transform=reference.transform,
            fill=0, all_touched=True, dtype="uint8",
        )
        valid = reference.read(1) != reference.nodata
        if not river_pixels.any():
            raise ValueError("River rasterisation produced no pixels; verify CRSs and reference grid.")
        pixel_size = (abs(reference.transform.a), abs(reference.transform.e))
        distance = distance_transform_edt(river_pixels == 0, sampling=pixel_size).astype("float32")
        distance[~valid] = -9999.0
        meta = reference.meta.copy()
        meta.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw")

    with rasterio.open(distance_path, "w", **meta) as dst:
        dst.write(distance, 1)
    print(f"[build_river_distance] {len(clipped)} river segments; wrote {distance_path}")
    return distance_path
