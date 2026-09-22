"""Write a classified raster as a transparent Leaflet PNG and WGS84 bounds."""

from __future__ import annotations

import json
import os
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import calculate_default_transform, reproject, Resampling

CLASS_COLORS = {
    1: (27, 122, 107, 210), 2: (140, 179, 105, 210), 3: (233, 196, 106, 210),
    4: (201, 122, 46, 210), 5: (166, 58, 46, 210),
}


def export_web_class(input_path: str, png_path: str, bounds_path: str) -> str:
    with rasterio.open(input_path) as src:
        if src.crs.to_string() == "EPSG:4326":
            classes, transform, width, height = src.read(1), src.transform, src.width, src.height
        else:
            transform, width, height = calculate_default_transform(
                src.crs, "EPSG:4326", src.width, src.height, *src.bounds
            )
            classes = np.zeros((height, width), dtype="uint8")
            reproject(
                source=src.read(1), destination=classes, src_transform=src.transform, src_crs=src.crs,
                src_nodata=src.nodata, dst_transform=transform, dst_crs="EPSG:4326", dst_nodata=0,
                resampling=Resampling.nearest,
            )
        rgba = np.zeros((height, width, 4), dtype="uint8")
        for value, color in CLASS_COLORS.items():
            rgba[classes == value] = color
        west, south, east, north = rasterio.transform.array_bounds(height, width, transform)

    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(png_path)
    with open(bounds_path, "w", encoding="utf-8") as file:
        json.dump({"south": south, "west": west, "north": north, "east": east}, file, indent=2)
    print(f"[export_web_class] Wrote {png_path}")
    return png_path
