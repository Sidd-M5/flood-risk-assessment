"""
export_web_layer.py

Converts the elevation risk classification into a transparent PNG overlay
+ bounds JSON that a Leaflet web map can display directly on top of a real
basemap. Uses the WGS84-CRS clipped raster (not the UTM-reprojected one),
since Leaflet needs plain lat/lon bounds.

Usage:
    python export_web_layer.py
"""

import numpy as np
import rasterio
import json
import os
from PIL import Image

CLIPPED = "Processed/DEM/elevation_clipped.tif"
OUT_PNG = "Frontend/public/layers/elevation_risk.png"
OUT_BOUNDS = "Frontend/public/layers/elevation_risk_bounds.json"

# 5-class risk colors: green (low risk) -> red (high risk), matches project palette
CLASS_COLORS = {
    1: (27, 122, 107, 210),    # very low risk - teal/green
    2: (140, 179, 105, 210),   # low risk
    3: (233, 196, 106, 210),   # moderate risk
    4: (201, 122, 46, 210),    # high risk
    5: (166, 58, 46, 210),     # very high risk
}


def export_web_layer():
    with rasterio.open(CLIPPED) as src:
        elevation = src.read(1).astype("float64")
        nodata = src.nodata
        bounds = src.bounds

        if nodata is None:
            raise ValueError(
                "[export_web_layer] Clipped raster has no nodata value set. "
                "Re-run clip_raster.py with the updated version before continuing -- "
                "otherwise areas outside the district will be miscolored."
            )

        valid_mask = elevation != nodata
        valid_values = elevation[valid_mask]
        print(f"[export_web_layer] Valid pixels: {valid_values.size} / {elevation.size}")
        print(f"[export_web_layer] Elevation range in AOI: {valid_values.min():.1f}m to {valid_values.max():.1f}m")

        quantiles = np.linspace(0, 1, 6)
        breaks = np.quantile(valid_values, quantiles)

        rgba = np.zeros((elevation.shape[0], elevation.shape[1], 4), dtype="uint8")
        for i in range(5):
            lo, hi = breaks[i], breaks[i + 1]
            in_bin = (elevation >= lo) & (elevation <= hi) & valid_mask
            cls = 5 - i  # lowest elevation bin -> class 5 (highest risk)
            rgba[in_bin] = CLASS_COLORS[cls]

        os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
        Image.fromarray(rgba, "RGBA").save(OUT_PNG)

        bounds_data = {
            "south": bounds.bottom, "west": bounds.left,
            "north": bounds.top, "east": bounds.right,
        }
        with open(OUT_BOUNDS, "w") as f:
            json.dump(bounds_data, f, indent=2)

        print(f"[export_web_layer] Wrote {OUT_PNG} ({rgba.shape[1]}x{rgba.shape[0]})")
        print(f"[export_web_layer] Bounds: {bounds_data}")


if __name__ == "__main__":
    export_web_layer()