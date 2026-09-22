"""
derive_slope.py

Computes slope (in degrees) from a reprojected elevation raster, using a
gradient-based method that accounts for actual pixel size in meters.

Usage (CLI):
    python derive_slope.py --dem ../../Processed/DEM/elevation_utm46n.tif \
                            --out ../../Processed/DEM/slope_degrees.tif
"""

import argparse
import os
import numpy as np
import rasterio


def derive_slope(dem_path: str, out_path: str) -> str:
    with rasterio.open(dem_path) as src:
        elevation = src.read(1).astype("float64")
        nodata = src.nodata
        transform = src.transform
        meta = src.meta.copy()

        px_x = transform[0]
        px_y = -transform[4]

        if nodata is not None:
            elevation = np.where(elevation == nodata, np.nan, elevation)

        dy, dx = np.gradient(elevation, px_y, px_x)
        slope_rad = np.arctan(np.sqrt(dx ** 2 + dy ** 2))
        slope_deg = np.degrees(slope_rad)

        out_nodata = -9999.0
        slope_deg = np.where(np.isnan(slope_deg), out_nodata, slope_deg)

        meta.update({"dtype": "float32", "nodata": out_nodata})

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(slope_deg.astype("float32"), 1)

    valid = slope_deg[slope_deg != out_nodata]
    print(f"[derive_slope] Output: {out_path}")
    print(f"[derive_slope]   pixel size used: ({px_x:.2f}m, {px_y:.2f}m)")
    if valid.size:
        print(f"[derive_slope]   slope min={valid.min():.2f} max={valid.max():.2f} mean={valid.mean():.2f} degrees")
    else:
        print("[derive_slope] WARNING: no valid slope pixels computed.")

    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dem", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    derive_slope(args.dem, args.out)
