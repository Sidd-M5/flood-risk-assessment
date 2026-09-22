"""
reproject_raster.py

Generic function to reproject any raster to a target CRS (default: UTM 46N,
EPSG:32646, the project's standard analysis CRS). Reused for DEM, rainfall,
and any other raster -- not DEM-specific.

Usage (CLI):
    python reproject_raster.py --raster ../../Processed/DEM/elevation_clipped.tif \
                                --out ../../Processed/DEM/elevation_utm46n.tif \
                                --dst-crs EPSG:32646
"""

import argparse
import os
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling


def reproject_raster(raster_path: str, out_path: str, dst_crs: str = "EPSG:32646") -> str:
    with rasterio.open(raster_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        kwargs = src.meta.copy()
        kwargs.update({
            "crs": dst_crs,
            "transform": transform,
            "width": width,
            "height": height,
        })

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with rasterio.open(out_path, "w", **kwargs) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                )

    with rasterio.open(out_path) as check:
        px_x = check.transform[0]
        px_y = -check.transform[4]
        print(f"[reproject_raster] Reprojected to {dst_crs}")
        print(f"[reproject_raster]   shape={check.shape} pixel size=({px_x:.2f}m, {px_y:.2f}m)")

    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raster", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dst-crs", default="EPSG:32646")
    args = p.parse_args()
    reproject_raster(args.raster, args.out, args.dst_crs)
