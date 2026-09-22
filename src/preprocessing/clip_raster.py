"""
clip_raster.py

Generic function to clip any raster to a vector boundary. Reused for DEM,
rainfall, and (later) any other raster dataset -- not DEM-specific.

Usage (CLI):
    python clip_raster.py --raster ../../Data/DEM/DEM_LakhimpurDhemaji_COP30_raw.tif \
                           --boundary ../../Data/Boundary/LakhimpurDhemaji_boundary.shp \
                           --out ../../Processed/DEM/elevation_clipped.tif
"""

import argparse
import os
import rasterio
from rasterio.mask import mask
import geopandas as gpd


def clip_raster(raster_path: str, boundary_path: str, out_path: str) -> str:
    boundary = gpd.read_file(boundary_path)

    with rasterio.open(raster_path) as src:
        # Reproject boundary to match raster CRS if needed
        if boundary.crs != src.crs:
            boundary = boundary.to_crs(src.crs)

        geoms = [feat["geometry"] for feat in boundary.__geo_interface__["features"]]

        print(f"[clip_raster] Input raster: {raster_path}")
        print(f"[clip_raster]   shape={src.shape} bounds={src.bounds} crs={src.crs}")

        # IMPORTANT: many downloaded DEMs (e.g. via OpenTopography) have no
        # nodata tag set at all. If we don't pass an explicit nodata value,
        # rasterio.mask() silently fills everything outside the real
        # district polygon (but inside the crop bbox) with 0 -- and those
        # zeros then get treated as "valid low elevation" downstream,
        # collapsing the classification (see project notes). Always use an
        # explicit sentinel nodata value, regardless of what the source has.
        fill_value = src.nodata if src.nodata is not None else -9999.0

        out_image, out_transform = mask(src, geoms, crop=True, nodata=fill_value, filled=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform,
            "nodata": fill_value,
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(out_image)

    with rasterio.open(out_path) as check:
        print(f"[clip_raster] Output raster: {out_path}")
        print(f"[clip_raster]   shape={check.shape} bounds={check.bounds} nodata={check.nodata}")
        data = check.read(1)
        nodata = check.nodata
        valid = data[data != nodata] if nodata is not None else data
        if valid.size == 0:
            print("[clip_raster] WARNING: clipped raster is entirely nodata! Check CRS/overlap.")
        else:
            print(f"[clip_raster]   valid pixel count={valid.size}, min={valid.min():.2f}, max={valid.max():.2f}")

    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raster", required=True)
    p.add_argument("--boundary", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    clip_raster(args.raster, args.boundary, args.out)