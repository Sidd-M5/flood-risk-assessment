"""Rainfall processing utilities for CHIRPS monthly GeoTIFFs."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject


def align_to_reference(source_path: str, reference_path: str, out_path: str) -> str:
    """Resample a raster onto an exact reference grid, preserving its nodata mask."""
    with rasterio.open(source_path) as src, rasterio.open(reference_path) as ref:
        src_data = src.read(1).astype("float32")
        src_nodata = src.nodata if src.nodata is not None else -9999.0
        destination = np.full((ref.height, ref.width), -9999.0, dtype="float32")

        reproject(
            source=src_data,
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src_nodata,
            dst_transform=ref.transform,
            dst_crs=ref.crs,
            dst_nodata=-9999.0,
            resampling=Resampling.bilinear,
        )
        # The AOI mask from the DEM prevents values appearing in the rectangular
        # bounding box outside the real district polygons.
        ref_mask = ref.read(1) != ref.nodata
        destination[~ref_mask] = -9999.0
        meta = ref.meta.copy()
        meta.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(destination, 1)
    return out_path


def sum_rasters(raster_paths: list[str], out_path: str) -> str:
    """Sum same-grid monthly rainfall rasters while retaining explicit nodata."""
    if not raster_paths:
        raise ValueError("No monthly rainfall rasters were supplied.")
    with rasterio.open(raster_paths[0]) as first:
        total = np.zeros((first.height, first.width), dtype="float64")
        valid = np.ones(total.shape, dtype=bool)
        meta = first.meta.copy()
        for path in raster_paths:
            with rasterio.open(path) as src:
                if (src.width, src.height, src.transform, src.crs) != (
                    first.width, first.height, first.transform, first.crs
                ):
                    raise ValueError(f"Grid mismatch: {path}")
                values = src.read(1).astype("float64")
                nodata = src.nodata
                monthly_valid = values != nodata if nodata is not None else np.isfinite(values)
                valid &= monthly_valid
                total[monthly_valid] += values[monthly_valid]

        total[~valid] = -9999.0
        meta.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(total.astype("float32"), 1)
    return out_path


def mean_rasters(raster_paths: list[str], out_path: str) -> str:
    """Average same-grid annual totals; pixels absent in any year remain nodata."""
    if not raster_paths:
        raise ValueError("No annual rainfall rasters were supplied.")
    with rasterio.open(raster_paths[0]) as first:
        stacked = []
        meta = first.meta.copy()
        for path in raster_paths:
            with rasterio.open(path) as src:
                values = src.read(1).astype("float64")
                nodata = src.nodata
                values[(values == nodata) if nodata is not None else ~np.isfinite(values)] = np.nan
                stacked.append(values)
        average = np.nanmean(np.stack(stacked), axis=0)
        average[np.isnan(average)] = -9999.0
        meta.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(average.astype("float32"), 1)
    return out_path

