"""
classify_elevation.py

Classifies the elevation raster into 5 flood-susceptibility classes using
quantile breaks over the AOI's actual elevation distribution.
Lower elevation -> higher flood risk score (5 = highest risk / lowest land).

This is the layer that later feeds directly into MCDA weighted overlay
(Objective 4) alongside the rainfall and river-proximity risk layers.

Usage (CLI):
    python classify_elevation.py --dem ../../Processed/DEM/elevation_utm46n.tif \
                                  --out ../../Processed/DEM/elevation_risk_class.tif
"""

import argparse
import os
import numpy as np
import rasterio

CLASS_LABELS = {1: "Very Low risk", 2: "Low risk", 3: "Moderate risk", 4: "High risk", 5: "Very High risk"}


def classify_elevation(dem_path: str, out_path: str, n_classes: int = 5) -> str:
    with rasterio.open(dem_path) as src:
        elevation = src.read(1).astype("float64")
        nodata = src.nodata
        meta = src.meta.copy()

        valid_mask = elevation != nodata if nodata is not None else np.ones_like(elevation, dtype=bool)
        valid_values = elevation[valid_mask]

        # Quantile breakpoints across the AOI's actual elevation distribution
        quantiles = np.linspace(0, 1, n_classes + 1)
        breaks = np.quantile(valid_values, quantiles)

        # Lower elevation = higher risk score, so classes are assigned in
        # REVERSE order relative to elevation (lowest elevation bin -> class 5)
        risk_class = np.zeros_like(elevation, dtype="uint8")
        for i in range(n_classes):
            lo, hi = breaks[i], breaks[i + 1]
            in_bin = (elevation >= lo) & (elevation <= hi) & valid_mask
            risk_class[in_bin] = n_classes - i  # reverse: lowest elevation bin gets highest class number

        out_nodata = 0
        risk_class[~valid_mask] = out_nodata

        meta.update({"dtype": "uint8", "nodata": out_nodata})

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(risk_class, 1)

    print(f"[classify_elevation] Output: {out_path}")
    print(f"[classify_elevation]   elevation breaks (m): {[round(b, 1) for b in breaks]}")
    for cls in range(1, n_classes + 1):
        count = int((risk_class == cls).sum())
        print(f"[classify_elevation]   class {cls} ({CLASS_LABELS[cls]}): {count} pixels")

    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dem", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-classes", type=int, default=5)
    args = p.parse_args()
    classify_elevation(args.dem, args.out, args.n_classes)
