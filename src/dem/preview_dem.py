"""
preview_dem.py

Quick visual sanity check: elevation, slope, and elevation risk class
side by side, saved as one PNG. Use this instead of opening QGIS just to
eyeball whether a step worked.

Usage (CLI):
    python preview_dem.py --elevation ../../Processed/DEM/elevation_utm46n.tif \
                           --slope ../../Processed/DEM/slope_degrees.tif \
                           --risk ../../Processed/DEM/elevation_risk_class.tif \
                           --out ../../Processed/DEM/dem_preview.png
"""

import argparse
import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt


def _load(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype("float64")
        nodata = src.nodata
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        return data


def preview_dem(elevation_path: str, slope_path: str, risk_path: str, out_path: str) -> str:
    elevation = _load(elevation_path)
    slope = _load(slope_path)
    risk = _load(risk_path)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    im0 = axes[0].imshow(elevation, cmap="terrain")
    axes[0].set_title("Elevation (m)")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(slope, cmap="YlOrBr")
    axes[1].set_title("Slope (degrees)")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(risk, cmap="RdYlGn_r", vmin=1, vmax=5)
    axes[2].set_title("Elevation risk class (1=Very Low, 5=Very High)")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, ticks=[1, 2, 3, 4, 5])

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[preview_dem] Saved preview to {out_path}")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--elevation", required=True)
    p.add_argument("--slope", required=True)
    p.add_argument("--risk", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    preview_dem(args.elevation, args.slope, args.risk, args.out)
