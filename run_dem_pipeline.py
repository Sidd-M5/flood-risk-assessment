"""
run_dem_pipeline.py

Runs the full Objective 1 (DEM/elevation) pipeline end to end:
  boundary -> clip -> reproject -> slope -> classify -> preview

Usage:
    python run_dem_pipeline.py

Run this from the Project/ root, or adjust the paths below.
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src", "preprocessing"))
sys.path.append(os.path.join(os.path.dirname(__file__), "src", "dem"))

from make_aoi_boundary import make_placeholder_boundary
from clip_raster import clip_raster
from reproject_raster import reproject_raster
from derive_slope import derive_slope
from classify_elevation import classify_elevation
from preview_dem import preview_dem
from export_web_layer import export_web_layer

RAW_DEM = "Data/DEM/DEM_LakhimpurDhemaji_COP30_raw.tif"
BOUNDARY = "Data/Boundary/LakhimpurDhemaji_boundary.shp"

CLIPPED = "Processed/DEM/elevation_clipped.tif"
REPROJECTED = "Processed/DEM/elevation_utm46n.tif"
SLOPE = "Processed/DEM/slope_degrees.tif"
RISK_CLASS = "Processed/DEM/elevation_risk_class.tif"
PREVIEW = "Processed/DEM/dem_preview.png"


def main():
    print("=" * 60)
    print("STEP 1 — AOI boundary")
    print("=" * 60)
    if not os.path.exists(BOUNDARY):
        make_placeholder_boundary(BOUNDARY)
    else:
        print(f"[run_dem_pipeline] Using existing boundary: {BOUNDARY}")

    print("\n" + "=" * 60)
    print("STEP 2 — Clip DEM to AOI")
    print("=" * 60)
    clip_raster(RAW_DEM, BOUNDARY, CLIPPED)

    print("\n" + "=" * 60)
    print("STEP 3 — Reproject to UTM 46N")
    print("=" * 60)
    reproject_raster(CLIPPED, REPROJECTED, "EPSG:32646")

    print("\n" + "=" * 60)
    print("STEP 4 — Derive slope")
    print("=" * 60)
    derive_slope(REPROJECTED, SLOPE)

    print("\n" + "=" * 60)
    print("STEP 5 — Classify elevation risk")
    print("=" * 60)
    classify_elevation(REPROJECTED, RISK_CLASS)

    print("\n" + "=" * 60)
    print("STEP 6 — Preview")
    print("=" * 60)
    preview_dem(REPROJECTED, SLOPE, RISK_CLASS, PREVIEW)

    print("\n" + "=" * 60)
    print("STEP 7 — Export web map layer")
    print("=" * 60)
    export_web_layer()

    print("\n" + "=" * 60)
    print("DONE — Objective 1 pipeline complete.")
    print("Open Frontend/index.html in a browser to view the prototype.")
    print("=" * 60)


if __name__ == "__main__":
    main()
