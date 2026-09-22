"""Run Objective 2: CHIRPS monsoon rainfall processing and web-layer export."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.extend([str(ROOT / "src" / "preprocessing"), str(ROOT / "src" / "rainfall")])
from clip_raster import clip_raster
from reproject_raster import reproject_raster
from process_rainfall import align_to_reference, sum_rasters, mean_rasters
from classify_risk import classify_quantiles
from export_web_class import export_web_class

YEARS, MONTHS = (2019, 2022, 2024), (6, 7, 8, 9)
BOUNDARY = ROOT / "Data/Boundary/LakhimpurDhemaji_boundary.shp"
REFERENCE = ROOT / "Processed/DEM/elevation_utm46n.tif"
OUT = ROOT / "Processed/Rainfall"


def main():
    if not REFERENCE.exists():
        raise FileNotFoundError("Run run_dem_pipeline.py first; its UTM DEM is the analysis grid.")
    annual = []
    for year in YEARS:
        months = []
        for month in MONTHS:
            raw = ROOT / f"Data/Rainfall/{year}/Rainfall_Global_{year}{month:02d}.tif"
            clipped = OUT / "monthly_clipped" / f"rainfall_{year}{month:02d}_clipped.tif"
            utm = OUT / "monthly_utm46n" / f"rainfall_{year}{month:02d}_utm46n.tif"
            aligned = OUT / "monthly_aligned" / f"rainfall_{year}{month:02d}_aligned.tif"
            if not raw.exists():
                raise FileNotFoundError(f"Missing required monsoon raster: {raw}")
            clip_raster(str(raw), str(BOUNDARY), str(clipped))
            reproject_raster(str(clipped), str(utm))
            align_to_reference(str(utm), str(REFERENCE), str(aligned))
            months.append(str(aligned))
        total = OUT / f"rainfall_total_{year}.tif"
        sum_rasters(months, str(total))
        annual.append(str(total))
    representative = OUT / "rainfall_monsoon_mean.tif"
    classified = OUT / "rainfall_risk_class.tif"
    mean_rasters(annual, str(representative))
    classify_quantiles(str(representative), str(classified), higher_values_higher_risk=True)
    export_web_class(str(classified), str(ROOT / "frontend/public/layers/rainfall_risk.png"),
                     str(ROOT / "frontend/public/layers/rainfall_risk_bounds.json"))
    print("DONE — Objective 2 rainfall outputs are ready.")


if __name__ == "__main__":
    main()
