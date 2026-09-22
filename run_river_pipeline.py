"""Run Objective 3: HydroRIVERS clipping, distance calculation, and web export."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.extend([str(ROOT / "src" / "preprocessing"), str(ROOT / "src" / "rivers")])
from build_river_distance import build_river_distance
from classify_risk import classify_quantiles
from export_web_class import export_web_class


def main():
    reference = ROOT / "Processed/DEM/elevation_utm46n.tif"
    if not reference.exists():
        raise FileNotFoundError("Run run_dem_pipeline.py first; its UTM DEM is the analysis grid.")
    output = ROOT / "Processed/Rivers"
    distance = output / "distance_to_river_m.tif"
    classified = output / "river_proximity_risk_class.tif"
    build_river_distance(
        str(ROOT / "Data/Rivers/HydroRIVERS_v10_as_shp/HydroRIVERS_v10_as.shp"),
        str(ROOT / "Data/Boundary/LakhimpurDhemaji_boundary.shp"), str(reference),
        str(output / "rivers_lakhimpur_dhemaji.shp"), str(distance),
    )
    classify_quantiles(str(distance), str(classified), higher_values_higher_risk=False)
    export_web_class(str(classified), str(ROOT / "frontend/public/layers/river_proximity_risk.png"),
                     str(ROOT / "frontend/public/layers/river_proximity_risk_bounds.json"))
    print("DONE — Objective 3 river-proximity outputs are ready.")


if __name__ == "__main__":
    main()
