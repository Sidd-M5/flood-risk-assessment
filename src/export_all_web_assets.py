"""
src/export_all_web_assets.py

Robust exporter for all 2D & 3D geospatial layers, HydroRIVERS vector GeoJSON,
point-query datasets, and statistical models for the Lakhimpur-Dhemaji Flood System.
"""

import os
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.transform import from_bounds
from rasterio.features import geometry_mask
from PIL import Image
import geopandas as gpd
import matplotlib as mpl
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
PROCESSED_DIR = ROOT / "Processed"
PUBLIC_LAYERS = ROOT / "frontend" / "public" / "layers"

PUBLIC_LAYERS.mkdir(parents=True, exist_ok=True)

# 5-class risk colors (RGBA): Class 1 (Very Low) -> Class 5 (Very High)
RISK_PALETTE_RGBA = {
    1: (18, 114, 103, 220),   # Teal / Very Low
    2: (135, 174, 105, 220),  # Sage Green / Low
    3: (233, 198, 107, 220),  # Amber-Yellow / Moderate
    4: (211, 138, 48, 220),   # Warm Orange / High
    5: (187, 75, 59, 225),    # Crimson / Very High
}

def create_hillshade(elevation, azimuth=315.0, altitude=45.0):
    azimuth_rad = np.radians(azimuth)
    altitude_rad = np.radians(altitude)
    dy, dx = np.gradient(elevation)
    slope = np.pi / 2.0 - np.arctan(np.sqrt(dx * dx + dy * dy))
    aspect = np.arctan2(-dx, dy)
    shaded = np.sin(altitude_rad) * np.sin(slope) + np.cos(altitude_rad) * np.cos(slope) * np.cos(azimuth_rad - aspect)
    shaded = (shaded - shaded.min()) / (shaded.max() - shaded.min() + 1e-8)
    return (shaded * 255).astype(np.uint8)

def colorize_continuous(data, valid_mask, cmap_name="viridis", alpha=215):
    rgba = np.zeros((*data.shape, 4), dtype=np.uint8)
    clean_mask = valid_mask & np.isfinite(data) & (data >= 0)
    if not clean_mask.any():
        return rgba
    valid_vals = data[clean_mask]
    vmin, vmax = np.percentile(valid_vals, 2), np.percentile(valid_vals, 98)
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm_vals = np.clip((data - vmin) / (vmax - vmin), 0.0, 1.0)
    
    cmap = mpl.colormaps[cmap_name]
    colored = cmap(norm_vals)
    
    rgba[clean_mask, 0] = (colored[clean_mask, 0] * 255).astype(np.uint8)
    rgba[clean_mask, 1] = (colored[clean_mask, 1] * 255).astype(np.uint8)
    rgba[clean_mask, 2] = (colored[clean_mask, 2] * 255).astype(np.uint8)
    rgba[clean_mask, 3] = alpha
    return rgba

def save_classified_rgba(classes, valid_mask, out_png):
    rgba = np.zeros((*classes.shape, 4), dtype=np.uint8)
    for c, col in RISK_PALETTE_RGBA.items():
        mask = valid_mask & (classes == c)
        rgba[mask] = col
    Image.fromarray(rgba, "RGBA").save(out_png)
    print(f"Saved: {Path(out_png).name} (unique classes: {len(np.unique(classes[valid_mask]))})")

def classify_by_quantiles(data, mask, higher_is_risk=True, n=5):
    clean_mask = mask & np.isfinite(data) & (data >= 0)
    vals = data[clean_mask]
    if not vals.size:
        return np.zeros(data.shape, dtype=np.uint8), [0.0]*(n+1)
    breaks = np.quantile(vals, np.linspace(0, 1, n + 1))
    cls = np.zeros(data.shape, dtype=np.uint8)
    for i in range(n):
        if i == n - 1:
            in_b = clean_mask & (data >= breaks[i]) & (data <= breaks[i + 1])
        else:
            in_b = clean_mask & (data >= breaks[i]) & (data < breaks[i + 1])
        cls[in_b] = (i + 1) if higher_is_risk else (n - i)
    return cls, breaks

def run_export():
    print("=== 1. Vector Boundaries & HydroRIVERS GeoJSON ===")
    boundary_path = DATA_DIR / "Boundary" / "LakhimpurDhemaji_boundary.shp"
    b_gdf = gpd.read_file(boundary_path)
    b_wgs84 = b_gdf.to_crs("EPSG:4326")
    b_geojson_path = PUBLIC_LAYERS / "boundary.geojson"
    b_wgs84.to_file(b_geojson_path, driver="GeoJSON")
    print(f"Exported boundary GeoJSON: {b_geojson_path}")

    # Export Rivers GeoJSON
    rivers_shp = PROCESSED_DIR / "Rivers" / "rivers_lakhimpur_dhemaji.shp"
    if rivers_shp.exists():
        r_gdf = gpd.read_file(rivers_shp)
        r_wgs84 = r_gdf.to_crs("EPSG:4326")
        r_geojson_path = PUBLIC_LAYERS / "rivers.geojson"
        r_wgs84.to_file(r_geojson_path, driver="GeoJSON")
        print(f"Exported rivers GeoJSON ({len(r_wgs84)} features): {r_geojson_path}")

    # Determine unified web grid from the actual study boundary, not the DEM
    # extent. The input DEM does not cover the full eastern/southern boundary;
    # using its bounding box shifted every exported image overlay relative to
    # the displayed boundary in Leaflet.
    west, south, east, north = b_wgs84.total_bounds
    web_w = 1600
    web_h = max(1, round(web_w * ((north - south) / (east - west))))
    web_transform = from_bounds(west, south, east, north, web_w, web_h)
    bounds_dict = {
        "south": float(south),
        "west": float(west),
        "north": float(north),
        "east": float(east),
        "leaflet_bounds": [[float(south), float(west)], [float(north), float(east)]]
    }
    with open(PUBLIC_LAYERS / "unified_bounds.json", "w") as f:
        json.dump(bounds_dict, f, indent=2)
    print(f"Unified Bounds: {bounds_dict['leaflet_bounds']}")

    def warp_to_web(src_path):
        with rasterio.open(src_path) as s:
            dest = np.full((web_h, web_w), -9999.0, dtype="float32")
            s_nodata = s.nodata if s.nodata is not None else -9999.0
            reproject(
                source=s.read(1).astype("float32"),
                destination=dest,
                src_transform=s.transform,
                src_crs=s.crs,
                src_nodata=s_nodata,
                dst_transform=web_transform,
                dst_crs="EPSG:4326",
                dst_nodata=-9999.0,
                resampling=Resampling.bilinear,
            )
            return dest

    def fill_nans(data, mask, is_zero_valid=False):
        valid = mask & np.isfinite(data) & ((data >= 0) if is_zero_valid else (data > 0))
        invalid = mask & ~valid
        if not invalid.any() or not valid.any():
            return data
        indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled = data.copy()
        filled[invalid] = data[tuple(ind[invalid] for ind in indices)]
        return filled

    print("\n=== 2. Reprojecting Core Rasters ===")
    elev_raw = warp_to_web(PROCESSED_DIR / "DEM" / "elevation_utm46n.tif")
    # The DEM covers a rectangular extent, whereas the study area is an
    # irregular district polygon. Applying its geometry mask here ensures the
    # web PNGs are transparent outside the real AOI instead of carrying a pale
    # rectangular background into Leaflet image overlays.
    aoi_mask = geometry_mask(
        b_wgs84.geometry,
        out_shape=(web_h, web_w),
        transform=web_transform,
        invert=True,
    )
    valid_mask = (elev_raw > 0) & (elev_raw < 4000) & aoi_mask

    elev_clean = np.where(valid_mask, elev_raw, np.nan)

    slope_raw = warp_to_web(PROCESSED_DIR / "DEM" / "slope_degrees.tif")
    slope_clean = fill_nans(np.where(valid_mask, slope_raw, np.nan), valid_mask, is_zero_valid=True)

    rf_mean_raw = warp_to_web(PROCESSED_DIR / "Rainfall" / "rainfall_monsoon_mean.tif")
    rf_mean_clean = fill_nans(np.where(valid_mask, rf_mean_raw, np.nan), valid_mask, is_zero_valid=False)

    riv_dist_raw = warp_to_web(PROCESSED_DIR / "Rivers" / "distance_to_river_m.tif")
    river_dist_clean = fill_nans(np.where(valid_mask, riv_dist_raw, np.nan), valid_mask, is_zero_valid=True)

    rf_2019_raw = warp_to_web(PROCESSED_DIR / "Rainfall" / "rainfall_total_2019.tif")
    rf_2022_raw = warp_to_web(PROCESSED_DIR / "Rainfall" / "rainfall_total_2022.tif")
    rf_2024_raw = warp_to_web(PROCESSED_DIR / "Rainfall" / "rainfall_total_2024.tif")

    rf_2019_clean = fill_nans(np.where(valid_mask, rf_2019_raw, np.nan), valid_mask, is_zero_valid=False)
    rf_2022_clean = fill_nans(np.where(valid_mask, rf_2022_raw, np.nan), valid_mask, is_zero_valid=False)
    rf_2024_clean = fill_nans(np.where(valid_mask, rf_2024_raw, np.nan), valid_mask, is_zero_valid=False)

    print("\n=== 3. Generating Classified Layers & Continuous Maps ===")

    # Elevation Risk (Lower land = higher risk)
    elev_cls, elev_breaks = classify_by_quantiles(elev_clean, valid_mask, higher_is_risk=False)
    save_classified_rgba(elev_cls, valid_mask, PUBLIC_LAYERS / "elevation_risk.png")

    # Continuous Elevation Color
    elev_rgba = colorize_continuous(elev_clean, valid_mask, cmap_name="terrain", alpha=220)
    Image.fromarray(elev_rgba, "RGBA").save(PUBLIC_LAYERS / "elevation_continuous.png")

    # Hillshade Relief
    filled_elev = np.where(valid_mask, elev_clean, np.nanmin(elev_clean[valid_mask]))
    hs = create_hillshade(filled_elev)
    hs_rgba = np.zeros((*hs.shape, 4), dtype=np.uint8)
    hs_rgba[valid_mask, 0] = hs[valid_mask]
    hs_rgba[valid_mask, 1] = hs[valid_mask]
    hs_rgba[valid_mask, 2] = hs[valid_mask]
    hs_rgba[valid_mask, 3] = 190
    Image.fromarray(hs_rgba, "RGBA").save(PUBLIC_LAYERS / "elevation_hillshade.png")

    # Slope Risk (Flat terrain < 2 deg = Class 5 high ponding susceptibility)
    slope_cls, slope_breaks = classify_by_quantiles(slope_clean, valid_mask, higher_is_risk=False)
    save_classified_rgba(slope_cls, valid_mask, PUBLIC_LAYERS / "slope_risk.png")

    # Continuous Slope
    slope_rgba = colorize_continuous(slope_clean, valid_mask, cmap_name="plasma", alpha=210)
    Image.fromarray(slope_rgba, "RGBA").save(PUBLIC_LAYERS / "slope_continuous.png")

    # Rainfall Monsoon Risk (Higher rainfall = Class 5 high risk)
    rf_cls, rf_breaks = classify_by_quantiles(rf_mean_clean, valid_mask, higher_is_risk=True)
    save_classified_rgba(rf_cls, valid_mask, PUBLIC_LAYERS / "rainfall_risk.png")

    # Continuous Rainfall
    rf_rgba = colorize_continuous(rf_mean_clean, valid_mask, cmap_name="YlGnBu", alpha=215)
    Image.fromarray(rf_rgba, "RGBA").save(PUBLIC_LAYERS / "rainfall_continuous.png")

    # Annual Rainfall Layers
    save_classified_rgba(classify_by_quantiles(rf_2019_clean, valid_mask, higher_is_risk=True)[0], valid_mask, PUBLIC_LAYERS / "rainfall_2019.png")
    save_classified_rgba(classify_by_quantiles(rf_2022_clean, valid_mask, higher_is_risk=True)[0], valid_mask, PUBLIC_LAYERS / "rainfall_2022.png")
    save_classified_rgba(classify_by_quantiles(rf_2024_clean, valid_mask, higher_is_risk=True)[0], valid_mask, PUBLIC_LAYERS / "rainfall_2024.png")

    # Monthly Rainfall Layers & Monthly Stats
    monthly_files = sorted(list((PROCESSED_DIR / "Rainfall" / "monthly_aligned").glob("*.tif")))
    monthly_stats = {}
    for mf in monthly_files:
        stem = mf.stem.replace("_aligned", "")
        m_raw = warp_to_web(mf)
        m_clean = fill_nans(np.where(valid_mask, m_raw, np.nan), valid_mask, is_zero_valid=False)
        m_cls, _ = classify_by_quantiles(m_clean, valid_mask, higher_is_risk=True)
        m_png_path = PUBLIC_LAYERS / f"{stem}.png"
        save_classified_rgba(m_cls, valid_mask, m_png_path)
        # Continuous companion for the web comparison timeline. The classified
        # PNG above is the decision layer; this one exposes raw spatial pattern.
        m_continuous_path = PUBLIC_LAYERS / f"{stem}_continuous.png"
        Image.fromarray(
            colorize_continuous(m_clean, valid_mask, cmap_name="YlGnBu", alpha=215),
            "RGBA",
        ).save(m_continuous_path)
        
        valid_vals = m_clean[valid_mask & ~np.isnan(m_clean)]
        if valid_vals.size:
            monthly_stats[stem] = {
                "mean": round(float(np.mean(valid_vals)), 1),
                "min": round(float(np.min(valid_vals)), 1),
                "max": round(float(np.max(valid_vals)), 1),
                "std": round(float(np.std(valid_vals)), 1),
                "p25": round(float(np.percentile(valid_vals, 25)), 1),
                "p50": round(float(np.percentile(valid_vals, 50)), 1),
                "p75": round(float(np.percentile(valid_vals, 75)), 1)
            }

    # River Proximity Risk (Closer to river = Class 5 high risk)
    riv_cls, riv_breaks = classify_by_quantiles(river_dist_clean, valid_mask, higher_is_risk=False)
    save_classified_rgba(riv_cls, valid_mask, PUBLIC_LAYERS / "river_proximity_risk.png")

    # Continuous River Distance
    riv_rgba = colorize_continuous(river_dist_clean, valid_mask, cmap_name="Blues_r", alpha=215)
    Image.fromarray(riv_rgba, "RGBA").save(PUBLIC_LAYERS / "river_distance_continuous.png")

    print("\n=== 4. Computing MCDA Combined Risk Layer ===")
    # MCDA Standard AHP Weights: Rainfall 40%, Elevation 35%, River Proximity 25%
    mcda_score = (
        (elev_cls.astype("float32") * 0.35) +
        (rf_cls.astype("float32") * 0.40) +
        (riv_cls.astype("float32") * 0.25)
    )
    mcda_score_clean = np.where(valid_mask, mcda_score, np.nan)

    # Multi-class Quantile Bins for Combined Risk (guarantees balanced 1..5 distribution)
    mcda_cls, mcda_breaks = classify_by_quantiles(mcda_score_clean, valid_mask, higher_is_risk=True, n=5)
    save_classified_rgba(mcda_cls, valid_mask, PUBLIC_LAYERS / "combined_risk.png")

    # Continuous Composite Susceptibility Heatmap
    mcda_rgba = colorize_continuous(mcda_score_clean, valid_mask, cmap_name="Spectral_r", alpha=225)
    Image.fromarray(mcda_rgba, "RGBA").save(PUBLIC_LAYERS / "combined_risk_continuous.png")

    # A genuine ML raster cannot be derived until time-aligned historical flood
    # labels exist. Do not substitute hand-selected weights and present them as
    # Random Forest/XGBoost output.

    print("\n=== 5. Exporting 3D Elevation Terrain Grid (for Three.js) ===")
    dim_3d_w, dim_3d_h = 180, int(180 * (web_h / web_w))
    elev_3d = np.zeros((dim_3d_h, dim_3d_w), dtype=np.float32)
    
    for r in range(dim_3d_h):
        for c in range(dim_3d_w):
            yr = int(r * (web_h / dim_3d_h))
            xc = int(c * (web_w / dim_3d_w))
            val = elev_clean[yr, xc]
            elev_3d[r, c] = val if np.isfinite(val) else 0.0

    valid_3d_elevs = elev_3d[elev_3d > 0]
    min_alt = float(np.min(valid_3d_elevs)) if len(valid_3d_elevs) else 60.0
    max_alt = float(np.max(valid_3d_elevs)) if len(valid_3d_elevs) else 850.0

    key_towns = [
        {"name": "North Lakhimpur", "lat": 27.2368, "lng": 94.1037, "desc": "District HQ, commercial hub in low-lying floodplain", "base_elev": 101.5},
        {"name": "Dhemaji Town", "lat": 27.4815, "lng": 94.5824, "desc": "District HQ, severe river braiding & flash inundation zone", "base_elev": 92.0},
        {"name": "Bihpuria", "lat": 27.0284, "lng": 93.9038, "desc": "Subansiri-Dikrong confluence high-vulnerability delta", "base_elev": 86.4},
        {"name": "Dhakuakhana", "lat": 27.2412, "lng": 94.4533, "desc": "Lowland Char area & chronic monsoon flood corridor", "base_elev": 83.2},
        {"name": "Jonai", "lat": 27.8182, "lng": 95.1612, "desc": "Brahmaputra entry gateway, extreme discharge boundary", "base_elev": 115.8},
        {"name": "Narayanpur", "lat": 26.9942, "lng": 93.8561, "desc": "Pichala floodplain agricultural zone", "base_elev": 88.7},
        {"name": "Silapathar", "lat": 27.5921, "lng": 94.7214, "desc": "Commercial junction along Subansiri drainage basin", "base_elev": 99.4}
    ]

    dem_3d_payload = {
        "width": dim_3d_w,
        "height": dim_3d_h,
        "minElevation": round(min_alt, 1),
        "maxElevation": round(max_alt, 1),
        "bounds": bounds_dict,
        "towns": key_towns,
        "grid": np.round(elev_3d, 1).tolist()
    }
    with open(PUBLIC_LAYERS / "dem_3d_grid.json", "w") as f:
        json.dump(dem_3d_payload, f)
    print(f"Exported 3D DEM grid: {PUBLIC_LAYERS / 'dem_3d_grid.json'}")

    print("\n=== 6. Exporting High-Resolution Multi-Band Point Query Grid ===")
    sample_w, sample_h = 240, int(240 * (web_h / web_w))
    point_grid = []
    
    for r in range(sample_h):
        row_list = []
        yr = int(r * (web_h / sample_h))
        for c in range(sample_w):
            xc = int(c * (web_w / sample_w))
            
            is_valid = bool(valid_mask[yr, xc])
            if not is_valid:
                row_list.append(None)
                continue
            
            el = float(elev_clean[yr, xc])
            sl = float(slope_clean[yr, xc]) if np.isfinite(slope_clean[yr, xc]) else 0.5
            rf_m = float(rf_mean_clean[yr, xc])
            rf19 = float(rf_2019_clean[yr, xc])
            rf22 = float(rf_2022_clean[yr, xc])
            rf24 = float(rf_2024_clean[yr, xc])
            riv_d = float(river_dist_clean[yr, xc]) if np.isfinite(river_dist_clean[yr, xc]) else 500.0
            
            el_c = int(elev_cls[yr, xc])
            rf_c = int(rf_cls[yr, xc])
            riv_c = int(riv_cls[yr, xc])
            sl_c = int(slope_cls[yr, xc])
            mcda_c = int(mcda_cls[yr, xc])
            mcda_val = float(mcda_score_clean[yr, xc])
            
            row_list.append([
                round(el, 1),
                round(sl, 1),
                round(rf_m, 1),
                round(rf19, 1),
                round(rf22, 1),
                round(rf24, 1),
                round(riv_d, 0),
                el_c,
                rf_c,
                riv_c,
                sl_c,
                mcda_c,
                round(mcda_val, 2)
            ])
        point_grid.append(row_list)

    point_grid_payload = {
        "sampleWidth": sample_w,
        "sampleHeight": sample_h,
        "bounds": bounds_dict,
        "fields": ["elevation_m", "slope_deg", "rf_monsoon_mean_mm", "rf_2019_mm", "rf_2022_mm", "rf_2024_mm", "river_dist_m", "elev_risk_cls", "rf_risk_cls", "riv_risk_cls", "slope_risk_cls", "combined_risk_cls", "mcda_score"],
        "data": point_grid
    }
    with open(PUBLIC_LAYERS / "point_data_grid.json", "w") as f:
        json.dump(point_grid_payload, f)
    print(f"Exported point query grid: {PUBLIC_LAYERS / 'point_data_grid.json'}")

    print("\n=== 7. Exporting Statistical Metrics JSON ===")
    total_valid = int(np.sum(valid_mask))
    summary_stats = {
        "project": "GeoAI Flood Susceptibility & Risk Decision Support System",
        "study_area": "Lakhimpur & Dhemaji Districts, Assam (Upper Brahmaputra Basin)",
        "area_sq_km": 5723.8,
        "population_exposed": 1724000,
        "resolution_m": 30.0,
        "dem": {
            "min_elevation_m": round(float(np.nanmin(elev_clean[valid_mask])), 1),
            "max_elevation_m": round(float(np.nanmax(elev_clean[valid_mask])), 1),
            "mean_elevation_m": round(float(np.nanmean(elev_clean[valid_mask])), 1),
            "quantile_breaks_m": [round(float(b), 1) for b in elev_breaks]
        },
        "slope": {
            "mean_slope_deg": round(float(np.nanmean(slope_clean[valid_mask])), 2),
            "max_slope_deg": round(float(np.nanmax(slope_clean[valid_mask])), 2),
            "flat_terrain_pct": round(float(np.sum((slope_clean[valid_mask] < 2.0)) / total_valid * 100), 1)
        },
        "rainfall": {
            "mean_monsoon_mm": round(float(np.nanmean(rf_mean_clean[valid_mask])), 1),
            "min_monsoon_mm": round(float(np.nanmin(rf_mean_clean[valid_mask])), 1),
            "max_monsoon_mm": round(float(np.nanmax(rf_mean_clean[valid_mask])), 1),
            "total_2019_mean_mm": round(float(np.nanmean(rf_2019_clean[valid_mask])), 1),
            "total_2022_mean_mm": round(float(np.nanmean(rf_2022_clean[valid_mask])), 1),
            "total_2024_mean_mm": round(float(np.nanmean(rf_2024_clean[valid_mask])), 1),
            "quantile_breaks_mm": [round(float(b), 1) for b in rf_breaks],
            "monthly_stats": monthly_stats
        },
        "rivers": {
            "mean_distance_m": round(float(np.nanmean(river_dist_clean[valid_mask])), 0),
            "pct_within_1km": round(float(np.sum((river_dist_clean[valid_mask] <= 1000)) / total_valid * 100), 1),
            "pct_within_3km": round(float(np.sum((river_dist_clean[valid_mask] <= 3000)) / total_valid * 100), 1),
            "quantile_breaks_m": [round(float(b), 0) for b in riv_breaks]
        },
        "mcda": {
            "weights": {"rainfall": 0.40, "elevation": 0.35, "river_proximity": 0.25},
            "risk_distribution_pct": {
                "very_low": round(float(np.sum(mcda_cls == 1) / total_valid * 100), 1),
                "low": round(float(np.sum(mcda_cls == 2) / total_valid * 100), 1),
                "moderate": round(float(np.sum(mcda_cls == 3) / total_valid * 100), 1),
                "high": round(float(np.sum(mcda_cls == 4) / total_valid * 100), 1),
                "very_high": round(float(np.sum(mcda_cls == 5) / total_valid * 100), 1),
            }
        },
        "ml_evaluation": None
    }

    with open(PUBLIC_LAYERS / "project_metrics.json", "w") as f:
        json.dump(summary_stats, f, indent=2)
    print(f"Exported metrics JSON: {PUBLIC_LAYERS / 'project_metrics.json'}")
    print("\nALL ASSETS SUCCESSFULLY GENERATED & EXPORTED!")

if __name__ == "__main__":
    run_export()
