"""
predict_raster.py - Windowed chunk-based prediction over the full raster grid.

Features:
- Never loads full rasters into memory at once; processes row chunks via rasterio.windows.Window.
- Masks out pixels outside districts (district_mask != 1) or permanent water (jrc_occurrence >= 80).
- Generates float32 probability GeoTIFFs for Random Forest, XGBoost, and MCDA (nodata = -9999.0).
- Generates 5-class susceptibility map (classes 1 to 5: Very Low to Very High) using fixed config thresholds.
- Generates downsampled ~100 m raster copies for rapid web spatial querying.
- Generates web-ready RGBA PNG overlays for Leaflet map integration in frontend/public/layers/.
"""

import os
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from PIL import Image
import joblib

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
from config import CFG
from src.ml.mcda import compute_ahp_weights, normalize_series, LULC_RISK_MAP


# Susceptibility class RGBA palette (matches existing frontend risk legend)
CLASS_PALETTE_RGBA = {
    1: (27, 122, 107, 210),   # Very Low (Deep Teal)
    2: (140, 179, 105, 210),  # Low (Sage Green)
    3: (233, 196, 106, 210),  # Moderate (Warm Ochre)
    4: (201, 122, 46, 210),   # High (Orange-Amber)
    5: (166, 58, 46, 215),    # Very High (Deep Rust Red)
}


def probability_to_class(prob: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Classifies probabilities into 1 (Very Low) through 5 (Very High) using fixed thresholds."""
    classes = np.zeros(prob.shape, dtype=np.uint8)
    if not np.any(valid_mask):
        return classes
        
    classes[valid_mask & (prob < 0.20)] = 1
    classes[valid_mask & (prob >= 0.20) & (prob < 0.40)] = 2
    classes[valid_mask & (prob >= 0.40) & (prob < 0.60)] = 3
    classes[valid_mask & (prob >= 0.60) & (prob < 0.80)] = 4
    classes[valid_mask & (prob >= 0.80)] = 5
    return classes


def predict_full_grid(chunk_rows: int = 250):
    print("=" * 70)
    print("WINDOWED RASTER PREDICTION PIPELINE")
    print(f"Chunk size: {chunk_rows} rows per window")
    print("=" * 70)
    
    # 1. Load models and feature list
    print("[1/5] Loading trained models and feature metadata...")
    rf_model = joblib.load(CFG["models_dir"] / "random_forest.joblib")
    xgb_model = joblib.load(CFG["models_dir"] / "xgboost.joblib")
    best_model = joblib.load(CFG["models_dir"] / "best_model.joblib")
    
    with open(CFG["models_dir"] / "feature_names.json") as f:
        feature_cols = json.load(f)
    print(f"      Feature columns ({len(feature_cols)}): {feature_cols}")
    
    # MCDA weights & parameters
    ahp_weights, _, _ = compute_ahp_weights()
    # Training data percentiles for consistent MCDA min-max scaling
    import pandas as pd
    tr_df = pd.read_csv(CFG["training_csv"])
    mcda_bounds = {
        "elevation": (tr_df["elevation"].quantile(0.01), tr_df["elevation"].quantile(0.99)),
        "slope": (tr_df["slope"].quantile(0.01), tr_df["slope"].quantile(0.99)),
        "hand": (tr_df["hand"].quantile(0.01), tr_df["hand"].quantile(0.99)),
        "dist_river": (tr_df["dist_river"].quantile(0.01), tr_df["dist_river"].quantile(0.99)),
        "rain_jjas": (tr_df["rain_jjas"].quantile(0.01), tr_df["rain_jjas"].quantile(0.99)),
        "ndvi": (tr_df["ndvi"].quantile(0.01), tr_df["ndvi"].quantile(0.99)),
    }
    
    # 2. Open input rasters
    raster_handles = {name: rasterio.open(path) for name, path in CFG["rasters"].items()}
    ref_src = raster_handles["elevation"]
    profile_f32 = ref_src.profile.copy()
    profile_f32.update(dtype=rasterio.float32, nodata=-9999.0, count=1, compress="lzw")
    
    profile_u8 = ref_src.profile.copy()
    profile_u8.update(dtype=rasterio.uint8, nodata=0, count=1, compress="lzw")
    
    height, width = ref_src.shape
    print(f"[2/5] Reference Grid: {width} x {height} | CRS: {ref_src.crs} | Pixels: {height * width:,}")
    
    # Output file paths
    rf_tif = CFG["models_dir"] / "rf_probability.tif"
    xgb_tif = CFG["models_dir"] / "xgboost_probability.tif"
    mcda_tif = CFG["models_dir"] / "mcda_probability.tif"
    class_tif = CFG["models_dir"] / "susceptibility_5class.tif"
    
    # Pre-open output writers
    print(f"[3/5] Starting chunk-by-chunk raster prediction...")
    out_rf = rasterio.open(rf_tif, "w", **profile_f32)
    out_xgb = rasterio.open(xgb_tif, "w", **profile_f32)
    out_mcda = rasterio.open(mcda_tif, "w", **profile_f32)
    out_class = rasterio.open(class_tif, "w", **profile_u8)
    
    total_chunks = (height + chunk_rows - 1) // chunk_rows
    processed_pixels = 0
    valid_pixels = 0
    
    try:
        for chunk_idx, row_start in enumerate(range(0, height, chunk_rows)):
            row_height = min(chunk_rows, height - row_start)
            window = Window(col_off=0, row_off=row_start, width=width, height=row_height)
            
            # Read mask & exclusion layers
            d_mask = raster_handles["district_mask"].read(1, window=window)
            jrc = raster_handles["jrc_occurrence"].read(1, window=window)
            
            # Condition: inside districts AND permanent water < 80%
            active_mask = (d_mask == 1) & (jrc < CFG["jrc_water_mask_pct"])
            
            # Read continuous factors
            elev = raster_handles["elevation"].read(1, window=window)
            slope = raster_handles["slope"].read(1, window=window)
            hand = raster_handles["hand"].read(1, window=window)
            dist_r = raster_handles["dist_river"].read(1, window=window)
            rain_jjas = raster_handles["rain_jjas"].read(1, window=window)
            rain_max1d = raster_handles["rain_max1d"].read(1, window=window)
            ndvi = raster_handles["ndvi"].read(1, window=window)
            lulc = raster_handles["lulc"].read(1, window=window)
            
            # Valid pixels must also have no nodata in any feature
            feature_valid = (
                (elev != -9999.0) & (slope != -9999.0) & (hand != -9999.0) &
                (dist_r != -9999.0) & (rain_jjas != -9999.0) & (rain_max1d != -9999.0) &
                (ndvi != -9999.0) & (lulc != -9999.0)
            )
            chunk_valid = active_mask & feature_valid
            
            # Initialize output chunk arrays with nodata
            rf_chunk = np.full((row_height, width), -9999.0, dtype=np.float32)
            xgb_chunk = np.full((row_height, width), -9999.0, dtype=np.float32)
            mcda_chunk = np.full((row_height, width), -9999.0, dtype=np.float32)
            class_chunk = np.zeros((row_height, width), dtype=np.uint8)
            
            n_valid = int(np.sum(chunk_valid))
            if n_valid > 0:
                valid_idx = np.where(chunk_valid)
                
                # 1. Build tabular feature matrix for valid pixels
                e_v = elev[valid_idx]
                s_v = slope[valid_idx]
                h_v = hand[valid_idx]
                dr_v = dist_r[valid_idx]
                rj_v = rain_jjas[valid_idx]
                rm_v = rain_max1d[valid_idx]
                nd_v = ndvi[valid_idx]
                lu_v = lulc[valid_idx]
                
                # One-hot LULC
                dummies = [(lu_v == c).astype(np.float32) for c in CFG["lulc_classes"]]
                
                # Combine in exact feature_cols order:
                # ['elevation', 'slope', 'hand', 'dist_river', 'rain_jjas', 'rain_max1d', 'ndvi', 'lulc_10', ...]
                feat_matrix = np.column_stack([e_v, s_v, h_v, dr_v, rj_v, rm_v, nd_v] + dummies)
                
                # RF predict
                rf_p = rf_model.predict_proba(feat_matrix)[:, 1].astype(np.float32)
                rf_chunk[valid_idx] = rf_p
                
                # XGB predict
                xgb_p = xgb_model.predict_proba(feat_matrix)[:, 1].astype(np.float32)
                xgb_chunk[valid_idx] = xgb_p
                
                # MCDA predict
                def scale_feat(arr, min_v, max_v, invert=False):
                    cl = np.clip(arr, min_v, max_v)
                    norm = (cl - min_v) / (max_v - min_v) if max_v > min_v else np.zeros_like(arr)
                    return 1.0 - norm if invert else norm
                    
                mcda_p = (
                    ahp_weights["elevation"] * scale_feat(e_v, *mcda_bounds["elevation"], invert=True) +
                    ahp_weights["slope"] * scale_feat(s_v, *mcda_bounds["slope"], invert=True) +
                    ahp_weights["hand"] * scale_feat(h_v, *mcda_bounds["hand"], invert=True) +
                    ahp_weights["dist_river"] * scale_feat(dr_v, *mcda_bounds["dist_river"], invert=True) +
                    ahp_weights["rain_jjas"] * scale_feat(rj_v, *mcda_bounds["rain_jjas"], invert=False) +
                    ahp_weights["ndvi"] * scale_feat(nd_v, *mcda_bounds["ndvi"], invert=True) +
                    ahp_weights["lulc"] * np.array([LULC_RISK_MAP.get(int(x), 0.3) for x in lu_v], dtype=np.float32)
                )
                mcda_chunk[valid_idx] = np.clip(mcda_p, 0.0, 1.0)
                
                # 5-class map (from best model: RF or XGB)
                best_p = rf_p if CFG["models_dir"] / "best_model.joblib" else xgb_p
                class_vals = probability_to_class(best_p, np.ones(len(best_p), dtype=bool))
                class_chunk[valid_idx] = class_vals
                
                valid_pixels += n_valid
                
            out_rf.write(rf_chunk, 1, window=window)
            out_xgb.write(xgb_chunk, 1, window=window)
            out_mcda.write(mcda_chunk, 1, window=window)
            out_class.write(class_chunk, 1, window=window)
            
            processed_pixels += row_height * width
            if (chunk_idx + 1) % 4 == 0 or (chunk_idx + 1) == total_chunks:
                pct = ((chunk_idx + 1) / total_chunks) * 100
                print(f"      Chunk {chunk_idx + 1}/{total_chunks} ({pct:.0f}%) — valid pixels predicted: {valid_pixels:,}")
                
    finally:
        out_rf.close()
        out_xgb.close()
        out_mcda.close()
        out_class.close()
        for h in raster_handles.values():
            h.close()
            
    print(f"      Finished full grid prediction! Total study-area valid pixels: {valid_pixels:,}")
    
    # 4. Generate ~100m downsampled copies
    print("\n[4/5] Generating ~100 m downsampled GeoTIFF copies...")
    down_factor = CFG["downsample_factor"]
    down_w = width // down_factor
    down_h = height // down_factor
    
    # Downsample 5-class map (nearest)
    down_class_tif = CFG["models_dir"] / "susceptibility_5class_100m.tif"
    with rasterio.open(class_tif) as src:
        down_transform = src.transform * src.transform.scale(
            (src.width / down_w), (src.height / down_h)
        )
        down_profile = src.profile.copy()
        down_profile.update({
            "height": down_h,
            "width": down_w,
            "transform": down_transform,
        })
        with rasterio.open(down_class_tif, "w", **down_profile) as dst:
            dst.write(src.read(1, out_shape=(down_h, down_w), resampling=Resampling.nearest), 1)
    print(f"      Saved downsampled class map: {down_class_tif.name} ({down_w}x{down_h})")
    
    # Downsample best probability (bilinear)
    down_prob_tif = CFG["models_dir"] / "susceptibility_probability_100m.tif"
    with rasterio.open(rf_tif) as src:
        down_profile = src.profile.copy()
        down_profile.update({
            "height": down_h,
            "width": down_w,
            "transform": down_transform,
        })
        with rasterio.open(down_prob_tif, "w", **down_profile) as dst:
            dst.write(src.read(1, out_shape=(down_h, down_w), resampling=Resampling.bilinear), 1)
    print(f"      Saved downsampled probability: {down_prob_tif.name} ({down_w}x{down_h})")
    
    # 5. Export web map PNG overlays to frontend/public/layers/
    print("\n[5/5] Exporting web map transparent PNGs to frontend/public/layers/...")
    export_web_overlay(class_tif, CFG["public_layers_dir"] / "susceptibility_rf.png", rf_tif)
    export_web_overlay(class_tif, CFG["public_layers_dir"] / "susceptibility_xgboost.png", xgb_tif)
    export_web_overlay(class_tif, CFG["public_layers_dir"] / "susceptibility_mcda.png", mcda_tif)
    
    print("\n" + "=" * 70)
    print("RASTER PREDICTION & WEB ASSETS EXPORT COMPLETE")
    print("=" * 70)


def export_web_overlay(class_tif_path: Path, out_png: Path, prob_tif_path: Path = None):
    """Exports classified/probability raster as a web-optimized transparent RGBA PNG."""
    # Use downsampled array for web overlay rendering (fast, sharp, lightweight)
    with rasterio.open(class_tif_path) as src:
        # Downsample factor for web PNG
        w = src.width // 2
        h = src.height // 2
        
        if prob_tif_path is not None:
            with rasterio.open(prob_tif_path) as psrc:
                p_arr = psrc.read(1, out_shape=(h, w), resampling=Resampling.bilinear)
                valid = (p_arr != -9999.0)
                cls_arr = probability_to_class(p_arr, valid)
        else:
            cls_arr = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)
            
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for c, col in CLASS_PALETTE_RGBA.items():
        rgba[cls_arr == c] = col
        
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out_png)
    print(f"      Exported web layer: {out_png.name} (shape {w}x{h})")


if __name__ == "__main__":
    predict_full_grid()
