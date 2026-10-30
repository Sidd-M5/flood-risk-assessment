"""
config.py  ·  Central configuration for the flood-susceptibility ML pipeline.

All paths are relative to PROJECT_ROOT (the directory containing this file).
Import this module from any script in the project; never hard-code paths.

Usage:
    from config import CFG
    df = pd.read_csv(CFG["training_csv"])
"""

from pathlib import Path

# ── Root ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# ── Input rasters (read-only — never write here) ──────────────────────────────
RASTERS = {
    "elevation":      PROJECT_ROOT / "Processed/rasters/elevation.tif",
    "slope":          PROJECT_ROOT / "Processed/rasters/slope.tif",
    "hand":           PROJECT_ROOT / "Processed/rasters/hand.tif",
    "dist_river":     PROJECT_ROOT / "Processed/rasters/dist_river.tif",
    "rain_jjas":      PROJECT_ROOT / "Processed/rasters/rain_jjas.tif",
    "rain_max1d":     PROJECT_ROOT / "Processed/rasters/rain_max1d.tif",
    "ndvi":           PROJECT_ROOT / "Processed/rasters/ndvi.tif",
    "lulc":           PROJECT_ROOT / "Processed/rasters/lulc.tif",
    # Mask / ancillary — used in prediction but never as features
    "district_mask":  PROJECT_ROOT / "Processed/rasters/district_mask.tif",
    "jrc_occurrence": PROJECT_ROOT / "Processed/rasters/jrc_occurrence.tif",
    "flood_frequency":PROJECT_ROOT / "Processed/rasters/flood_frequency.tif",
}

FLOOD_MASKS_DIR = PROJECT_ROOT / "Data/flood_masks"      # mask_YYYY.tif (2014-2026)
BOUNDARIES_SHP  = PROJECT_ROOT / "Data/boundaries/districts.shp"

# ── Training data ─────────────────────────────────────────────────────────────
TRAINING_CSV = PROJECT_ROOT / "Processed/training/training_data.csv"

# ── Feature specification ─────────────────────────────────────────────────────
# Exact ordered list used for model training AND raster prediction.
# lulc is one-hot encoded; the prefix here marks the categorical column.
CONTINUOUS_FEATURES = [
    "elevation",
    "slope",
    "hand",
    "dist_river",
    "rain_jjas",
    "rain_max1d",
    "ndvi",
]
CATEGORICAL_FEATURES = ["lulc"]
# ESA WorldCover class codes present in study area
LULC_CLASSES = [10, 20, 30, 40, 50, 60, 80, 90]

# Columns that are FORBIDDEN as features (leakage guard)
FORBIDDEN_COLUMNS = [
    "jrc_occurrence", "flood_freq", "flood_frequency",
    "freq_2014_2022", "freq_2023_2026",
    "row", "col", "lon", "lat", "block", "label",
]

# ── Ablation feature sets ─────────────────────────────────────────────────────
ABLATION_SETS = {
    # (i) Original four factors only — no LULC
    "baseline_4":   ["elevation", "slope", "rain_jjas", "dist_river"],
    # (ii) All features except HAND — includes LULC one-hot
    "no_hand":      ["elevation", "slope", "dist_river", "rain_jjas", "rain_max1d", "ndvi", "lulc"],
    # (iii) All features (reference)
    "all_features": None,   # None → CONTINUOUS_FEATURES + CATEGORICAL_FEATURES (includes hand + lulc)
}

# ── Splits ────────────────────────────────────────────────────────────────────
RANDOM_SEED       = 42
SPATIAL_CV_FOLDS  = 5          # GroupKFold(n_splits=5) on `block`
HELD_OUT_BLOCK_FRACTION = 0.20 # 20% of blocks reserved as spatial test set

# Temporal split rules
# Train: label==0  OR  (label==1 AND freq_2014_2022 >= 2)
# Test:  rows in held-out blocks where label==0 OR (label==1 AND freq_2023_2026 >= 1)
TEMPORAL_TRAIN_MIN_FREQ_2014 = 2
TEMPORAL_TEST_MIN_FREQ_2023  = 1

# ── Leakage threshold ─────────────────────────────────────────────────────────
# If any evaluation AUC exceeds this, trigger leakage investigation and halt.
LEAKAGE_AUC_FLAG = 0.97

# ── Susceptibility class thresholds (applied to predicted probability) ────────
# Fixed thresholds — do NOT tune to improve metrics.
SUSCEPTIBILITY_THRESHOLDS = {
    "Very Low":   (0.00, 0.20),
    "Low":        (0.20, 0.40),
    "Moderate":   (0.40, 0.60),
    "High":       (0.60, 0.80),
    "Very High":  (0.80, 1.00),
}

# ── Prediction / raster output settings ──────────────────────────────────────
JRC_WATER_MASK_PCT  = 80    # Exclude pixels where jrc_occurrence >= this
PREDICT_CHUNK_ROWS  = 200   # Number of raster rows to process per chunk
DOWNSAMPLE_FACTOR   = 3     # ~100 m output: 0.0003 deg * 3 ≈ 0.0009 deg (~100 m)

# ── Output directories ────────────────────────────────────────────────────────
MODELS_DIR         = PROJECT_ROOT / "Processed/models"
PLOTS_DIR          = PROJECT_ROOT / "Processed/models/plots"
METRICS_JSON       = PROJECT_ROOT / "Processed/models/metrics.json"
PUBLIC_LAYERS_DIR  = PROJECT_ROOT / "frontend/public/layers"
PUBLIC_ML_DIR      = PUBLIC_LAYERS_DIR   # ML PNGs go alongside existing layer PNGs

# ── MCDA AHP weights ─────────────────────────────────────────────────────────
# Pairwise matrix rows/cols: elevation, slope, hand, dist_river, rainfall, ndvi, lulc
# Matrix is filled in mcda.py; weights and CR are stored in metrics.json after run.
MCDA_FACTORS = ["elevation", "slope", "hand", "dist_river", "rain_jjas", "ndvi", "lulc"]

# ── FastAPI server settings ───────────────────────────────────────────────────
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000
ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# ── Area report settings ──────────────────────────────────────────────────────
REPORT_SHAP_SAMPLE = 2000   # Max pixels to sample for local SHAP in area report
PDF_DISCLAIMER = (
    "Susceptibility assessment for planning support only. "
    "Not a flood forecast and not a prediction of flood depth or timing."
)

# ── Convenience export ────────────────────────────────────────────────────────
CFG = {
    "training_csv":               TRAINING_CSV,
    "rasters":                    RASTERS,
    "flood_masks_dir":            FLOOD_MASKS_DIR,
    "boundaries_shp":             BOUNDARIES_SHP,
    "continuous_features":        CONTINUOUS_FEATURES,
    "categorical_features":       CATEGORICAL_FEATURES,
    "lulc_classes":               LULC_CLASSES,
    "forbidden_columns":          FORBIDDEN_COLUMNS,
    "ablation_sets":              ABLATION_SETS,
    "random_seed":                RANDOM_SEED,
    "spatial_cv_folds":           SPATIAL_CV_FOLDS,
    "held_out_block_fraction":    HELD_OUT_BLOCK_FRACTION,
    "temporal_train_min_freq_2014": TEMPORAL_TRAIN_MIN_FREQ_2014,
    "temporal_test_min_freq_2023":  TEMPORAL_TEST_MIN_FREQ_2023,
    "leakage_auc_flag":           LEAKAGE_AUC_FLAG,
    "susceptibility_thresholds":  SUSCEPTIBILITY_THRESHOLDS,
    "jrc_water_mask_pct":         JRC_WATER_MASK_PCT,
    "predict_chunk_rows":         PREDICT_CHUNK_ROWS,
    "downsample_factor":          DOWNSAMPLE_FACTOR,
    "models_dir":                 MODELS_DIR,
    "plots_dir":                  PLOTS_DIR,
    "metrics_json":               METRICS_JSON,
    "public_layers_dir":          PUBLIC_LAYERS_DIR,
    "mcda_factors":               MCDA_FACTORS,
    "server_host":                SERVER_HOST,
    "server_port":                SERVER_PORT,
    "allowed_origins":            ALLOWED_ORIGINS,
    "report_shap_sample":         REPORT_SHAP_SAMPLE,
    "pdf_disclaimer":             PDF_DISCLAIMER,
}
