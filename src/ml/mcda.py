"""
mcda.py - Analytical Hierarchy Process (AHP) Multi-Criteria Decision Analysis baseline.
Calculates consistent AHP weights for 7 factors, computes weighted overlay susceptibility scores,
and evaluates performance on test datasets.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix
from typing import Dict, Any, Tuple

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
from config import CFG


# Random Inconsistency Index (RI) for n=1 to 10 (Saaty, 1980)
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}

# LULC susceptibility rating (ESA WorldCover classes: 0 to 1 scale)
# 80: Permanent water / open water bodies -> 1.0
# 90: Herbaceous wetland -> 0.95
# 40: Cropland (floodplains) -> 0.75
# 60: Bare / sparse vegetation -> 0.50
# 50: Built-up -> 0.40
# 30: Grassland -> 0.35
# 20: Shrubland -> 0.25
# 10: Tree cover / dense forest -> 0.10
LULC_RISK_MAP = {
    80: 1.00,
    90: 0.95,
    40: 0.75,
    60: 0.50,
    50: 0.40,
    30: 0.35,
    20: 0.25,
    10: 0.10,
}


def compute_ahp_weights() -> Tuple[Dict[str, float], float, np.ndarray]:
    """
    Constructs a consistent pairwise comparison matrix for 7 flood factors:
    Order: ['elevation', 'slope', 'hand', 'dist_river', 'rain_jjas', 'ndvi', 'lulc']
    
    Returns (weights_dict, consistency_ratio, matrix)
    """
    factors = CFG["mcda_factors"]
    n = len(factors)
    
    # Pairwise comparison matrix (Saaty scale 1 to 9):
    # hand & elevation & dist_river are primary drivers
    # rain_jjas & slope secondary
    # ndvi & lulc tertiary
    matrix = np.array([
        # elev, slope, hand, dist_r, rain, ndvi, lulc
        [1.0,   3.0,   1/2,  1.0,    2.0,  4.0,  3.0],   # elevation
        [1/3,   1.0,   1/4,  1/3,    1/2,  2.0,  1.0],   # slope
        [2.0,   4.0,   1.0,  2.0,    3.0,  5.0,  4.0],   # hand
        [1.0,   3.0,   1/2,  1.0,    2.0,  4.0,  3.0],   # dist_river
        [1/2,   2.0,   1/3,  1/2,    1.0,  3.0,  2.0],   # rain_jjas
        [1/4,   1/2,   1/5,  1/4,    1/3,  1.0,  1/2],   # ndvi
        [1/3,   1.0,   1/4,  1/3,    1/2,  2.0,  1.0],   # lulc
    ], dtype=np.float64)
    
    # Calculate principal eigenvector via power iteration / geometric mean
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(np.real(eigenvalues))
    lambda_max = np.real(eigenvalues[max_idx])
    principal_vector = np.real(eigenvectors[:, max_idx])
    weights = principal_vector / np.sum(principal_vector)
    
    ci = (lambda_max - n) / (n - 1)
    cr = ci / RI_TABLE[n]
    
    weights_dict = {f: float(w) for f, w in zip(factors, weights)}
    return weights_dict, float(cr), matrix


def normalize_series(s: pd.Series, invert: bool = False, min_val: float = None, max_val: float = None) -> pd.Series:
    """Min-max normalize series to [0, 1]. If invert=True, higher values -> lower risk."""
    if min_val is None:
        min_val = s.quantile(0.01)
    if max_val is None:
        max_val = s.quantile(0.99)
        
    clipped = s.clip(min_val, max_val)
    if max_val == min_val:
        norm = pd.Series(0.5, index=s.index)
    else:
        norm = (clipped - min_val) / (max_val - min_val)
        
    if invert:
        norm = 1.0 - norm
    return norm


def predict_mcda(df: pd.DataFrame, norm_params: Dict[str, Tuple[float, float]] = None) -> Tuple[np.ndarray, Dict[str, Tuple[float, float]]]:
    """
    Computes MCDA weighted score for dataframe rows.
    Returns (scores, norm_params).
    """
    weights, cr, _ = compute_ahp_weights()
    if cr >= 0.1:
        raise ValueError(f"AHP Consistency Ratio {cr:.4f} is >= 0.1! Must be consistent.")
        
    calculated_params = {} if norm_params is None else norm_params
    scores = np.zeros(len(df), dtype=np.float32)
    
    # Factor 1: Elevation (lower elevation = higher flood risk -> invert)
    elev_min, elev_max = calculated_params.get("elevation", (df["elevation"].quantile(0.01), df["elevation"].quantile(0.99)))
    calculated_params["elevation"] = (elev_min, elev_max)
    scores += weights["elevation"] * normalize_series(df["elevation"], invert=True, min_val=elev_min, max_val=elev_max).values
    
    # Factor 2: Slope (lower slope/flatter = higher risk -> invert)
    slope_min, slope_max = calculated_params.get("slope", (df["slope"].quantile(0.01), df["slope"].quantile(0.99)))
    calculated_params["slope"] = (slope_min, slope_max)
    scores += weights["slope"] * normalize_series(df["slope"], invert=True, min_val=slope_min, max_val=slope_max).values
    
    # Factor 3: HAND (lower HAND = closer relative to drainage = higher risk -> invert)
    hand_min, hand_max = calculated_params.get("hand", (df["hand"].quantile(0.01), df["hand"].quantile(0.99)))
    calculated_params["hand"] = (hand_min, hand_max)
    scores += weights["hand"] * normalize_series(df["hand"], invert=True, min_val=hand_min, max_val=hand_max).values
    
    # Factor 4: Distance to river (closer to river = higher risk -> invert)
    dist_min, dist_max = calculated_params.get("dist_river", (df["dist_river"].quantile(0.01), df["dist_river"].quantile(0.99)))
    calculated_params["dist_river"] = (dist_min, dist_max)
    scores += weights["dist_river"] * normalize_series(df["dist_river"], invert=True, min_val=dist_min, max_val=dist_max).values
    
    # Factor 5: Rainfall JJAS (higher rainfall = higher risk -> direct)
    rain_min, rain_max = calculated_params.get("rain_jjas", (df["rain_jjas"].quantile(0.01), df["rain_jjas"].quantile(0.99)))
    calculated_params["rain_jjas"] = (rain_min, rain_max)
    scores += weights["rain_jjas"] * normalize_series(df["rain_jjas"], invert=False, min_val=rain_min, max_val=rain_max).values
    
    # Factor 6: NDVI (lower NDVI / alluvial bare or water = higher risk -> invert)
    ndvi_min, ndvi_max = calculated_params.get("ndvi", (df["ndvi"].quantile(0.01), df["ndvi"].quantile(0.99)))
    calculated_params["ndvi"] = (ndvi_min, ndvi_max)
    scores += weights["ndvi"] * normalize_series(df["ndvi"], invert=True, min_val=ndvi_min, max_val=ndvi_max).values
    
    # Factor 7: LULC (mapped rating)
    lulc_scores = df["lulc"].map(LULC_RISK_MAP).fillna(0.3).values
    scores += weights["lulc"] * lulc_scores
    
    return np.clip(scores, 0.0, 1.0), calculated_params


def evaluate_mcda(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Computes standard classification and ranking metrics for MCDA."""
    auc = float(roc_auc_score(y_true, y_prob))
    y_pred = (y_prob >= threshold).astype(int)
    
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    acc = float(np.mean(y_true == y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()
    
    return {
        "auc": round(auc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "cohen_kappa": round(kappa, 4),
        "accuracy": round(acc, 4),
        "confusion_matrix": cm,
    }
