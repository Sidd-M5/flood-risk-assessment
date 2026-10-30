"""
features.py - Feature engineering, leakage guard, and dataset splitting utilities.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
from config import CFG


def check_leakage(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """Ensure no forbidden or target/spatial identifier columns leak into features."""
    forbidden = set(CFG["forbidden_columns"])
    leaked = [col for col in feature_cols if col in forbidden]
    if leaked:
        raise ValueError(f"DATA LEAKAGE DETECTED! Forbidden columns in feature set: {leaked}")


def encode_lulc(df: pd.DataFrame, lulc_col: str = "lulc") -> Tuple[pd.DataFrame, List[str]]:
    """
    One-hot encode LULC classes using the fixed list of classes in CFG.
    Returns the dataframe with dummy columns and the list of generated dummy column names.
    """
    classes = CFG["lulc_classes"]
    dummy_cols = [f"lulc_{int(c)}" for c in classes]
    
    # Create binary columns for each class
    for c, col_name in zip(classes, dummy_cols):
        df[col_name] = (df[lulc_col] == c).astype(np.float32)
        
    return df, dummy_cols


def prepare_features(
    df: pd.DataFrame,
    include_hand: bool = True,
    feature_mode: str = "all"  # 'all', 'baseline_4', or 'no_hand'
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Prepares feature matrix based on mode and runs leakage checks.
    Returns (df_with_features, feature_names).
    """
    df = df.copy()
    df, lulc_dummy_cols = encode_lulc(df)
    
    if feature_mode == "baseline_4":
        feature_cols = CFG["ablation_sets"]["baseline_4"].copy()
    elif feature_mode == "no_hand":
        # Includes continuous without hand + lulc dummies
        base = [c for c in CFG["continuous_features"] if c != "hand"]
        feature_cols = base + lulc_dummy_cols
    else:  # 'all'
        feature_cols = CFG["continuous_features"].copy() + lulc_dummy_cols
        
    check_leakage(df, feature_cols)
    return df, feature_cols


def get_spatial_split(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, List[int], List[int]]:
    """
    Splits blocks into 80% train/val blocks and 20% held-out test blocks.
    Returns (train_df, test_df, train_blocks, test_blocks).
    """
    unique_blocks = np.sort(df["block"].unique())
    rng = np.random.RandomState(random_seed)
    shuffled_blocks = rng.permutation(unique_blocks)
    
    n_test = int(np.round(len(unique_blocks) * test_fraction))
    test_blocks = sorted(list(shuffled_blocks[:n_test]))
    train_blocks = sorted(list(shuffled_blocks[n_test:]))
    
    train_df = df[df["block"].isin(train_blocks)].copy()
    test_df = df[df["block"].isin(test_blocks)].copy()
    
    return train_df, test_df, train_blocks, test_blocks


def get_temporal_split(
    train_blocks_df: pd.DataFrame,
    test_blocks_df: pd.DataFrame,
    min_freq_2014: int = 2,
    min_freq_2023: int = 1
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Temporal split:
    Train: Only rows from train_blocks where label==0 OR (label==1 and freq_2014_2022 >= min_freq_2014).
    Test: Rows from held-out test_blocks where label==0 OR (label==1 and freq_2023_2026 >= min_freq_2023).
    """
    train_cond = (train_blocks_df["label"] == 0) | (
        (train_blocks_df["label"] == 1) & (train_blocks_df["freq_2014_2022"] >= min_freq_2014)
    )
    temporal_train = train_blocks_df[train_cond].copy()
    
    test_cond = (test_blocks_df["label"] == 0) | (
        (test_blocks_df["label"] == 1) & (test_blocks_df["freq_2023_2026"] >= min_freq_2023)
    )
    temporal_test = test_blocks_df[test_cond].copy()
    
    return temporal_train, temporal_test
