"""Quantile classification reusable for rainfall, river distance, and MCDA."""

from __future__ import annotations

import os
import numpy as np
import rasterio


def classify_quantiles(
    input_path: str, out_path: str, *, higher_values_higher_risk: bool, n_classes: int = 5
) -> str:
    with rasterio.open(input_path) as src:
        data = src.read(1).astype("float64")
        valid = (data != src.nodata) if src.nodata is not None else np.isfinite(data)
        values = data[valid]
        if not values.size:
            raise ValueError(f"{input_path} contains no valid pixels.")
        breaks = np.quantile(values, np.linspace(0, 1, n_classes + 1))
        classes = np.zeros(data.shape, dtype="uint8")
        for index in range(n_classes):
            in_bin = valid & (data >= breaks[index]) & (data <= breaks[index + 1])
            classes[in_bin] = index + 1 if higher_values_higher_risk else n_classes - index
        meta = src.meta.copy()
        meta.update(dtype="uint8", count=1, nodata=0, compress="lzw")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(classes, 1)
    print(f"[classify_risk] Wrote {out_path}")
    print(f"[classify_risk] Breaks: {[round(float(value), 2) for value in breaks]}")
    return out_path

