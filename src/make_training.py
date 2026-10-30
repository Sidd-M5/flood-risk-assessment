import os, numpy as np, rasterio, pandas as pd

SEED = 42
N_PER_CLASS = 20000
FLOOD_MIN_YEARS = 2                  # flooded in >= 2 of 13 years -> flood
BLOCK_DEG = 0.10                     # ~11 km spatial blocks
HARD_NEG = [(10, 5000), (15, 8000)]  # (max HAND m, max distance to river m): strict, then relaxed
TRAIN_YEARS = range(2014, 2023)      # 2014-2022
LATE_YEARS = range(2023, 2027)       # 2023-2026

D = "aligned/"                       # folder with the aligned rasters
MASK_PATTERN = "mask_{y}.tif"        # yearly masks (change the folder here if they are elsewhere)
OUT = "training_data.csv"
W, N, RES = 93.6, 28.1, 0.0003
FEATURES = ["elevation", "slope", "hand", "dist_river",
            "rain_jjas", "rain_max1d", "ndvi", "lulc"]
# jrc_occurrence is only used to exclude rivers. It is NOT a feature (leakage).

def read(name):
    with rasterio.open(f"{D}{name}.tif") as s:
        return s.read(1)

def sum_masks(years):
    tot, used = None, []
    for y in years:
        p = MASK_PATTERN.format(y=y)
        if not os.path.exists(p):
            print("   missing:", p)
            continue
        with rasterio.open(p) as s:
            m = s.read(1).astype("uint8")
        tot = m if tot is None else tot + m
        used.append(y)
    if tot is None:
        raise SystemExit(f"No yearly masks found for {list(years)}. Check MASK_PATTERN.")
    return tot, used

freq = read("flood_frequency")
freq_tr, used_tr = sum_masks(TRAIN_YEARS)
freq_late, used_late = sum_masks(LATE_YEARS)
print("train-period years:", used_tr, "| late-period years:", used_late)
print("consistency check, pixels where early + late != flood_frequency:",
      int(((freq_tr + freq_late) != freq).sum()))

dm = read("district_mask") == 1
jrc = read("jrc_occurrence")
land = dm & (jrc >= 0) & (jrc < 80)                 # inside districts, not permanent water

hand_a, dist_a = read("hand"), read("dist_river")
flood = land & (freq >= FLOOD_MIN_YEARS)
for hmax, dmax in HARD_NEG:
    hard = (hand_a >= 0) & (hand_a < hmax) & (dist_a >= 0) & (dist_a < dmax)
    nonflood = land & (freq == 0) & hard
    print(f"hard negatives (HAND<{hmax} m, dist<{dmax} m): {int(nonflood.sum())}")
    if nonflood.sum() >= N_PER_CLASS:
        break
del hand_a, dist_a, hard

print("candidate flood pixels:", int(flood.sum()), "| candidate non-flood pixels:", int(nonflood.sum()))

rng = np.random.default_rng(SEED)
n = min(N_PER_CLASS, int(flood.sum()), int(nonflood.sum()))
idx = np.concatenate([rng.choice(np.flatnonzero(flood), n, replace=False),
                      rng.choice(np.flatnonzero(nonflood), n, replace=False)])
label = np.concatenate([np.ones(n, int), np.zeros(n, int)])

rows, cols = np.unravel_index(idx, freq.shape)
lon = W + (cols + 0.5) * RES
lat = N - (rows + 0.5) * RES
block = (np.floor((lon - W) / BLOCK_DEG).astype(int) * 1000 +
         np.floor((N - lat) / BLOCK_DEG).astype(int))

df = pd.DataFrame({"row": rows, "col": cols, "lon": lon, "lat": lat, "label": label,
                   "block": block,
                   "flood_freq": freq[rows, cols],
                   "freq_2014_2022": freq_tr[rows, cols],
                   "freq_2023_2026": freq_late[rows, cols]})
del freq, freq_tr, freq_late, dm, jrc, land, flood, nonflood

for f in FEATURES:
    a = read(f)
    df[f] = a[rows, cols]
    del a

before = len(df)
df = df[(df[FEATURES] != -9999).all(axis=1)].reset_index(drop=True)
print(f"\nrows: {len(df)} (dropped {before - len(df)} with missing values)")
df.to_csv(OUT, index=False)

print("\nClass balance:\n", df["label"].value_counts().to_string())
print("\nFeature means by class (flood = 1):")
print(df.groupby("label")[FEATURES].mean().round(2).T.to_string())
print("\nspatial blocks:", df["block"].nunique())

print("\nTemporal split sizes:")
print("  train positives (flooded >= 2 times in 2014-2022):",
      int(((df.label == 1) & (df.freq_2014_2022 >= FLOOD_MIN_YEARS)).sum()))
print("  late positives (flooded at least once 2023-2026):",
      int(((df.label == 1) & (df.freq_2023_2026 >= 1)).sum()))
print("  negatives (never flooded):", int((df.label == 0).sum()))