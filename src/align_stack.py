import os, numpy as np, rasterio
from rasterio.transform import from_origin

W, N, RES = 93.6, 28.1, 0.0003
NX, NY = 6666, 5000                       # size of flood_frequency.tif
names = ["elevation", "slope", "hand", "dist_river", "river_density", "rain_jjas",
         "rain_max1d", "ndvi", "lulc", "jrc_occurrence", "district_mask"]
os.makedirs("aligned", exist_ok=True)
tf = from_origin(W, N, RES, RES)

def write(arr, name, nodata):
    with rasterio.open(f"aligned/{name}.tif", "w", driver="GTiff", height=NY, width=NX, count=1,
                       dtype="float32", crs="EPSG:4326", transform=tf,
                       nodata=nodata, compress="lzw") as d:
        d.write(arr, 1)

# flood frequency (already the right size)
with rasterio.open("flood_frequency.tif") as s:
    write(s.read(1).astype("float32"), "flood_frequency", -9999)

for n in names:
    with rasterio.open(f"{n}.tif") as s:
        a = s.read(1).astype("float32")
        c0 = int(round((s.transform.c - W) / RES))
        r0 = int(round((N - s.transform.f) / RES))
    fill = 0 if n == "district_mask" else -9999
    out = np.full((NY, NX), fill, "float32")
    r1, c1 = min(NY, r0 + a.shape[0]), min(NX, c0 + a.shape[1])
    out[r0:r1, c0:c1] = a[:r1 - r0, :c1 - c0]
    if n == "district_mask":
        out = (out == 1).astype("float32")
    write(out, n, -9999)
    print(f"{n:15s} offset(row,col)=({r0},{c0})  ->  aligned/{n}.tif")

# sanity check inside the two districts
with rasterio.open("aligned/district_mask.tif") as s: dm = s.read(1) == 1
print("\npixels inside districts:", int(dm.sum()), f"({dm.mean()*100:.1f}% of the grid)")
for n in ["flood_frequency"] + names[:-1]:
    with rasterio.open(f"aligned/{n}.tif") as s: a = s.read(1)[dm]
    ok = a != -9999
    print(f"{n:15s} valid {ok.mean()*100:5.1f}%  min {a[ok].min():10.2f}  mean {a[ok].mean():10.2f}  max {a[ok].max():10.2f}")