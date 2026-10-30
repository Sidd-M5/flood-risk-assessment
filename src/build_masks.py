import csv, io, sys, time, collections, requests, numpy as np, rasterio
from PIL import Image
from rasterio.transform import from_origin

ONLY = sys.argv[1] if len(sys.argv) > 1 else None
URL = "https://bhuvan-gp1.nrsc.gov.in/bhuvan/wms"
W, S, E, N = 93.6, 26.6, 95.6, 28.1
RES = 0.0003                                   # ~33 m
TILE = 1000
nx, ny = int((E - W) / RES), int((N - S) / RES)
H = {"User-Agent": "Mozilla/5.0"}

def flood_mask(layer):
    m = np.zeros((ny, nx), "uint8")
    for r0 in range(0, ny, TILE):
        for c0 in range(0, nx, TILE):
            w, h = min(TILE, nx - c0), min(TILE, ny - r0)
            minx, maxy = W + c0 * RES, N - r0 * RES
            p = dict(LAYERS=layer, TRANSPARENT="TRUE", SERVICE="WMS", VERSION="1.1.1",
                     REQUEST="GetMap", STYLES="", FORMAT="image/png", SRS="EPSG:4326",
                     BBOX=f"{minx},{maxy - h*RES},{minx + w*RES},{maxy}", WIDTH=w, HEIGHT=h)
            ok = False
            for _ in range(3):
                try:
                    x = requests.get(URL, params=p, headers=H, timeout=120)
                    if x.headers.get("Content-Type", "").startswith("image"):
                        a = np.array(Image.open(io.BytesIO(x.content)).convert("RGBA"))
                        m[r0:r0+h, c0:c0+w] = ((a[..., 3] > 0) & (a[..., 0] < 100) &
                                               (a[..., 1] > 180) & (a[..., 2] > 180))
                        ok = True
                        break
                except requests.RequestException:
                    time.sleep(3)
            if not ok:
                print("   WARNING: tile failed", layer, r0, c0, flush=True)
            time.sleep(0.2)
    return m

def save(arr, name):
    with rasterio.open(name, "w", driver="GTiff", height=ny, width=nx, count=1,
                       dtype=arr.dtype, crs="EPSG:4326",
                       transform=from_origin(W, N, RES, RES), compress="lzw") as d:
        d.write(arr, 1)

years = collections.defaultdict(list)
for r in csv.DictReader(open("selected_layers.csv")):
    years[r["year"]].append(r["layer"])

freq = np.zeros((ny, nx), "uint8")
for y in sorted(years):
    if ONLY and y != ONLY:
        continue
    union = np.zeros((ny, nx), "uint8")
    for layer in years[y]:
        print(y, layer, flush=True)
        union = np.maximum(union, flood_mask(layer))
    save(union, f"mask_{y}.tif")
    freq += union
    print(f"  saved mask_{y}.tif, flooded px: {int(union.sum())}", flush=True)

if not ONLY:
    save(freq, "flood_frequency.tif")
print("done")