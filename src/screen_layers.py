import csv, io, time, requests, numpy as np
from PIL import Image

W, S, E, N = 93.6, 26.6, 95.6, 28.1          # approx. Lakhimpur + Dhemaji
WIDTH, HEIGHT = 400, 300                     # low res, just for screening
H = {"User-Agent": "Mozilla/5.0"}
ENDPOINTS = ["https://bhuvan-gp1.nrsc.gov.in/bhuvan/wms"]   # direct GeoServer first

rows = list(csv.DictReader(open("assam_layers_all.csv")))
out = []
for i, row in enumerate(rows, 1):
    layer = row["layer"]
    urls = ENDPOINTS + [row["endpoint"]]
    painted = cyan = -1
    for u in urls:
        p = dict(LAYERS=layer, TRANSPARENT="TRUE", SERVICE="WMS", VERSION="1.1.1",
                 REQUEST="GetMap", STYLES="", FORMAT="image/png", SRS="EPSG:4326",
                 BBOX=f"{W},{S},{E},{N}", WIDTH=WIDTH, HEIGHT=HEIGHT)
        try:
            r = requests.get(u, params=p, headers=H, timeout=90)
            if r.headers.get("Content-Type", "").startswith("image"):
                a = np.array(Image.open(io.BytesIO(r.content)).convert("RGBA"))
                painted = int((a[..., 3] > 0).sum())
                cyan = int(((a[..., 3] > 0) & (a[..., 0] < 100) &
                            (a[..., 1] > 180) & (a[..., 2] > 180)).sum())
                break
        except requests.RequestException:
            time.sleep(2)
    year = layer.split("_")[1]
    out.append((year, layer, painted, cyan))
    print(i, len(rows), layer, painted, cyan)
    time.sleep(0.3)

with open("screening.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["year", "layer", "painted_px", "cyan_px"]); w.writerows(out)
print("saved screening.csv")