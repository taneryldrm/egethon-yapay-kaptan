"""Sentinel-2 cloudless 2016 (EOX, CC BY 4.0) uydu karolarını indirir ve tek görüntüde birleştirir.
Atıf: Sentinel-2 cloudless – https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016)"""
import math, os, time, io, sys, urllib.request
from PIL import Image
Z = 15
LAT0, LON0 = 41.10, 29.05
MLAT, MLON = 111132.0, 111320.0 * math.cos(math.radians(LAT0))
X0, X1, Y0, Y1 = -11000.0, 12000.0, -13000.0, 16000.0
lon0, lon1 = LON0 + X0 / MLON, LON0 + X1 / MLON; lat0, lat1 = LAT0 + Y0 / MLAT, LAT0 + Y1 / MLAT
def tx(lon): return (lon + 180) / 360 * 2**Z
def ty(lat): r = math.radians(lat); return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2**Z
xa, xb = int(tx(lon0)), int(tx(lon1)); ya, yb = int(ty(lat1)), int(ty(lat0))
out = 'data/raw/geo/s2/tiles'; os.makedirs(out, exist_ok=True)
n = (xb - xa + 1) * (yb - ya + 1); print('karo', n, xa, xb, ya, yb)
mosaic = Image.new('RGB', ((xb - xa + 1) * 256, (yb - ya + 1) * 256))
k = 0
for y in range(ya, yb + 1):
    for x in range(xa, xb + 1):
        f = f'{out}/{Z}_{y}_{x}.jpg'
        if not os.path.exists(f):
            req = urllib.request.Request(f'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{Z}/{y}/{x}.jpg',
                                         headers={'User-Agent': 'egethon-viewer/0.1'})
            for a in range(3):
                try: open(f, 'wb').write(urllib.request.urlopen(req, timeout=30).read()); break
                except Exception as e: time.sleep(2)
            time.sleep(0.05)
        try: mosaic.paste(Image.open(f).convert('RGB'), ((x - xa) * 256, (y - ya) * 256))
        except Exception: pass
        k += 1
        if k % 200 == 0: print(k, '/', n, flush=True)
# Web-Mercator mozaiği -> yerel metre ızgarası (land.json ile aynı kapsama), 8 m/piksel
RES = 8.0; W, H = int((X1 - X0) / RES), int((Y1 - Y0) / RES)
import numpy as np
xs = X0 + (np.arange(W) + 0.5) * RES; ys = Y1 - (np.arange(H) + 0.5) * RES
lon = LON0 + xs / MLON; lat = LAT0 + ys / MLAT
px = ((lon + 180) / 360 * 2**Z - xa) * 256
r = np.radians(lat); py = ((1 - np.log(np.tan(r) + 1 / np.cos(r)) / math.pi) / 2 * 2**Z - ya) * 256
M = np.asarray(mosaic)
img = M[np.clip(py.astype(int), 0, M.shape[0] - 1)[:, None], np.clip(px.astype(int), 0, M.shape[1] - 1)[None, :]]
os.makedirs('viewer/assets', exist_ok=True)
Image.fromarray(img).save('viewer/assets/sat.jpg', quality=88)
print('sat.jpg', W, H)
