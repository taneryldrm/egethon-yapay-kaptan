"""AIS izlerinden yaklaşık kıyı şeridi / kara maskesi çıkarır (v1.1 haritası gelene kadar).
Mantık: 53 günde hiçbir teknenin geçmediği hücre = kara. Sonuç: viewer/assets/land.png (yükseklik haritası) + land.json
"""
import json, os, glob
import numpy as np, pandas as pd
from scipy import ndimage
from PIL import Image

LAT0, LON0 = 41.10, 29.05
MLAT, MLON = 111132.0, 111320.0 * np.cos(np.radians(LAT0))
X0, X1, Y0, Y1 = -11000.0, 12000.0, -13000.0, 16000.0     # metre (doğu, kuzey)
CELL = 20.0
nx, ny = int((X1 - X0) / CELL), int((Y1 - Y0) / CELL)
cnt = np.zeros((ny, nx), np.int32)

files = sorted(glob.glob('data/processed/traffic/ais_*.parquet'))
for f in files:
    d = pd.read_parquet(f, columns=['track_id', 'ts', 'lat', 'lon']).sort_values(['track_id', 'ts'])
    x = ((d.lon.values - LON0) * MLON - X0) / CELL; y = ((d.lat.values - LAT0) * MLAT - Y0) / CELL
    tid, ts = d.track_id.values, d.ts.values
    ok = (tid[1:] == tid[:-1]) & (ts[1:] - ts[:-1] < 120)
    seg = np.hypot(x[1:] - x[:-1], y[1:] - y[:-1]) * CELL
    ok &= seg < 400
    i = np.where(ok)[0]
    # segmentleri hücre adımlarıyla örnekle
    n = np.maximum(1, np.ceil(seg[i] / (CELL * 0.7))).astype(int)
    rep = np.repeat(i, n); k = np.concatenate([np.arange(m) for m in n]) / np.repeat(n, n)
    px = x[rep] + (x[rep + 1] - x[rep]) * k; py = y[rep] + (y[rep + 1] - y[rep]) * k
    # tekil noktalar da
    px = np.concatenate([px, x]); py = np.concatenate([py, y])
    m = (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
    np.add.at(cnt, (py[m].astype(int), px[m].astype(int)), 1)
    print(os.path.basename(f), int(m.sum()))

water = cnt >= 2
water = ndimage.binary_closing(water, iterations=4)              # ~80 m boşlukları kapat
water = ndimage.binary_fill_holes(water)
lab, nl = ndimage.label(water); sizes = ndimage.sum(water, lab, range(1, nl + 1))
water = lab == (1 + int(np.argmax(sizes)))                       # en büyük su kütlesi
water = ndimage.binary_dilation(water, iterations=2)             # tekneler kıyıya ~40 m'den fazla yaklaşmaz
water = ndimage.gaussian_filter(water.astype(float), 3) > 0.5      # tırtıklı kenarı yumuşat
land = ~water
land = ndimage.binary_opening(land, iterations=2)                # ince kara çıkıntılarını temizle
# küçük kara adacıklarını sil (gürültü), büyükleri tut
lab, nl = ndimage.label(land); sizes = ndimage.sum(land, lab, range(1, nl + 1))
land = np.isin(lab, 1 + np.where(sizes >= 400)[0])               # ≥ 0.16 km²
dist = ndimage.distance_transform_edt(land) * CELL               # kıyıdan uzaklık (m)
rng = np.random.default_rng(7)
noise = ndimage.gaussian_filter(rng.standard_normal(land.shape), 25); noise /= noise.std()
noise2 = ndimage.gaussian_filter(rng.standard_normal(land.shape), 6); noise2 /= noise2.std()
h = np.where(land, 4 + (110 + 35 * noise) * (1 - np.exp(-dist / 700)) + 6 * noise2 * (1 - np.exp(-dist / 200)), -6)
h = np.clip(h, -6, 250)
img = np.flipud(((h + 10) / 260 * 65535).astype(np.uint16))     # satır 0 = kuzey
os.makedirs('viewer/assets', exist_ok=True)
hi, lo = (img >> 8).astype(np.uint8), (img & 255).astype(np.uint8)
urban = ndimage.gaussian_filter(rng.standard_normal(land.shape), 40); urban = urban / urban.std() > -0.6   # kentsel / orman bölgeleri
urban &= ~((np.arange(ny)[:, None] * CELL + Y0) > 9000) | (dist < 600)                         # kuzeyde ormanlık (Belgrad / Beykoz)
b = (np.minimum(127, dist / 20).astype(np.uint8) * 2 + urban.astype(np.uint8))
Image.fromarray(np.dstack([hi, lo, np.flipud(b)])).save('viewer/assets/land.png')
json.dump({'x0': X0, 'x1': X1, 'y0': Y0, 'y1': Y1, 'cell': CELL, 'nx': nx, 'ny': ny, 'hmin': -10, 'hrange': 260,
           'source': 'AIS-türetilmiş yaklaşık kıyı (v1.1 haritası ile değiştirilecek)'}, open('viewer/assets/land.json', 'w'))
Image.fromarray(np.flipud(np.where(land, 200, 40)).astype(np.uint8)).save('reports/land_mask.png')
print('kara oranı', land.mean().round(3), 'boyut', nx, ny)
