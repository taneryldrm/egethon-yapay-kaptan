"""Gerçek İstanbul coğrafyası -> görselleştirici varlıkları.
Girdiler (data/raw/geo):
  dem/*.tif           Copernicus DEM GLO-30 (ESA; deniz = 0 m)
  osm/Istanbul.osm.pbf OpenStreetMap (ODbL, © OpenStreetMap katkıcıları; BBBike özeti)
Çıktılar (viewer/assets):
  land.png/.json       20 m ızgara: R,G = yükseklik (16 bit), B = kıyıdan uzaklık/20*2 + kentsel biti
  outer.png/.json      200 m ızgara (çevre halkası)
  buildings.bin/.json  OSM bina tabanları (yerel metre, 0.5 m çözünürlük) + yükseklik + tip
  minarets.json        minare noktaları
Not: Kıyı şeridi DEM'den (deniz = 0) çıkar; AIS tahminine gerek kalmaz.
"""
import glob, json, os, re, math
import numpy as np, tifffile
from scipy import ndimage
from PIL import Image

LAT0, LON0 = 41.10, 29.05
MLAT, MLON = 111132.0, 111320.0 * math.cos(math.radians(LAT0))
X0, X1, Y0, Y1 = -11000.0, 12000.0, -13000.0, 16000.0
CELL = 20.0
OUT = 'viewer/assets'; os.makedirs(OUT, exist_ok=True)

# ---------- DEM mozaiği ----------
tiles = {}
for f in glob.glob('data/raw/geo/dem/*.tif'):
    m = re.search(r'N(\d+)_00_E(\d+)_00', f); tiles[(int(m[1]), int(m[2]))] = tifffile.imread(f).astype(np.float32)
lats, lons = sorted({k[0] for k in tiles}), sorted({k[1] for k in tiles})
n = 3600
dem = np.zeros((n * len(lats), n * len(lons)), np.float32)
for (la, lo), a in tiles.items():
    r = (lats[-1] - la) * n; c = (lo - lons[0]) * n
    dem[r:r + n, c:c + n] = a[:n, :n]
LAT_TOP, LON_LEFT = lats[-1] + 1, lons[0]
def sample(lat, lon, order=1):
    r = (LAT_TOP - lat) * n - 0.5; c = (lon - LON_LEFT) * n - 0.5
    return ndimage.map_coordinates(dem, [r, c], order=order, mode='nearest')

def grid(x0, x1, y0, y1, cell):
    nx, ny = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    xs = x0 + (np.arange(nx) + 0.5) * cell; ys = y1 - (np.arange(ny) + 0.5) * cell   # satır 0 = kuzey
    X, Y = np.meshgrid(xs, ys)
    return nx, ny, X, Y

def heightfield(x0, x1, y0, y1, cell, smooth):
    nx, ny, X, Y = grid(x0, x1, y0, y1, cell)
    h = sample(LAT0 + Y / MLAT, LON0 + X / MLON).reshape(ny, nx)
    water = h <= 0.25
    water = ndimage.binary_opening(water, iterations=1) | (h <= 0.0)
    # deniz ile bağlantılı su (iç göl / baraj DEM'de düz ama 0 değil, sorun değil)
    land = ~water
    hs = ndimage.gaussian_filter(np.where(land, h, 0), smooth) / np.maximum(ndimage.gaussian_filter(land.astype(np.float32), smooth), 1e-3)
    hs = np.where(land, np.maximum(hs, 1.5), -8.0)
    return nx, ny, hs, land, X, Y

def save_height(path, hs, extra, meta):
    v = np.clip((hs - meta['hmin']) / meta['hrange'], 0, 1)
    q = (v * 65535).astype(np.uint16)
    Image.fromarray(np.dstack([(q >> 8).astype(np.uint8), (q & 255).astype(np.uint8), extra.astype(np.uint8)])).save(path)

nx, ny, H, land, X, Y = heightfield(X0, X1, Y0, Y1, CELL, 1.2)
dist = ndimage.distance_transform_edt(land) * CELL
rng = np.random.default_rng(7)
urban = np.ones_like(land)            # kentsel/orman ayrımı artık uydu görüntüsünden (viewer) – bit korunuyor
B = np.minimum(127, dist / 20).astype(np.uint8) * 2 + urban.astype(np.uint8)
meta = {'x0': X0, 'x1': X1, 'y0': Y0, 'y1': Y1, 'cell': CELL, 'nx': nx, 'ny': ny, 'hmin': -10, 'hrange': 560,
        'source': 'Copernicus DEM GLO-30 (ESA) – deniz=0 m ile kıyı', 'sat': 'sat.jpg',
        'attribution': 'Yükseklik: Copernicus DEM © ESA · Uydu: Sentinel-2 cloudless 2016 – s2maps.eu, EOX IT Services GmbH (Copernicus Sentinel verisi) · Binalar: © OpenStreetMap katkıcıları (ODbL)'}
save_height(f'{OUT}/land.png', H, B, meta); json.dump(meta, open(f'{OUT}/land.json', 'w'))
print('ince ızgara', nx, ny, 'kara', land.mean().round(3), 'maks yükseklik', H.max().round(1))

PAD = 26000.0
onx, ony, OH, oland, _, _ = heightfield(X0 - PAD, X1 + PAD, Y0 - PAD, Y1 + PAD, 200.0, 0.6)
ometa = {'x0': X0 - PAD, 'x1': X1 + PAD, 'y0': Y0 - PAD, 'y1': Y1 + PAD, 'cell': 200.0, 'nx': onx, 'ny': ony, 'hmin': -10, 'hrange': 560}
save_height(f'{OUT}/outer.png', OH, np.zeros_like(OH), ometa); json.dump(ometa, open(f'{OUT}/outer.json', 'w'))
print('dış ızgara', onx, ony)
Image.fromarray(np.where(land, 200, 40).astype(np.uint8)).save('reports/land_mask_dem.png')

# ---------- OSM binaları ----------
import osmium
from shapely.geometry import Polygon

def d_at(x, y):
    i = int((x - X0) / CELL); j = int((Y1 - y) / CELL)
    if 0 <= i < nx and 0 <= j < ny: return dist[j, i]
    return -1

def num(s):
    if not s: return None
    m = re.match(r'\s*([0-9]+(?:[.,][0-9]+)?)', s)
    return float(m[1].replace(',', '.')) if m else None

TYPE = {'house': 1, 'detached': 1, 'semidetached_house': 1, 'residential': 2, 'apartments': 2, 'mosque': 3, 'industrial': 4,
        'warehouse': 4, 'hangar': 4, 'church': 5, 'palace': 10, 'castle': 5, 'school': 6, 'university': 6, 'hospital': 6,
        'commercial': 7, 'office': 7, 'retail': 7, 'hotel': 7, 'roof': 8, 'shed': 9, 'garage': 9, 'garages': 9, 'kiosk': 9}

HISAR = [(511, -1694, 260), (1428, -1990, 200), (3775, 8732, 200), (5119, 15292, 150)]   # Rumeli/Anadolu Hisarı, Yoros, Rumeli Feneri kalesi
def near_hisar(x, y): return any(math.hypot(x - a, y - b) < r for a, b, r in HISAR)
SKIP_NAMES = re.compile(r'Galata Kulesi|Kız Kulesi')
class H_(osmium.SimpleHandler):
    def __init__(s):
        super().__init__(); s.B = []; s.minarets = []; s.walls = []; s.towers = []; s.lights = []; s.castles = []; s.named = []
    def node(s, nd):
        t = nd.tags
        x, y = (nd.location.lon - LON0) * MLON, (nd.location.lat - LAT0) * MLAT
        if not (X0 < x < X1 and Y0 < y < Y1): return
        if t.get('man_made') == 'minaret' or t.get('tower:type') == 'minaret' or t.get('building') == 'minaret':
            s.minarets.append([round(x, 1), round(y, 1), num(t.get('height')) or 0, 1.6])
        if t.get('man_made') == 'lighthouse': s.lights.append([round(x, 1), round(y, 1), num(t.get('height')) or 15, t.get('name', '')])
    def way(s, w):
        t = w.tags
        if t.get('barrier') in ('wall', 'city_wall') or t.get('historic') in ('citywalls', 'city_wall'):
            try: p = [((n.lon - LON0) * MLON, (n.lat - LAT0) * MLAT) for n in w.nodes]
            except Exception: return
            if len(p) > 1 and near_hisar(*p[0]): s.walls.append([[round(x, 1), round(y, 1)] for x, y in p])
    def area(s, a):
        t = a.tags; b = t.get('building') or t.get('building:part')
        if not b or b == 'no': return
        nm = t.get('name', '')
        if t.get('tower:type') == 'minaret' or b == 'minaret' or SKIP_NAMES.search(nm) or b == 'castle' or \
           (t.get('historic') in ('castle', 'ruins') and 'Saray' not in nm) or (t.get('tower:type') == 'defensive') or \
           (t.get('man_made') == 'tower' and t.get('height') and num(t.get('height')) and num(t.get('height')) > 40 and b in ('yes', 'tower')):
            try:
                ring = next(iter(a.outer_rings())); p = [((n.lon - LON0) * MLON, (n.lat - LAT0) * MLAT) for n in ring]
            except Exception: return
            cx, cy = sum(x for x, _ in p) / len(p), sum(y for _, y in p) / len(p)
            if not (X0 < cx < X1 and Y0 < cy < Y1): return
            ar = abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p)))) / 2
            hgt = num(t.get('height'))
            if t.get('tower:type') == 'minaret' or b == 'minaret': s.minarets.append([round(cx, 1), round(cy, 1), hgt or 0, round(max(1.4, min(3.5, math.sqrt(ar / math.pi))), 2)])
            elif SKIP_NAMES.search(nm): s.named.append([nm, round(cx, 1), round(cy, 1), hgt or 0, round(ar)])
            elif t.get('tower:type') == 'defensive' or t.get('man_made') == 'tower': s.towers.append([round(cx, 1), round(cy, 1), round(math.sqrt(ar / math.pi), 1), hgt or 20])
            else: s.castles.append({'name': nm, 'ring': [[round(x, 1), round(y, 1)] for x, y in p], 'area': round(ar)})
            return
        try:
            for ring in a.outer_rings():
                pts = [((nd.lon - LON0) * MLON, (nd.lat - LAT0) * MLAT) for nd in ring]
                if len(pts) < 4: continue
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                if not (X0 + 50 < cx < X1 - 50 and Y0 + 50 < cy < Y1 - 50): continue
                d = d_at(cx, cy)
                hgt = num(t.get('height')); lv = num(t.get('building:levels'))
                if d < 0: continue
                if d > 3200 and not (hgt and hgt > 60) and not (lv and lv > 18) and b != 'mosque': continue
                if b != 'mosque' and (t.get('historic') or t.get('building') == 'palace' or re.search(r'Saray|Kasr|Köşk|Yalı', nm)) and \
                   (t.get('tourism') or t.get('historic') or b == 'palace'): b = 'palace'
                if b == 'church' and t.get('historic') == 'church' and 'Ayasofya' in nm: b = 'mosque'
                s.B.append((pts, b, hgt, lv, nm, a.id, d))
        except Exception:
            pass

h = H_()
h.apply_file('data/raw/geo/osm/Istanbul.osm.pbf', locations=True, idx='flex_mem')
print('OSM bina adayı', len(h.B), 'minare', len(h.minarets))

nv, tp, hh, co, names = [], [], [], [], {}
rs = np.random.default_rng(3)
for pts, b, hgt, lv, name, oid, d in h.B:
    poly = Polygon(pts)
    if not poly.is_valid: poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type != 'Polygon' or poly.area < 20: continue
    poly = poly.simplify(0.6, preserve_topology=True)
    c = list(poly.exterior.coords)[:-1]
    if len(c) < 3: continue
    if len(c) > 250: c = list(poly.simplify(3).exterior.coords)[:-1][:250]
    ty = TYPE.get(b, 0)
    if hgt is None:
        if lv is not None: hgt = lv * 3.1 + 1.5
        else:
            u = ((oid * 2654435761) % 1000) / 1000
            hgt = {1: 6 + 4 * u, 3: 14, 10: 16 + 4 * u, 4: 8 + 6 * u, 5: 14 + 8 * u, 6: 12 + 6 * u, 7: 14 + 18 * u, 8: 5, 9: 3.5}.get(ty, 12 + 12 * u if poly.area > 120 else 7 + 5 * u)
    hgt = float(min(max(hgt, 3), 400))
    nv.append(len(c)); tp.append(ty); hh.append(int(hgt * 10))
    for x, y in c: co += [int(round(x * 2)), int(round(y * 2))]
    if ty in (3, 5) and name: names[len(nv) - 1] = name
N = len(nv)
nv = np.array(nv, np.uint8); tp = np.array(tp, np.uint8); hh = np.array(np.minimum(hh, 65535), np.uint16); co = np.array(co, np.int16)
with open(f'{OUT}/buildings.bin', 'wb') as f:
    f.write(nv.tobytes()); f.write(tp.tobytes())
    if (2 * N) % 2: pass
    f.write(hh.tobytes()); f.write(co.tobytes())
json.dump({'count': N, 'coords': int(len(co) // 2), 'scale': 0.5, 'layout': 'nv:u8[N], type:u8[N], h_dm:u16[N], xy:i16[2*sum(nv)]',
           'types': {v: k for k, v in TYPE.items()}, 'mosques': names}, open(f'{OUT}/buildings.json', 'w'), ensure_ascii=False)
json.dump(h.minarets, open(f'{OUT}/minarets.json', 'w'))
json.dump({'minarets': h.minarets, 'walls': h.walls, 'towers': h.towers, 'lighthouses': h.lights, 'castles': h.castles, 'named': h.named},
          open(f'{OUT}/landmarks.json', 'w'), ensure_ascii=False)
print('simge: minare', len(h.minarets), 'sur', len(h.walls), 'kule', len(h.towers), 'fener', len(h.lights), 'kale', [c['name'] for c in h.castles], h.named)
print('bina', N, 'köşe', len(co) // 2, 'MB', round(os.path.getsize(f'{OUT}/buildings.bin') / 1e6, 1),
      'cami', int((tp == 3).sum()), 'yükseklik medyan', np.median(hh) / 10)
