"""Kara / sığ su girdileri (eğitimde ve koşuda aynı fonksiyon).

Yasak alan = resmî harita_kontrol.py tanımı: kara (LNDARE) + en derin değeri <= 10 m derinlik alanı (DEPARE).
10 m'lik ızgaraya bir kez çevrilir (kara_izgara.npz). Gemiden rotasına göre 7 yöne (-90 ... +90°) 2000 m'ye kadar
ışın atılır; ilk yasak hücreye uzaklık (m) girdi olur. Koordinat: kaptan.geo.to_xy (politika modeliyle aynı düzlem).
"""
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
KOD = KOK.parents[1] / "teslim" / "kod"
sys.path[:0] = [str(KOD)]

ACILAR = (-90, -45, -20, 0, 20, 45, 90)
KARA_OZELLIKLER = [f"kara_{'m' if a < 0 else 'p'}{abs(a)}" for a in ACILAR] + ["kara_min"]
MENZIL, ADIM, HUCRE = 2000.0, 20.0, 10.0
_IZ = {}


def izgara():
    if "g" in _IZ:
        return _IZ["g"]
    yol = KOK / "kara_izgara.npz"
    if not yol.exists():
        import shapely
        from harita_kontrol import HaritaKontrol
        from kaptan.geo import to_xy
        H = HaritaKontrol(KOD.parent / "veri")
        yasak = shapely.union_all([H.kara, H.sig_su])
        x0, y0 = to_xy(40.95, 28.93); x1, y1 = to_xy(41.29, 29.20)
        xs = np.arange(float(x0), float(x1), HUCRE); ys = np.arange(float(y0), float(y1), HUCRE)
        from kaptan.geo import to_latlon
        X, Y = np.meshgrid(xs + HUCRE / 2, ys + HUCRE / 2)
        la, lo = to_latlon(X, Y)
        M = shapely.contains_xy(yasak, lo.ravel(), la.ravel()).reshape(X.shape)
        np.savez_compressed(yol, M=M, x0=xs[0], y0=ys[0])
    z = np.load(yol)
    _IZ["g"] = (z["M"], float(z["x0"]), float(z["y0"]))
    return _IZ["g"]


def kara_ozellik(x, y, cog):
    """x, y (m, kaptan.geo düzlemi), cog (°) dizileri -> (N, 8): 7 yöne yasak alana uzaklık + en küçüğü."""
    M, x0, y0 = izgara()
    x, y, cog = (np.atleast_1d(np.asarray(v, float)) for v in (x, y, cog))
    r = np.arange(ADIM, MENZIL + 1e-6, ADIM)
    out = np.empty((len(x), len(ACILAR) + 1))
    for k, a in enumerate(ACILAR):
        th = np.radians(cog + a)[:, None]
        px = x[:, None] + r[None, :] * np.sin(th); py = y[:, None] + r[None, :] * np.cos(th)
        i = np.floor((py - y0) / HUCRE).astype(int); j = np.floor((px - x0) / HUCRE).astype(int)
        icerde = (i >= 0) & (i < M.shape[0]) & (j >= 0) & (j < M.shape[1])
        vur = np.zeros_like(icerde)
        vur[icerde] = M[i[icerde], j[icerde]]
        ilk = np.where(vur.any(axis=1), r[np.argmax(vur, axis=1)], MENZIL)
        out[:, k] = ilk
    out[:, -1] = out[:, :-1].min(axis=1)
    return out
