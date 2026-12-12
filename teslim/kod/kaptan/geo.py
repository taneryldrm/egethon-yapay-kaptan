"""Koordinat dönüşümleri ve orta hat (centerline) üzerine izdüşüm.

Yerel düzlem: orijin 41.10 N, 29.05 E; x doğu, y kuzey, metre.
Orta hat koordinatları: s = hat boyunca ilerleme (m, güney kapısından),
                        d = hattan yanal sapma (m, seyir yönüne göre + sancak/sağ).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

LAT0, LON0 = 41.10, 29.05
M_PER_DEG_LAT = 111_132.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(LAT0))
KN = 0.514444  # m/s


def to_xy(lat, lon):
    return (np.asarray(lon) - LON0) * M_PER_DEG_LON, (np.asarray(lat) - LAT0) * M_PER_DEG_LAT


def to_latlon(x, y):
    return LAT0 + np.asarray(y) / M_PER_DEG_LAT, LON0 + np.asarray(x) / M_PER_DEG_LON


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


class Centerline:
    """Yoğun örneklenmiş (ds ~ 5 m) orta hat; (x, y) <-> (s, d) dönüşümü."""

    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        seg = np.hypot(np.diff(self.x), np.diff(self.y))
        self.s = np.r_[0.0, np.cumsum(seg)]
        tx, ty = np.gradient(self.x), np.gradient(self.y)
        n = np.hypot(tx, ty)
        self.tx, self.ty = tx / n, ty / n
        self.heading = np.degrees(np.arctan2(self.tx, self.ty)) % 360
        self.length = self.s[-1]
        self._tree = cKDTree(np.c_[self.x, self.y])

    def project(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        _, i = self._tree.query(np.c_[x, y])
        dx, dy = x - self.x[i], y - self.y[i]
        along = dx * self.tx[i] + dy * self.ty[i]
        d = dx * self.ty[i] - dy * self.tx[i]          # sağ normal = (ty, -tx)
        return self.s[i] + along, d

    def to_xy(self, s, d):
        s = np.asarray(s, float)
        x = np.interp(s, self.s, self.x); y = np.interp(s, self.s, self.y)
        tx = np.interp(s, self.s, self.tx); ty = np.interp(s, self.s, self.ty)
        n = np.hypot(tx, ty); tx, ty = tx / n, ty / n
        d = np.asarray(d, float)
        return x + d * ty, y - d * tx

    def heading_at(self, s):
        tx = np.interp(s, self.s, self.tx); ty = np.interp(s, self.s, self.ty)
        return np.degrees(np.arctan2(tx, ty)) % 360

    def save(self, path):
        lat, lon = to_latlon(self.x, self.y)
        pd.DataFrame({"s_m": self.s, "x_m": self.x, "y_m": self.y, "lat": lat, "lon": lon,
                      "heading": self.heading}).to_csv(path, index=False)

    @classmethod
    def load(cls, path):
        df = pd.read_csv(path)
        return cls(df.x_m.values, df.y_m.values)


def resample_polyline(x, y, ds):
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.r_[0.0, np.cumsum(seg)]
    keep = np.r_[True, seg > 1e-6]
    s, x, y = s[keep], x[keep], y[keep]
    sn = np.arange(0.0, s[-1], ds)
    return np.interp(sn, s, x), np.interp(sn, s, y)


def default_paths(root: Path | None = None):
    root = root or Path(__file__).resolve().parents[1]
    return {"root": root, "processed": root / "data" / "processed", "model": root / "data" / "model"}
