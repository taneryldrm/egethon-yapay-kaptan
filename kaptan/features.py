"""Kaptanın 'gördüğü' durum -> sayısal özellikler. Hem eğitim verisi üretiminde hem de
simülasyonda (öğrenen kaptan) AYNI fonksiyon kullanılır.

Koordinatlar orta hat çerçevesinde: s (ilerleme, m), d (yanal, m, kuzeye giden için + sancak).
Diğer gemiler yönlerine göre sınıflanır: aynı yön (|Δψ|<45°), karşı yön (>135°), kesişen (arada).
"""
import numpy as np

from .geo import wrap180
from .risk import cpa_tcpa, velocity

FEATURES = [
    # kendi gemi / referans
    "s", "d", "e_d", "e_v", "v", "v_ref", "d_ref", "v_ref_ahead", "dv_ref_ahead", "hrel", "L", "draft",
    "lane_lo", "lane_hi",
    # önde aynı yön
    "as_ds", "as_dd", "as_dv", "as_L",
    # arkada aynı yön (bizi sollayabilecek)
    "bs_ds", "bs_dd", "bs_dv",
    # önde karşıdan gelen
    "ao_ds", "ao_dd", "ao_v", "ao_L",
    # kesişen
    "cr_dist", "cr_ds", "cr_dd", "cr_cpa", "cr_tcpa", "cr_L",
    # genel
    "cpa_min", "tcpa_min", "n_large_1km", "n_small_500m",
]


class FeatureBuilder:
    def __init__(self, centerline, prof_s, d_ref, v_ref, lane_lo, lane_hi, length, draft):
        self.cl = centerline
        self.ps, self.d_ref, self.v_ref = np.asarray(prof_s), np.asarray(d_ref), np.asarray(v_ref)
        self.lane_lo, self.lane_hi = np.asarray(lane_lo), np.asarray(lane_hi)
        self.L, self.draft = float(length), float(draft)

    def ref_at(self, s):
        return (float(np.interp(s, self.ps, self.d_ref)), float(np.interp(s, self.ps, self.v_ref)))

    def build(self, x, y, heading, cog, sog, snap):
        f = dict.fromkeys(FEATURES, np.nan)
        s, d = self.cl.project([x], [y]); s, d = float(s[0]), float(d[0])
        d_ref, v_ref = self.ref_at(s)
        v_ahead = float(np.interp(s + 1000, self.ps, self.v_ref))
        f.update(s=s, d=d, e_d=d - d_ref, e_v=sog - v_ref, v=sog, v_ref=v_ref, d_ref=d_ref,
                 v_ref_ahead=v_ahead, dv_ref_ahead=v_ahead - v_ref,
                 hrel=float(wrap180(heading - self.cl.heading_at(s))), L=self.L, draft=self.draft,
                 lane_lo=float(np.interp(s, self.ps, self.lane_lo)) - d,
                 lane_hi=float(np.interp(s, self.ps, self.lane_hi)) - d)
        n = len(snap["x"])
        if n == 0:
            f.update(n_large_1km=0, n_small_500m=0)
            return f
        dist = np.hypot(snap["x"] - x, snap["y"] - y)
        large = snap["large"].astype(bool)
        moving = snap["sog"] > 1.0
        f["n_small_500m"] = int(((~large) & moving & (dist < 500)).sum())
        f["n_large_1km"] = int((large & (dist < 1000)).sum())
        m = large & (dist < 5000)
        if not m.any():
            return f
        X, Y, H, V, C, Lo = (snap[k][m] for k in ("x", "y", "heading", "sog", "cog", "L"))
        dist = dist[m]
        so, do = self.cl.project(X, Y)
        rel = np.abs(wrap180(H - self.cl.heading_at(so)))
        v_along = V * np.cos(np.radians(rel))
        ds, dd = so - s, do - d
        same, opp = rel < 45, rel > 135
        cross = ~same & ~opp
        v_own_along = sog * np.cos(np.radians(f["hrel"]))

        def nearest(mask):
            if not mask.any():
                return None
            i = np.where(mask)[0]
            return i[np.argmin(np.abs(ds[i]))]

        j = nearest(same & (ds > 0) & (ds < 3000))
        if j is not None:
            f.update(as_ds=ds[j], as_dd=dd[j], as_dv=v_along[j] - v_own_along, as_L=Lo[j])
        j = nearest(same & (ds <= 0) & (ds > -2000))
        if j is not None:
            f.update(bs_ds=ds[j], bs_dd=dd[j], bs_dv=v_along[j] - v_own_along)
        j = nearest(opp & (ds > -200) & (ds < 4000))
        if j is not None:
            f.update(ao_ds=ds[j], ao_dd=dd[j], ao_v=-v_along[j], ao_L=Lo[j])
        vx0, vy0 = velocity(sog, cog)
        vx, vy = velocity(V, C)
        cpa, tcpa = cpa_tcpa(x, y, vx0, vy0, X, Y, vx, vy)
        if cross.any():
            i = np.where(cross & (dist < 3000))[0]
            if len(i):
                j = i[np.argmin(dist[i])]
                f.update(cr_dist=dist[j], cr_ds=ds[j], cr_dd=dd[j], cr_cpa=cpa[j], cr_tcpa=tcpa[j], cr_L=Lo[j])
        fut = (tcpa > 0) & (tcpa < 600)
        if fut.any():
            k = np.argmin(np.where(fut, cpa, np.inf))
            f.update(cpa_min=cpa[k], tcpa_min=tcpa[k])
        return f
