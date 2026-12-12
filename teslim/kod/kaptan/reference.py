"""Örnek rota ve hız profili.

Model dosyası (data/model/profiles.npz):
  s_grid           : (M,) ilerleme ızgarası (m)
  D, V, H, R, T    : (N, M) geçiş başına yanal sapma (m), hız (kn),
                     pruvanın orta hatta göre açısı (°), dönüş hızı (°/dk), geçen süre (s)
  length, beam, draft, transit_id, t_in

Kullanım:
  ref = ReferenceModel.load()
  prof = ref.profile_for(length=183, draft=11.0, beam=32)   # kNN profili
  prof["d"], prof["v"], prof["d_lo"], prof["d_hi"] ...
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geo import Centerline, default_paths

SIZE_CLASSES = [("kucuk", 0, 150), ("orta", 150, 220), ("buyuk", 220, 1000)]


def size_class(length):
    for name, lo, hi in SIZE_CLASSES:
        if lo <= length < hi:
            return name
    return SIZE_CLASSES[-1][0]


@dataclass
class ReferenceModel:
    centerline: Centerline
    s_grid: np.ndarray
    D: np.ndarray
    V: np.ndarray
    H: np.ndarray
    R: np.ndarray
    T: np.ndarray
    length: np.ndarray
    beam: np.ndarray
    draft: np.ndarray
    transit_id: np.ndarray

    # özellik ölçekleri: 50 m boy farkı ~ 2.5 m su çekimi farkı ~ 10 m en farkı
    SCALES = {"length": 50.0, "draft": 2.5, "beam": 10.0}

    @classmethod
    def load(cls, model_dir: Path | None = None):
        model_dir = Path(model_dir or default_paths()["model"])
        z = np.load(model_dir / "profiles.npz", allow_pickle=True)
        cl = Centerline.load(model_dir / "centerline.csv")
        return cls(cl, z["s_grid"], z["D"], z["V"], z["H"], z["R"], z["T"],
                   z["length"], z["beam"], z["draft"], z["transit_id"])

    def neighbours(self, length, draft=None, beam=None, k=25, exclude=None):
        dist2 = ((self.length - length) / self.SCALES["length"]) ** 2
        if draft is not None and np.isfinite(draft):
            dist2 = dist2 + ((self.draft - draft) / self.SCALES["draft"]) ** 2
        if beam is not None and np.isfinite(beam):
            dist2 = dist2 + ((self.beam - beam) / self.SCALES["beam"]) ** 2
        if exclude is not None:
            dist2 = np.where(np.isin(self.transit_id, exclude), np.inf, dist2)
        idx = np.argsort(dist2)[:k]
        w = np.exp(-0.5 * dist2[idx])
        return idx, w / w.sum()

    def profile_for(self, length, draft=None, beam=None, k=25, exclude=None):
        """Benzer k gerçek geçişin ağırlıklı medyan profili + %10/%90 bantları."""
        idx, w = self.neighbours(length, draft, beam, k, exclude)
        out = {"s": self.s_grid, "neighbours": self.transit_id[idx], "weights": w}
        for key, M in (("d", self.D), ("v", self.V), ("h", self.H), ("rot", self.R)):
            sub = M[idx]
            out[key] = _wquantile(sub, w, 0.5)
            out[key + "_lo"] = _wquantile(sub, w, 0.1)
            out[key + "_hi"] = _wquantile(sub, w, 0.9)
        # süre: hız profilinden yeniden hesapla (tutarlılık için)
        ds = np.diff(self.s_grid)
        v_ms = np.maximum(out["v"], 0.5) * 0.514444
        out["t"] = np.r_[0.0, np.cumsum(ds / ((v_ms[1:] + v_ms[:-1]) / 2))]
        return out

    def profile_state(self, length, draft, beam, s0, d0, v0, k=40, w_state=1.0, sd=100.0, sv=1.0,
                      lam_d=6000.0, lam_v=20000.0, v_keep=0.3, exclude=None):
        """Durum-farkında kNN + başlangıç koşullaması (scripts/model_eval.py ile seçildi: k=40, w=1,
        lambda_d=6000 m, lambda_v=20000 m, kalıcı hız payı 0.3).

        Komşular boyutlara ek olarak başlangıçtaki yanal konum (d0) ve hıza (v0) göre seçilir; sonra
        başlangıçtaki fark üstel sönümle profile taşınır. Dönüş: (s, d, v) düzgün dizileri."""
        S = self.s_grid
        j = int(np.clip(np.searchsorted(S, s0 + 300.0), 0, len(S) - 1))
        dist2 = ((self.length - length) / self.SCALES["length"]) ** 2
        if draft is not None and np.isfinite(draft):
            dist2 = dist2 + ((self.draft - draft) / self.SCALES["draft"]) ** 2
        if beam is not None and np.isfinite(beam):
            dist2 = dist2 + ((self.beam - beam) / self.SCALES["beam"]) ** 2
        dd = np.nan_to_num((self.D[:, j] - d0) / sd, nan=3.0)
        vv = np.nan_to_num((self.V[:, j] - v0) / sv, nan=3.0)
        dist2 = dist2 + w_state * (dd ** 2 + vv ** 2)
        if exclude is not None:
            dist2 = np.where(np.isin(self.transit_id, exclude), np.inf, dist2)
        idx = np.argsort(dist2)[:k]
        w = np.exp(-0.5 * dist2[idx]); w = w / w.sum()
        d, v = smooth_profile({"d": _wquantile(self.D[idx], w, 0.5), "v": _wquantile(self.V[idx], w, 0.5)})
        ds = np.maximum(S - s0, 0.0)
        d = d + (d0 - np.interp(s0, S, d)) * np.exp(-ds / lam_d)
        v = v + (v0 - np.interp(s0, S, v)) * (v_keep + (1 - v_keep) * np.exp(-ds / lam_v))
        return S, d, np.clip(v, 0.5, 13.3), self.transit_id[idx]

    def class_profile(self, name):
        lo, hi = next((a, b) for n, a, b in SIZE_CLASSES if n == name)
        m = (self.length >= lo) & (self.length < hi)
        w = np.full(m.sum(), 1.0 / m.sum())
        out = {"s": self.s_grid, "n": int(m.sum())}
        for key, M in (("d", self.D), ("v", self.V), ("h", self.H), ("rot", self.R)):
            for q, suf in ((0.5, ""), (0.1, "_lo"), (0.9, "_hi")):
                out[key + suf] = _wquantile(M[m], w, q)
        return out


def _wquantile(M, w, q):
    """Sütun bazında ağırlıklı quantile (NaN'leri yok sayar)."""
    out = np.full(M.shape[1], np.nan)
    for j in range(M.shape[1]):
        col = M[:, j]; ok = np.isfinite(col)
        if not ok.any():
            continue
        c, ww = col[ok], w[ok]
        o = np.argsort(c); c, ww = c[o], ww[o]
        cw = np.cumsum(ww) / ww.sum()
        out[j] = c[np.searchsorted(cw, q)] if q < 1 else c[-1]
    return out


def lane_bounds(ref, lo=2, hi=98):
    """Gerçek kaptanların kullandığı yanal alan (tüm geçişler): s ızgarasında %lo/%hi yanal sapma."""
    from scipy.ndimage import gaussian_filter1d
    a = np.nanpercentile(ref.D, lo, axis=0); b = np.nanpercentile(ref.D, hi, axis=0)
    return gaussian_filter1d(a, 4, mode="nearest"), gaussian_filter1d(b, 4, mode="nearest")


def smooth_profile(p):
    """kNN profilinden simülasyonda kullanılacak düzgün d_ref, v_ref (NaN doldurulmuş)."""
    import pandas as pd
    from scipy.ndimage import gaussian_filter1d
    d = pd.Series(p["d"]).interpolate(limit_direction="both").values
    v = pd.Series(p["v"]).interpolate(limit_direction="both").values
    return gaussian_filter1d(d, 3), v
