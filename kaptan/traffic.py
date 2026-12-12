"""Gerçek AIS trafiğini zaman ızgarası üzerinde yeniden oynatır.

TrafficReplay(t0, t1, dt) -> tüm gemiler (n_gemi, n_adım) dizilerine örneklenir.
Konumlar anten ofseti (a,b,c,d) ile gemi merkezine taşınır. İki AIS kaydı arasındaki
boşluk MAX_GAP_S'den büyükse o aralıkta gemi "bilinmiyor" (NaN) sayılır.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import default_paths, to_xy

MAX_GAP_S = 180.0
DEFAULT_L, DEFAULT_B = 30.0, 8.0


def _days(t0, t1):
    d0 = pd.to_datetime(t0, unit="s", utc=True).normalize()
    d1 = pd.to_datetime(t1, unit="s", utc=True).normalize()
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(d0, d1, freq="D")]


def load_window(t0, t1, processed_dir=None, pad=600):
    P = Path(processed_dir or default_paths()["processed"])
    parts = []
    for day in _days(t0 - pad, t1 + pad):
        f = P / "traffic" / f"ais_{day}.parquet"
        if f.exists():
            x = pd.read_parquet(f)
            parts.append(x[(x.ts >= t0 - pad) & (x.ts <= t1 + pad)])
    pos = pd.concat(parts, ignore_index=True).sort_values(["track_id", "ts"])
    st = pd.read_parquet(P / "vessels_static.parquet")
    st = st[st.date.isin(_days(t0 - pad, t1 + pad))].drop_duplicates("track_id", keep="last")
    return pos, st.set_index("track_id")


class TrafficReplay:
    def __init__(self, t0, t1, dt=2.0, exclude=(), processed_dir=None):
        self.t = np.arange(t0, t1 + dt, dt, dtype=float)
        self.dt = dt
        pos, st = load_window(t0, t1, processed_dir)
        pos = pos[~pos.track_id.isin(list(exclude))]
        ids, X, Y, C, V, H = [], [], [], [], [], []
        for tid, g in pos.groupby("track_id", sort=True):
            if len(g) < 2:
                continue
            ts = g.ts.values.astype(float)
            x, y = to_xy(g.lat.values, g.lon.values)
            cog = g.cog.values.copy()
            hd = g.heading.values.copy()
            hd = np.where(np.isfinite(hd), hd, cog)
            hd = pd.Series(hd).ffill().bfill().fillna(0).values
            cog = pd.Series(cog).ffill().bfill().fillna(0).values
            sog = pd.Series(g.sog.values).ffill().bfill().fillna(0).values
            # anten -> merkez
            s = st.loc[tid] if tid in st.index else None
            if s is not None and all(pd.notna(s[k]) for k in "abcd") and (s.a + s.b) > 0:
                fwd, stb = (s.a - s.b) / 2.0, (s.d - s.c) / 2.0
                h = np.radians(hd)
                x = x + fwd * np.sin(h) + stb * np.cos(h)
                y = y + fwd * np.cos(h) - stb * np.sin(h)
            i = np.searchsorted(ts, self.t)
            ok = (i > 0) & (i < len(ts))
            i0, i1 = np.clip(i - 1, 0, len(ts) - 1), np.clip(i, 0, len(ts) - 1)
            gap = ts[i1] - ts[i0]
            ok &= gap <= MAX_GAP_S
            ok |= np.isin(self.t, ts)
            if not ok.any():
                continue
            f = np.where(gap > 0, (self.t - ts[i0]) / np.maximum(gap, 1e-9), 0.0)

            def lerp(a):
                return a[i0] + f * (a[i1] - a[i0])

            def alerp(a):
                d = (a[i1] - a[i0] + 180) % 360 - 180
                return (a[i0] + f * d) % 360

            nan = np.where(ok, 1.0, np.nan)
            ids.append(tid)
            X.append(lerp(x) * nan); Y.append(lerp(y) * nan)
            C.append(alerp(cog) * nan); V.append(lerp(sog) * nan); H.append(alerp(hd) * nan)
        self.ids = np.array(ids)
        self.X, self.Y, self.COG, self.SOG, self.HDG = (np.array(a, dtype=np.float32) for a in (X, Y, C, V, H))
        stt = st.reindex(self.ids)
        is_a = (stt.ais_class.values == "A")
        # boyu bilinmeyen Class A gemi: 100 x 16 m kabul (Class B / bilinmeyen: 30 x 8)
        self.L = np.where(stt.length_m.isna() & is_a, 100.0, stt.length_m.fillna(DEFAULT_L)).astype(float)
        self.B = np.where(stt.beam_m.isna() & is_a, 16.0, stt.beam_m.fillna(DEFAULT_B)).astype(float)
        self.ship_type = stt.ship_type.values
        self.ais_class = stt.ais_class.values
        # "büyük gemi": Class A ve boyu >= 50 m (boyu bilinmeyen Class A da büyük sayılır)
        self.large = (stt.ais_class.values == "A") & (stt.length_m.fillna(999).values >= 50)

    def index(self, t):
        return int(np.clip(round((t - self.t[0]) / self.dt), 0, len(self.t) - 1))

    def snapshot(self, t):
        """t anında bilinen gemiler: dict of arrays (id, x, y, cog, sog, heading, L, B)."""
        k = self.index(t)
        m = np.isfinite(self.X[:, k])
        return {"id": self.ids[m], "x": self.X[m, k], "y": self.Y[m, k], "cog": self.COG[m, k],
                "sog": self.SOG[m, k], "heading": self.HDG[m, k], "L": self.L[m], "B": self.B[m],
                "ship_type": self.ship_type[m], "large": self.large[m]}
