"""Adım 0.5a: Davranış klonlama veri seti.

Her kullanılabilir S->N geçiş için 10 s'de bir: durum özellikleri (kaptan/features.py) +
hedefler (60 s sonraki karar):
  y_d = d(t+60) - d_ref(s(t+60))   (referans yola göre yanal konum)
  y_v = v(t+60) - v_ref(s(t+60))   (referans hıza göre hız)
d_ref, v_ref: o geçiş HARİÇ benzer 25 geçişin kNN profili (simülasyondaki kaptanla aynı).
Çıktı: data/model/bc_dataset.parquet
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd

DT, H = 10.0, 60.0
HORIZONS = (60, 180, 300)
_G = {}

def _init():
    sys.path.insert(0, str(ROOT))
    from kaptan.reference import ReferenceModel, lane_bounds
    ref = ReferenceModel.load()
    _G["ref"] = ref; _G["lane"] = lane_bounds(ref)
    _G["cat"] = pd.read_csv(ROOT / "data/processed/transits_catalog.csv").set_index("transit_id")

def one(tid):
    from kaptan.features import FeatureBuilder
    from kaptan.reference import smooth_profile
    from kaptan.sim import load_ghost
    from kaptan.traffic import TrafficReplay
    ref, (lo, hi), r = _G["ref"], _G["lane"], _G["cat"].loc[tid]
    p = ref.profile_for(r.length_m, r.draft_m, r.beam_m, exclude=[tid])
    d_ref, v_ref = smooth_profile(p)
    fb = FeatureBuilder(ref.centerline, p["s"], d_ref, v_ref, lo, hi, r.length_m, r.draft_m)
    g = load_ghost(tid)
    t = g.ts.values.astype(float)
    tg = np.arange(r.t_in, r.t_out - max(HORIZONS), DT, dtype=float)
    sog = pd.Series(g.sog_calc.values).rolling(7, center=True, min_periods=1).median().values
    def I(a, tt=tg): return np.interp(tt, t, a)
    hd = np.degrees(np.unwrap(np.radians(g.heading_f.values)))
    cg = np.degrees(np.unwrap(np.radians(g.cog_calc.ffill().bfill().values)))
    X, Y, HD, CG, V = I(g.cx_m.values), I(g.cy_m.values), I(hd) % 360, I(cg) % 360, I(sog)
    fut = {}
    for h in HORIZONS:
        xh, yh, vh = I(g.cx_m.values, tg + h), I(g.cy_m.values, tg + h), I(sog, tg + h)
        sh, dh = ref.centerline.project(xh, yh)
        fut[h] = (sh, dh, vh)
    tr = TrafficReplay(tg[0], tg[-1], DT, exclude=[int(r.track_id)])
    rows = []
    for k, tk in enumerate(tg):
        f = fb.build(X[k], Y[k], HD[k], CG[k], V[k], tr.snapshot(tk))
        f.update(transit_id=tid, track_id=int(r.track_id), t=tk)
        for h, (sh, dh, vh) in fut.items():
            dr, vr = fb.ref_at(sh[k])
            f[f"y_d_{h}"] = dh[k] - dr; f[f"y_v_{h}"] = vh[k] - vr
        f["y_d"], f["y_v"] = f["y_d_60"], f["y_v_60"]
        rows.append(f)
    return pd.DataFrame(rows)

def main():
    from kaptan.reference import ReferenceModel
    tids = list(ReferenceModel.load().transit_id)
    with ProcessPoolExecutor(8, initializer=_init) as ex:
        parts = list(ex.map(one, tids, chunksize=4))
    D = pd.concat(parts, ignore_index=True)
    D.to_parquet(ROOT / "data/model/bc_dataset.parquet", index=False)
    print("örnek:", len(D), "geçiş:", D.transit_id.nunique())
    print(D[["y_d_300", "y_v_300", "e_d", "e_v", "as_ds", "ao_dd", "cr_cpa", "cpa_min", "n_large_1km"]].describe().round(1).to_string())
    print("dolu oranları:", D[["as_ds", "bs_ds", "ao_ds", "cr_dist", "cpa_min"]].notna().mean().round(2).to_dict())

if __name__ == "__main__":
    main()
