"""Adım 0.2: Orta hat + geçiş profilleri + sınıf bazında örnek rota/hız profili.

Girdi : data/processed/transits_catalog.csv, transit_points.parquet
Çıktı : data/model/centerline.csv
        data/model/profiles.npz           (kNN için tüm geçiş profilleri)
        data/model/reference_by_class.csv (sınıf bazında medyan + %10/%90)
        data/model/loo_eval.csv           (birini-dışarıda-bırak değerlendirmesi)
        reports/reference_*.png

Kullanım: .venv/bin/python -I scripts/build_reference.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, median_filter

from kaptan.geo import Centerline, resample_polyline, to_xy, wrap180
from kaptan.reference import SIZE_CLASSES, ReferenceModel, size_class

P = ROOT / "data" / "processed"
M_DIR = ROOT / "data" / "model"
R_DIR = ROOT / "reports"
DS_GRID = 25.0
BRIDGES = {"15 Temmuz Şehitler": (41.045, 29.034), "FSM": (41.091, 29.061),
           "Yavuz Sultan Selim": (41.202, 29.113)}


def build_centerline(pts):
    lat_bin = (pts.lat / 0.0005).round()
    g = pts.groupby(lat_bin)[["x_m", "y_m"]].median()
    x, y = resample_polyline(g.x_m.values, g.y_m.values, 5.0)
    x, y = gaussian_filter1d(x, 30, mode="nearest"), gaussian_filter1d(y, 30, mode="nearest")
    cl = Centerline(x, y)
    for _ in range(3):  # orta hattı medyan yola oturt
        s, d = cl.project(pts.x_m.values, pts.y_m.values)
        b = np.floor(s / 50.0)
        med = pd.Series(d).groupby(b).median()
        sb = med.index.values * 50 + 25
        ok = (sb >= 0) & (sb <= cl.length)
        dm = gaussian_filter1d(med.values[ok], 3, mode="nearest")
        x, y = cl.to_xy(sb[ok], dm)
        x, y = resample_polyline(x, y, 5.0)
        x, y = gaussian_filter1d(x, 20, mode="nearest"), gaussian_filter1d(y, 20, mode="nearest")
        cl = Centerline(x, y)
    return cl


def transit_profile(g, cl, s_grid, t_in):
    s, d = cl.project(g.x_m.values, g.y_m.values)
    h = wrap180(g.heading_f.values - cl.heading_at(s))
    df = pd.DataFrame({"b": np.floor(s / DS_GRID).astype(int), "d": d, "v": g.sog_calc.values,
                       "h": h, "r": g.rot_calc.values, "t": g.ts.values - t_in})
    df = df[(df.b >= 0) & (df.b < len(s_grid))]
    agg = df.groupby("b").median().reindex(range(len(s_grid)))
    agg = agg.interpolate(limit=8, limit_area="inside")
    v = agg.v.to_numpy(copy=True)
    ok = np.isfinite(v)
    if ok.sum() > 5:
        v[ok] = median_filter(v[ok], 5, mode="nearest")
    return agg.d.values, v, agg.h.values, agg.r.values, agg.t.values


def main():
    M_DIR.mkdir(parents=True, exist_ok=True); R_DIR.mkdir(exist_ok=True)
    cat = pd.read_csv(P / "transits_catalog.csv")
    cat = cat[(cat.direction == "S2N") & cat.usable].reset_index(drop=True)
    pts = pd.read_parquet(P / "transit_points.parquet")
    pts = pts[pts.transit_id.isin(cat.transit_id)]
    core = pts[pts.in_core]

    cl = build_centerline(core)
    cl.save(M_DIR / "centerline.csv")
    print(f"orta hat uzunluğu: {cl.length/1000:.2f} km")

    s_grid = np.arange(0, cl.length, DS_GRID) + DS_GRID / 2
    D, V, H, R, T, keep = [], [], [], [], [], []
    for i, row in cat.iterrows():
        g = core[core.transit_id == row.transit_id]
        d, v, h, r, t = transit_profile(g, cl, s_grid, row.t_in)
        cover = np.isfinite(d).mean()
        if cover < 0.9 or np.nanmax(np.abs(d)) > 800:
            continue
        D.append(d); V.append(v); H.append(h); R.append(r); T.append(t); keep.append(i)
    cat = cat.loc[keep].reset_index(drop=True)
    print(f"profil çıkarılan geçiş: {len(cat)}")
    np.savez_compressed(M_DIR / "profiles.npz", s_grid=s_grid, D=np.array(D), V=np.array(V),
                        H=np.array(H), R=np.array(R), T=np.array(T),
                        length=cat.length_m.values.astype(float), beam=cat.beam_m.values.astype(float),
                        draft=cat.draft_m.values.astype(float), transit_id=cat.transit_id.values,
                        t_in=cat.t_in.values)

    ref = ReferenceModel.load(M_DIR)
    rows = []
    for name, lo, hi in SIZE_CLASSES:
        p = ref.class_profile(name)
        print(f"sınıf {name:6s} ({lo}-{hi} m): n={p['n']}, medyan hız {np.nanmedian(p['v']):.1f} kn, "
              f"süre ~{np.nansum(DS_GRID / (np.maximum(p['v'], .5) * .514444)) / 60:.0f} dk")
        lat, lon = None, None
        x, y = cl.to_xy(p["s"], np.nan_to_num(p["d"]))
        from kaptan.geo import to_latlon
        lat, lon = to_latlon(x, y)
        rows.append(pd.DataFrame({"class": name, "s_m": p["s"], "lat": lat, "lon": lon,
                                  **{k: p[k] for k in ["d", "d_lo", "d_hi", "v", "v_lo", "v_hi",
                                                       "h", "rot", "rot_lo", "rot_hi"]}}))
    pd.concat(rows).round(4).to_csv(M_DIR / "reference_by_class.csv", index=False)

    # --- birini dışarıda bırak değerlendirmesi ---
    ev = []
    allw = np.ones(len(cat)) / len(cat)
    from kaptan.reference import _wquantile
    for i, row in cat.iterrows():
        others = np.arange(len(cat)) != i
        truth_d, truth_v = ref.D[i], ref.V[i]
        preds = {}
        w = np.full(others.sum(), 1 / others.sum())
        preds["global"] = (_wquantile(ref.D[others], w, .5), _wquantile(ref.V[others], w, .5))
        mc = others & np.array([size_class(L) == size_class(row.length_m) for L in ref.length])
        wc = np.full(mc.sum(), 1 / mc.sum())
        preds["sinif"] = (_wquantile(ref.D[mc], wc, .5), _wquantile(ref.V[mc], wc, .5))
        pk = ref.profile_for(row.length_m, row.draft_m, row.beam_m, k=25, exclude=[row.transit_id])
        preds["knn"] = (pk["d"], pk["v"])
        for name, (pd_, pv) in preds.items():
            ok = np.isfinite(truth_d) & np.isfinite(pd_)
            okv = np.isfinite(truth_v) & np.isfinite(pv)
            t_true = np.nansum(DS_GRID / (np.maximum(truth_v[okv], .5) * .514444))
            t_pred = np.nansum(DS_GRID / (np.maximum(pv[okv], .5) * .514444))
            ev.append({"transit_id": row.transit_id, "method": name, "length": row.length_m,
                       "d_rmse_m": np.sqrt(np.mean((truth_d[ok] - pd_[ok]) ** 2)),
                       "v_rmse_kn": np.sqrt(np.mean((truth_v[okv] - pv[okv]) ** 2)),
                       "t_err_min": (t_pred - t_true) / 60})
    ev = pd.DataFrame(ev)
    ev.to_csv(M_DIR / "loo_eval.csv", index=False)
    summ = ev.groupby("method").agg(d_rmse_m=("d_rmse_m", "median"), v_rmse_kn=("v_rmse_kn", "median"),
                                    t_abs_err_min=("t_err_min", lambda x: x.abs().median()))
    print("\nBirini-dışarıda-bırak (medyan hata):\n", summ.round(2).to_string())

    plots(cl, ref, cat, core)


def plots(cl, ref, cat, core):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from kaptan.geo import to_latlon
    colors = {"kucuk": "tab:green", "orta": "tab:orange", "buyuk": "tab:red"}
    bridge_s = {n: float(np.ravel(cl.project(*to_xy([la], [lo]))[0])[0]) / 1000 for n, (la, lo) in BRIDGES.items()}

    fig, ax = plt.subplots(figsize=(8, 10))
    sm = core.sample(min(len(core), 150000), random_state=0)
    ax.scatter(sm.lon, sm.lat, s=.1, c="lightgray", alpha=.4, rasterized=True)
    lat, lon = to_latlon(cl.x, cl.y); ax.plot(lon, lat, "k--", lw=.8, label="orta hat (medyan yol)")
    for name, *_ in SIZE_CLASSES:
        p = ref.class_profile(name)
        for key, ls, lw in (("d", "-", 1.6), ("d_lo", ":", .8), ("d_hi", ":", .8)):
            la, lo = to_latlon(*cl.to_xy(p["s"], np.nan_to_num(p[key])))
            ax.plot(lo, la, ls, c=colors[name], lw=lw, label=f"{name} (n={p['n']})" if key == "d" else None)
    for n, (la, lo) in BRIDGES.items():
        ax.plot(lo, la, "ks", ms=4); ax.annotate(n, (lo, la), xytext=(5, -3), textcoords="offset points", fontsize=7)
    ax.set_aspect(1 / np.cos(np.radians(41.1))); ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Örnek rota: sınıf bazında medyan (düz) ve %10–%90 bant (noktalı)")
    plt.savefig(R_DIR / "reference_route.png", dpi=110, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    for name, *_ in SIZE_CLASSES:
        p = ref.class_profile(name); s = p["s"] / 1000
        for a, key, lab in ((ax[0], "v", "Hız (kn)"), (ax[1], "d", "Orta hattan sapma (m, + sancak)"),
                            (ax[2], "rot", "Dönüş hızı (°/dk, + sancak)")):
            a.plot(s, p[key], c=colors[name], lw=1.6, label=f"{name} (n={p['n']})")
            a.fill_between(s, p[key + "_lo"], p[key + "_hi"], color=colors[name], alpha=.12)
            a.set_ylabel(lab)
    for a in ax:
        for n, bs in bridge_s.items():
            a.axvline(bs, c="k", lw=.6, ls="--")
        a.grid(alpha=.3)
    for n, bs in bridge_s.items():
        ax[0].text(bs, ax[0].get_ylim()[1], n, fontsize=8, ha="center", va="bottom")
    ax[0].legend(); ax[2].set_xlabel("Güney kapısından ilerleme (km)")
    plt.savefig(R_DIR / "reference_profiles.png", dpi=110, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    main()
