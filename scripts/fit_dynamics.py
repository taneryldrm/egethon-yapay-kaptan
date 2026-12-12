"""Adım 0.3a: Gerçek geçişlerden manevra sınırlarını ölçer -> data/model/dynamics.json

Ölçülenler (S->N kullanılabilir geçişler, 10 s'lik düzgün zaman ızgarası):
  - dönüş yarıçapı R = V / ROT  (geçiş başına %2'lik en küçük değer)  ~ boy ile doğrusal uyum
  - ROT değişim hızı (°/dk/s), hız değişimi (kn/dk) : sınıf bazında %1 / %99
  - sürüklenme (heading - cog) : ilerleme s'ye göre medyan profil
  - Nomoto T: ROT(t) dizisine birinci derece model uydurarak (rot_cmd bilinmediği için
    ROT ivmesi ~ (ROT_hedef - ROT)/T ilişkisinden, dönüş girişlerindeki yükselme süresinden)
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from kaptan.geo import Centerline, wrap180, KN
from kaptan.reference import size_class, SIZE_CLASSES

P = ROOT / "data" / "processed"; M = ROOT / "data" / "model"

def resample(g, dt=10.0):
    t = g.ts.values.astype(float); tg = np.arange(t[0], t[-1], dt)
    out = {"t": tg}
    for c in ["x_m", "y_m", "sog_calc", "rot_calc"]:
        v = g[c].values; ok = np.isfinite(v)
        out[c] = np.interp(tg, t[ok], v[ok])
    for c in ["heading_f", "cog_calc"]:
        v = np.degrees(np.unwrap(np.radians(g[c].ffill().bfill().values)))
        out[c] = np.interp(tg, t, v)
    return pd.DataFrame(out)

def main():
    cat = pd.read_csv(P / "transits_catalog.csv"); cat = cat[(cat.direction == "S2N") & cat.usable]
    pts = pd.read_parquet(P / "transit_points.parquet"); pts = pts[pts.in_core & pts.transit_id.isin(cat.transit_id)]
    cl = Centerline.load(M / "centerline.csv")
    rows, per_tr = [], []
    for _, r in cat.iterrows():
        g = resample(pts[pts.transit_id == r.transit_id].sort_values("ts"))
        v = pd.Series(g.sog_calc).rolling(7, center=True, min_periods=1).median().values
        acc = np.gradient(pd.Series(v).rolling(13, center=True, min_periods=1).mean().values, g.t) * 60  # kn/dk (2 dk yumuşatma)
        rot = g.rot_calc.values
        rot_acc = np.gradient(rot, g.t)                                                  # °/dk / s
        vms = v * KN; rr = np.radians(np.abs(rot) / 60)
        R = np.where(np.abs(rot) > 3, vms / np.maximum(rr, 1e-9), np.nan)
        s, _ = cl.project(g.x_m.values, g.y_m.values)
        drift = wrap180(g.heading_f.values - g.cog_calc.values)
        cls = size_class(r.length_m)
        rows.append(pd.DataFrame({"cls": cls, "L": r.length_m, "s": s, "v": v, "acc": acc, "rot": rot,
                                  "rot_acc": rot_acc, "R": R, "drift": drift}))
        per_tr.append({"transit_id": r.transit_id, "cls": cls, "L": r.length_m, "draft": r.draft_m,
                       "R_min": np.nanpercentile(R, 2) if np.isfinite(R).sum() > 10 else np.nan,
                       "rot_absmax": np.nanpercentile(np.abs(rot), 99.5),
                       "acc_max": np.nanpercentile(acc, 99.5), "dec_max": -np.nanpercentile(acc, 0.5),
                       "rot_acc_max": np.nanpercentile(np.abs(rot_acc), 99.5)})
    D = pd.concat(rows, ignore_index=True); T = pd.DataFrame(per_tr)

    # R_min ~ a + b*L (medyan doğrusal uyum; güvenli taraf için %10'luk sınır da)
    ok = T.R_min.notna()
    b, a = np.polyfit(T.L[ok], T.R_min[ok], 1)
    resid = T.R_min[ok] - (a + b * T.L[ok])
    a10 = a + np.percentile(resid, 10)
    print(f"R_min ≈ {a:.0f} + {b:.2f}·L  (m)  | sıkı sınır (%10): {a10:.0f} + {b:.2f}·L")
    print("R_min/L medyan:", round((T.R_min / T.L).median(), 2))

    out = {"R_min": {"a": a, "b": b, "a_p10": a10}, "classes": {}}
    print("\nsınıf  n   rot_max(°/dk) rot_acc_max(°/dk/s)  acc_max(kn/dk) dec_max(kn/dk)  drift p50/p95(°)")
    for name, lo, hi in SIZE_CLASSES:
        d = D[D.cls == name]; t = T[T.cls == name]
        c = {"n": int(len(t)),
             "rot_max_obs": float(np.nanpercentile(np.abs(d.rot), 99.9)),
             "rot_acc_max": float(np.nanpercentile(np.abs(d.rot_acc), 99.5)),
             "acc_max_kn_min": float(np.nanpercentile(d.acc, 99)),
             "dec_max_kn_min": float(-np.nanpercentile(d.acc, 1)),
             "drift_abs_p95": float(np.nanpercentile(np.abs(d.drift[d.v > 4]), 95))}
        out["classes"][name] = c
        print(f"{name:6s} {c['n']:3d}   {c['rot_max_obs']:8.1f}       {c['rot_acc_max']:8.2f}            "
              f"{c['acc_max_kn_min']:6.2f}        {c['dec_max_kn_min']:6.2f}        "
              f"{np.nanmedian(np.abs(d.drift[d.v>4])):.1f}/{c['drift_abs_p95']:.1f}")

    # Nomoto T tahmini: dönüş girişlerinde ROT %10 -> %90 yükselme süresi ~ 2.2 T (birinci derece)
    rise = []
    for tid, g in D.assign(tid=np.repeat(np.arange(len(rows)), [len(x) for x in rows])).groupby("tid"):
        rot = g.rot.values; v = g.v.values; L = g.L.iloc[0]
        a_ = np.abs(rot); peaks = np.where((a_[1:-1] > 8) & (a_[1:-1] >= a_[:-2]) & (a_[1:-1] >= a_[2:]))[0] + 1
        for pk in peaks:
            j = pk
            while j > 0 and a_[j] > 0.1 * a_[pk]: j -= 1
            seg = a_[j:pk + 1]
            if len(seg) < 3: continue
            i10 = np.argmax(seg >= 0.1 * a_[pk]); i90 = np.argmax(seg >= 0.9 * a_[pk])
            tr = (i90 - i10) * 10.0
            if tr > 0: rise.append({"L": L, "V": np.mean(v[j:pk + 1]) * KN, "T": tr / 2.2})
    Rz = pd.DataFrame(rise)
    Rz["Tp"] = Rz["T"] * Rz.V / Rz.L
    print(f"\nNomoto T (s) medyan {Rz['T'].median():.0f}  |  boyutsuz T' = T·V/L medyan {Rz.Tp.median():.2f} (n={len(Rz)})")
    out["nomoto_Tprime"] = float(Rz.Tp.median())

    # sürüklenme profili (s'ye göre), sınıf bazında
    b_ = np.floor(D.s / 100).astype(int)
    dp = D[D.v > 4].groupby([D.cls, b_]).drift.median().rename("drift").reset_index()
    dp.columns = ["cls", "bin", "drift"]; dp["s_m"] = dp["bin"] * 100 + 50
    dp = dp[(dp.s_m >= 0) & (dp.s_m <= cl.length)]
    dp[["cls", "s_m", "drift"]].round(2).to_csv(M / "drift_profile.csv", index=False)
    json.dump(out, open(M / "dynamics.json", "w"), indent=2)
    T.to_csv(M / "dynamics_per_transit.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].scatter(T.L, T.R_min, s=8, alpha=.6); Ls = np.linspace(90, 290, 10)
    ax[0].plot(Ls, a + b * Ls, "r", label="medyan uyum"); ax[0].plot(Ls, a10 + b * Ls, "r--", label="%10 sınır")
    ax[0].set_xlabel("Boy (m)"); ax[0].set_ylabel("En küçük dönüş yarıçapı (m)"); ax[0].legend(); ax[0].set_title("Dönüş yarıçapı ~ boy")
    for name, *_ in SIZE_CLASSES:
        d = D[D.cls == name]; ax[1].hist(d.acc.clip(-3, 3), bins=120, histtype="step", density=True, label=name, log=True)
    ax[1].set_xlabel("Hız değişimi (kn/dk)"); ax[1].legend(); ax[1].set_title("İvmelenme dağılımı")
    for name, *_ in SIZE_CLASSES:
        x = dp[dp.cls == name]; ax[2].plot(x.s_m / 1000, x.drift, label=name)
    ax[2].axhline(0, c="k", lw=.5); ax[2].set_xlabel("İlerleme (km)"); ax[2].set_ylabel("Pruva − rota (°)")
    ax[2].set_title("Sürüklenme (akıntı) profili"); ax[2].legend()
    plt.savefig(ROOT / "reports" / "dynamics_fit.png", dpi=105, bbox_inches="tight")

if __name__ == "__main__":
    main()
