"""Adım 0.3b: Gemi modeli + dümenci her gerçek geçişin kendi yolunu ve hızını takip edebiliyor mu?

Ölçüler: yoldan sapma RMS/maks (m), toplam süre farkı (dk),
         simüle ROT ile gerçek ROT arasındaki korelasyon ve tepe oranı.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from kaptan.geo import Centerline, resample_polyline
from kaptan.reference import ReferenceModel
from kaptan.dynamics import ShipParams, ShipModel, ShipState, DriftProfile
from kaptan.guidance import PathFollower, LOSParams

DT = 2.0

def fill(a):
    s = pd.Series(a); return s.interpolate(limit_direction="both").values

def simulate(ref, i, cat_row, los=None):
    d = gaussian_filter1d(fill(ref.D[i]), 3); v = fill(ref.V[i])
    gx, gy = ref.centerline.to_xy(ref.s_grid, d)
    ps = np.r_[0, np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))]
    px, py = resample_polyline(gx, gy, 5.0); path = Centerline(px, py)
    prm = ShipParams.from_dims(cat_row.length_m, cat_row.beam_m, cat_row.draft_m)
    model = ShipModel(prm, DriftProfile(prm.cls))
    fol = PathFollower(path, ps, v, prm.length, los or LOSParams())
    st = ShipState(0, px[0], py[0], float(path.heading[0]), float(v[0]))
    log = []
    while True:
        rc, vc, s, e = fol.command(st, model.nomoto_T(st.sog))
        log.append((st.t, s, e, st.sog, st.rot, rc))
        if s >= path.length - 10 or st.t > 4 * 3600: break
        st = model.step(st, rc, vc, DT, s_along=s)
    L = pd.DataFrame(log, columns=["t", "s", "e", "sog", "rot", "rot_cmd"])
    rot_true = np.interp(L.s, ps, fill(ref.R[i]))
    t_true = np.nanmax(ref.T[i]) - np.nanmin(ref.T[i])
    lim = np.array([model.rot_limit(v_) for v_ in L.sog])
    return L, rot_true, {
        "transit_id": ref.transit_id[i], "cls": prm.cls, "L": prm.length,
        "xte_rms": np.sqrt(np.mean(L.e ** 2)), "xte_max": np.abs(L.e).max(),
        "t_err_min": (L.t.iloc[-1] - t_true) / 60,
        "rot_corr": np.corrcoef(L.rot, rot_true)[0, 1],
        "rot_peak_ratio": np.abs(L.rot).max() / np.abs(rot_true).max(),
        "sat_frac": np.mean(np.abs(L.rot_cmd) > lim)}

def main():
    ref = ReferenceModel.load()
    cat = pd.read_csv(ROOT / "data/processed/transits_catalog.csv").set_index("transit_id")
    t0 = time.time(); res = []; keep = {}
    for i, tid in enumerate(ref.transit_id):
        L, rt, m = simulate(ref, i, cat.loc[tid]); res.append(m)
        if i in (0, 150, 300): keep[i] = (L, rt, m)
    R = pd.DataFrame(res); R.to_csv(ROOT / "data/model/dynamics_validation.csv", index=False)
    print(f"{len(R)} geçiş simüle edildi, {time.time()-t0:.0f} sn")
    print(R.groupby("cls")[["xte_rms", "xte_max", "t_err_min", "rot_corr", "rot_peak_ratio", "sat_frac"]]
            .median().round(2).to_string())
    print("TÜMÜ medyan:", R[["xte_rms", "xte_max", "t_err_min", "rot_corr", "rot_peak_ratio"]].median().round(2).to_dict())
    print("xte_max > 100 m olan geçiş:", int((R.xte_max > 100).sum()))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(keep), 1, figsize=(13, 3.2 * len(keep)), sharex=True)
    for a, (i, (L, rt, m)) in zip(ax, keep.items()):
        a.plot(L.s / 1000, rt, "k", lw=1.2, label="gerçek kaptan ROT")
        a.plot(L.s / 1000, L.rot, "r", lw=1, label="model ROT")
        a2 = a.twinx(); a2.plot(L.s / 1000, L.e, "b", lw=.6, alpha=.6); a2.set_ylabel("yoldan sapma (m)", color="b")
        a.set_ylabel("°/dk"); a.set_title(f"{m['transit_id']}  L={m['L']:.0f} m  | sapma RMS {m['xte_rms']:.1f} m, "
                                          f"ROT korelasyon {m['rot_corr']:.2f}, süre farkı {m['t_err_min']:+.1f} dk", fontsize=9)
        a.grid(alpha=.3)
    ax[0].legend(loc="upper right"); ax[-1].set_xlabel("İlerleme (km)")
    plt.savefig(ROOT / "reports/dynamics_validation.png", dpi=100, bbox_inches="tight")

if __name__ == "__main__":
    main()
