"""Organizatör senaryolarını (v1.1 biçimi) yapay kaptanla çalıştırır, 30 sn'lik teslim izini yazar, resmi araçlarla ölçer.

  .venv/bin/python -I scripts/run_official.py [senaryo.json ...] [--captain safe,profile] [--no-plot]
Varsayılan: data/raw/v1_1/senaryolar/acik_*.json
Çıktı:
  out/<senaryo>__<kaptan>.csv        teslim izi (t, ts, lat, lon, sog, cog)
  runs/<senaryo>__<kaptan>/result.json  görüntüleyici için (gerçek iz 'ghost' olarak)
  reports/official_summary.csv, reports/se_<senaryo>_resmi.png
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd

import run as R
from kaptan import official as O
from kaptan.reference import ReferenceModel
from kaptan.sim import run_scenario, save_result, update_run_index

sys.path.insert(0, str(O.V11 / "kod"))
from bogaz import Eksen
from harita_kontrol import HaritaKontrol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--captain", default="safe,profile")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    files = [Path(f) for f in a.files] or sorted((O.V11 / "senaryolar").glob("*.json"))
    eksen, hk = Eksen(O.V11 / "veri/eksen.csv"), HaritaKontrol(O.V11 / "veri")
    ref = ReferenceModel.load()
    rows, traces = [], {}
    (ROOT / "out").mkdir(exist_ok=True)
    for f in files:
        scn = O.load(f); sid = scn["senaryo_id"]
        internal = O.to_internal(scn)
        print(f"[{sid}] L={scn['gemi']['length_m']} T={scn['gemi']['draft_m']}  ref dışı: {internal['_exclude_transits']}")
        if scn.get("gercek_iz"):
            G = pd.DataFrame(scn["gercek_iz"]); G["t"] = G.ts - G.ts.iloc[0]
            mg = O.evaluate_trace(G[["t", "ts", "lat", "lon", "sog", "cog"]].copy(), scn, eksen, hk)
            rows.append({"senaryo": sid, "kaptan": "gercek", **mg}); traces[(sid, "gercek")] = G
        for cap in a.captain.split(","):
            t0 = time.time()
            res, L = run_scenario(internal, R.CAPTAINS[cap](ref), verbose=False)
            tr, n_clip = O.export_trace(L, scn)
            m = O.evaluate_trace(tr, scn, eksen, hk)
            m["fizik_kirpma_adim"] = n_clip
            m["sim_buyuk_govde_min_m"] = res["metrics"]["min_hull_large_m"]
            m["sim_bizim_carpisma"] = res["metrics"]["collision_large_ours"]
            m["sn"] = round(time.time() - t0, 1)
            rows.append({"senaryo": sid, "kaptan": cap, **m}); traces[(sid, cap)] = tr
            tr[["t", "ts", "lat", "lon", "sog", "cog"]].to_csv(ROOT / "out" / f"{sid}__{cap}.csv", index=False)
            if scn.get("gercek_iz"):
                G = pd.DataFrame(scn["gercek_iz"])
                res["ghost"] = {"t": G.ts.tolist(), "lat": G.lat.tolist(), "lon": G.lon.tolist(),
                                "heading": G.heading.fillna(G.cog).tolist(), "sog": G.sog.tolist()}
            res["metrics"].update({k: v for k, v in m.items() if not isinstance(v, (np.ndarray,))})
            save_result(res, ROOT / "runs" / f"{sid}__{cap}")
            print(f"   {cap:8s} grounding {m['karaya_oturma_adim']}  e_rms {m.get('e_rms_gercek_m', np.nan):.0f} m  "
                  f"en yakın büyük {m['min_mesafe_buyuk_m']:.0f} m (gövde {m['sim_buyuk_govde_min_m']:.0f} m)  "
                  f"süre {m['sure_dk']:.1f} dk  kırpma {n_clip}  ({m['sn']} sn)")
    update_run_index(ROOT / "runs")
    T = pd.DataFrame(rows); T.to_csv(ROOT / "reports/official_summary.csv", index=False)
    cols = ["senaryo", "kaptan", "karaya_oturma_adim", "e_rms_gercek_m", "konum_rms_m", "min_mesafe_buyuk_m",
            "min_mesafe_kucuk_m", "sure_dk", "cikti", "fizik_kirpma_adim"]
    print(T[[c for c in cols if c in T]].round(1).to_string(index=False))
    if not a.no_plot:
        plot(traces, eksen)


def plot(traces, eksen):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    E = pd.read_csv(O.V11 / "veri/eksen.csv")
    sty = {"gercek": ("Gerçek", "k", 1.6), "profile": ("v0 rota takibi", "#e08a1e", 1.0),
           "safe": ("Yapay kaptan (safe)", "#1f6fd1", 1.6), "bc_safe": ("Taklit + güvenlik", "#7b3fc4", 1.2)}
    for sid in sorted({k[0] for k in traces}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1, 1.6]})
        a1.plot(E.lon, E.lat, color="#bbb", lw=4, label="Eksen", zorder=0)
        for cap, (lab, col, lw) in sty.items():
            if (sid, cap) not in traces: continue
            tr = traces[(sid, cap)]; s, e, _ = eksen.s_e(tr.lat.values, tr.lon.values)
            a1.plot(tr.lon, tr.lat, color=col, lw=lw, label=lab); a2.plot(s / 1000, e, color=col, lw=lw, label=lab)
        a2.axhline(0, color="#2a2", ls="--", lw=1.2, label="Taban (e=0)")
        a1.set_aspect(1 / np.cos(np.radians(41.1))); a1.grid(alpha=.3); a2.grid(alpha=.3)
        a1.legend(fontsize=8, loc="upper left"); a2.legend(fontsize=9)
        a2.set_xlabel("s (km)"); a2.set_ylabel("e (m), sağ +"); fig.suptitle(f"{sid} — resmi eksen (bogaz.Eksen)")
        plt.tight_layout(); plt.savefig(ROOT / "reports" / f"se_{sid}_resmi.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
