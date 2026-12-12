"""Kaptan karşılaştırma tablosu + grafik (runs/eval_*.csv) -> reports/captain_comparison.{csv,png}"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
NAMES = {"ghost": "Gerçek kaptan", "profile": "v0 rota takibi", "bc": "Taklit (BC)",
         "safe": "Rota + güvenlik", "bc_safe": "Taklit + güvenlik", "bc_safe_half": "½ Taklit + güvenlik"}
rows = []
for k, n in NAMES.items():
    f = ROOT / "runs" / f"eval_{k}.csv"
    if not f.exists(): continue
    D = pd.read_csv(f)
    if len(D) < 381: continue
    rows.append({"kaptan": n, "carpisma_bizim_%": 100 * D.collision_large_ours.mean() if "collision_large_ours" in D else 100 * D.collision_large.mean(),
                 "yakin_durum_%": 100 * (D.n_events_large_ours > 0).mean() if "n_events_large_ours" in D else 100 * (D.n_events_large > 0).mean(),
                 "en_yakin_buyuk_m": D.min_hull_large_m.median(), "gercekten_sapma_m": D.ghost_xte_rms_m.median(),
                 "sure_farki_dk": D.ghost_dt_min.abs().median()})
T = pd.DataFrame(rows).round(1); T.to_csv(ROOT / "reports/captain_comparison.csv", index=False); print(T.to_string(index=False))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
cols = ["#888", "#c44", "#e9a", "#2a7", "#37c", "#7ac"][:len(T)]
for a, c, t in zip(ax, ["carpisma_bizim_%", "en_yakin_buyuk_m", "gercekten_sapma_m"],
                   ["Büyük gemiyle çarpışma (%, bizim sorumluluk)", "Büyük gemiye en yakın gövde mesafesi (m, medyan)",
                    "Gerçek kaptanın rotasından sapma (m RMS, medyan)"]):
    a.barh(T.kaptan, T[c], color=cols); a.set_title(t, fontsize=10); a.invert_yaxis()
    for i, v in enumerate(T[c]): a.text(v, i, f" {v:g}", va="center", fontsize=9)
plt.tight_layout(); plt.savefig(ROOT / "reports/captain_comparison.png", dpi=110)
