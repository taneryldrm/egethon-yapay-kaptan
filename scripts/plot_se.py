"""Organizatörün değerlendirme görünümü: harita izi + eksen boyunca s (km) / yanal sapma e (m, sağ +).

  .venv/bin/python -I scripts/plot_se.py [senaryo_adı ...]
Girdi: runs/<senaryo>__<kaptan>/result.json   Çıktı: reports/se_<senaryo>.png + reports/se_summary.csv
Siyah = gerçek tanker (ghost), kesikli yeşil = eksen takipçisi (e = 0, organizatörün "Taban"ı),
turuncu = v0 rota takibi, mavi = bizim kaptan (safe), mor = taklit + güvenlik (bc_safe).
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from kaptan.geo import Centerline, to_xy

CL = Centerline.load(ROOT / "data/model/centerline.csv")
STYLE = {"ghost": ("Gerçek", "k", "-", 1.6), "profile": ("v0 rota takibi", "#e08a1e", "-", 1.0),
         "safe": ("Yapay kaptan (safe)", "#1f6fd1", "-", 1.6), "bc_safe": ("Taklit + güvenlik", "#7b3fc4", "-", 1.2)}


def se(lat, lon):
    """Eksen üzerine izdüşüm; eksenin iki ucunun dışında kalan noktalar NaN (izdüşüm orada anlamsız)."""
    x, y = to_xy(np.asarray(lat), np.asarray(lon)); s, e = CL.project(x, y)
    out = (s < 0) | (s > CL.length); s, e = s.astype(float), e.astype(float); s[out] = e[out] = np.nan
    return s, e


def load(scn):
    out = {}
    for cap in STYLE:
        f = ROOT / "runs" / f"{scn}__{cap}" / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            if cap == "ghost" or "ghost" not in out:
                g = r["ghost"]; out.setdefault("ghost", (np.array(g["t"]), np.array(g["lat"]), np.array(g["lon"])))
            if cap != "ghost":
                o = r["own"]; out[cap] = (np.array(o["t"]), np.array(o["lat"]), np.array(o["lon"]), r["metrics"])
    return out


def rms_vs_ghost(s, e, sg, eg):
    k = ~np.isnan(sg); sg, eg = sg[k], eg[k]
    m = (s > sg.min()) & (s < sg.max()); o = np.argsort(sg)
    return float(np.sqrt(np.mean((e[m] - np.interp(s[m], sg[o], eg[o])) ** 2))) if m.any() else np.nan


def plot(scn):
    D = load(scn)
    if "ghost" not in D: print("atlandı:", scn); return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1, 1.6]})
    lat0, lon0 = np.array(json.loads((ROOT / "runs" / f"{scn}__safe/result.json").read_text())["chart"]["centerline"]) \
        if (ROOT / "runs" / f"{scn}__safe/result.json").exists() else (None, None)
    if lat0 is not None: a1.plot(lon0, lat0, color="#bbb", lw=4, label="Eksen", zorder=0)
    _, gl, gn = D["ghost"]; sg, eg = se(gl, gn)
    rows = []
    for cap, (lab, col, ls, lw) in STYLE.items():
        if cap not in D: continue
        lat, lon = D[cap][1], D[cap][2]; s, e = se(lat, lon)
        a1.plot(lon, lat, color=col, ls=ls, lw=lw, label=lab)
        a2.plot(s / 1000, e, color=col, ls=ls, lw=lw, label=lab)
        if cap != "ghost":
            m = D[cap][3]
            rows.append({"senaryo": scn, "kaptan": cap, "gercege_rms_m": round(rms_vs_ghost(s, e, sg, eg), 1),
                         "max_abs_e_m": round(float(np.nanmax(np.abs(e))), 1),
                         "en_yakin_buyuk_m": round(m["min_hull_large_m"], 1),
                         "carpisma_bizim": bool(m.get("collision_large_ours", False)),
                         "sure_dk": round(m["duration_min"], 1)})
    a2.axhline(0, color="#2a2", ls="--", lw=1.2, label="Taban (eksen, e=0)")
    a1.set_xlabel("boylam"); a1.set_ylabel("enlem"); a1.set_aspect(1 / np.cos(np.radians(41.1))); a1.legend(fontsize=8, loc="upper left")
    a1.grid(alpha=.3); a2.grid(alpha=.3); a2.legend(fontsize=9)
    a2.set_xlabel("s (km) — eksen boyunca"); a2.set_ylabel("e (m) — yanal sapma, sağ +")
    txt = "   ".join(f"{STYLE[r['kaptan']][0]}: gerçeğe RMS {r['gercege_rms_m']:.0f} m, en yakın büyük gemi {r['en_yakin_buyuk_m']:.0f} m"
                     for r in rows if r["kaptan"] in ("safe", "bc_safe"))
    fig.suptitle(f"{scn} — {txt}", fontsize=10)
    plt.tight_layout(); out = ROOT / "reports" / f"se_{scn}.png"; plt.savefig(out, dpi=110); plt.close(fig)
    print("yazıldı:", out.relative_to(ROOT)); return rows


if __name__ == "__main__":
    names = sys.argv[1:] or sorted({p.name.split("__")[0] for p in (ROOT / "runs").glob("replay_*__*")})
    rows = [r for n in names for r in plot(n)]
    T = pd.DataFrame(rows); T.to_csv(ROOT / "reports/se_summary.csv", index=False); print(T.to_string(index=False))
