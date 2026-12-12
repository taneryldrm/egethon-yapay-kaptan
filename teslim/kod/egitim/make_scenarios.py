"""Adım 0.4: Gerçek geçişlerden "yeniden oynatma" senaryoları üretir.

Her kullanılabilir S->N geçiş için trafik yoğunluğu ölçülür (gerçek tankere 1 km / 500 m içinde
yaklaşan farklı gemi sayısı, 50 m+). Sonra:
  - data/model/transit_busyness.csv  (tüm geçişler)
  - scenarios/replay_<sınıf>_<yoğun|normal>.json  (her sınıftan en yoğun + medyan yoğunlukta bir tane)
  - --all ile tüm geçişler için senaryo (değerlendirme için scenarios/all/)

Kullanım: .venv/bin/python -I scripts/make_scenarios.py [--all]
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from kaptan.geo import to_latlon, to_xy
from kaptan.reference import size_class

P = ROOT / "data" / "processed"


def scenario_for(row, g):
    core = g[g.in_core].sort_values("ts")
    f = core.iloc[0]
    lat, lon = to_latlon(f.cx_m, f.cy_m)
    return {
        "name": f"replay_{row.transit_id}",
        "description": f"Gerçek geçiş {row.transit_id} ({row.t_in_utc}), L={row.length_m:.0f} m, "
                       f"T={row.draft_m} m; o anki gerçek AIS trafiği",
        "own_ship": {"length": float(row.length_m), "beam": float(row.beam_m), "draft": float(row.draft_m)},
        "start": {"t": float(f.ts), "lat": float(lat), "lon": float(lon),
                  "cog": float(f.cog_calc), "sog": float(f.sog_calc)},
        "t_max_s": int((row.t_out - row.t_in) + 45 * 60),
        "traffic": {"source": "ais", "exclude_track_ids": [int(row.track_id)]},
        "ghost": {"transit_id": row.transit_id, "track_id": int(row.track_id)},
    }


def main(write_all=False):
    cat = pd.read_csv(P / "transits_catalog.csv")
    cat = cat[(cat.direction == "S2N") & cat.usable].reset_index(drop=True)
    pts = pd.read_parquet(P / "transit_points.parquet")
    st = pd.read_parquet(P / "vessels_static.parquet").drop_duplicates("track_id", keep="last").set_index("track_id")
    big_ids = set(st.index[st.length_m >= 50])
    day_cache = {}

    def day(d):
        if d not in day_cache:
            x = pd.read_parquet(P / "traffic" / f"ais_{d}.parquet", columns=["track_id", "ts", "lat", "lon"])
            x["bin"] = (x.ts // 10).astype(int)
            x = x.drop_duplicates(["track_id", "bin"])
            x["x"], x["y"] = to_xy(x.lat.values, x.lon.values)
            day_cache[d] = x
        return day_cache[d]

    rows = []
    for _, r in cat.iterrows():
        g = pts[(pts.transit_id == r.transit_id) & pts.in_core]
        own = pd.DataFrame({"bin": (g.ts // 10).astype(int), "ox": g.x_m, "oy": g.y_m}).drop_duplicates("bin")
        days = sorted({pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d") for t in (r.t_in, r.t_out)})
        oth = pd.concat([day(d) for d in days if (P / "traffic" / f"ais_{d}.parquet").exists()])
        oth = oth[(oth.track_id != r.track_id) & oth.bin.between(own.bin.min(), own.bin.max())]
        m = oth.merge(own, on="bin")
        m["d"] = np.hypot(m.x - m.ox, m.y - m.oy)
        md = m.groupby("track_id").d.min()
        md_big = md[md.index.isin(big_ids)]
        rows.append({"transit_id": r.transit_id, "cls": size_class(r.length_m),
                     "n_1km": int((md_big < 1000).sum()), "n_500m": int((md_big < 500).sum()),
                     "min_dist_m": float(md_big.min()) if len(md_big) else np.nan})
    B = pd.DataFrame(rows)
    B.to_csv(ROOT / "data" / "model" / "transit_busyness.csv", index=False)
    print(B.groupby("cls")[["n_1km", "n_500m", "min_dist_m"]].describe().round(0).T.to_string())

    out = ROOT / "scenarios"; out.mkdir(exist_ok=True)
    catx = cat.set_index("transit_id")
    chosen = {}
    for cls, g in B.groupby("cls"):
        busy = g.sort_values(["n_500m", "n_1km"], ascending=False).iloc[0]
        med = g.iloc[(g.n_1km - g.n_1km.median()).abs().argsort().iloc[0]]
        chosen[f"replay_{cls}_yogun"] = busy.transit_id
        chosen[f"replay_{cls}_normal"] = med.transit_id
    for name, tid in chosen.items():
        scn = scenario_for(catx.loc[tid].rename(tid).to_frame().T.assign(transit_id=tid).iloc[0],
                           pts[pts.transit_id == tid])
        scn["name"] = name
        (out / f"{name}.json").write_text(json.dumps(scn, indent=2, ensure_ascii=False))
        b = B.set_index("transit_id").loc[tid]
        print(f"{name:24s} {tid}  1 km içinde {b.n_1km} gemi, 500 m içinde {b.n_500m}, en yakın {b.min_dist_m:.0f} m")
    if write_all:
        (out / "all").mkdir(exist_ok=True)
        for tid in cat.transit_id:
            scn = scenario_for(catx.loc[tid].rename(tid).to_frame().T.assign(transit_id=tid).iloc[0],
                               pts[pts.transit_id == tid])
            (out / "all" / f"{scn['name']}.json").write_text(json.dumps(scn, ensure_ascii=False))
        print("tüm senaryolar:", len(cat))


if __name__ == "__main__":
    main("--all" in sys.argv)
