"""Simülatör: gerçek AIS trafiği + bizim gemi (model) + kaptan.

Senaryo JSON (bizim format; organizatör formatı gelince adaptör yazılacak):
{
  "name": "...",
  "own_ship": {"length": 183, "beam": 32, "draft": 11.0},
  "start":    {"t": <unix s>, "lat": .., "lon": .., "cog": .., "sog": ..},
  "t_max_s":  9000,
  "traffic":  {"source": "ais", "exclude_track_ids": [..]},
  "ghost":    {"transit_id": "S2N_..."}          # isteğe bağlı: karşılaştırılacak gerçek gemi
}
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import Polygon, distance

from .dynamics import DriftProfile, ShipModel, ShipParams, ShipState, hull_polygon
from .geo import Centerline, default_paths, resample_polyline, to_latlon, to_xy
from .traffic import TrafficReplay
from .risk import RiskAssessor, cpa_tcpa, velocity

_REF = {}


def _ref_model():
    from .reference import ReferenceModel
    if "m" not in _REF:
        _REF["m"] = ReferenceModel.load()
    return _REF["m"]


def make_risk(prm, model, excl_transits=None):
    from .reference import lane_bounds
    ref = _ref_model()
    p = ref.profile_for(prm.length, prm.draft, prm.beam, exclude=excl_transits)
    v_hi = pd.Series(p["v_hi"]).interpolate(limit_direction="both").values
    lo, hi = lane_bounds(ref, 0.5, 99.5)
    return RiskAssessor(ref.centerline, p["s"], v_hi, lo, hi, prm, model)

CLOSE_M = 1500.0       # gövde-gövde mesafesi hesaplanacak eşik (merkez mesafesi)
KEEP_TRAFFIC_M = 3000  # görselleştirmeye eklenecek gemiler (bize bu kadar yaklaşanlar)
TRAFFIC_SAMPLE_S = 10


def load_scenario(path):
    return json.loads(Path(path).read_text())


def load_ghost(transit_id, processed_dir=None):
    P = Path(processed_dir or default_paths()["processed"])
    p = pd.read_parquet(P / "transit_points.parquet", filters=[("transit_id", "==", transit_id)])
    return p.sort_values("ts")


def run_scenario(scn, captain, dt=2.0, verbose=True):
    t_wall = time.time()
    o = scn["own_ship"]
    prm = ShipParams.from_dims(o["length"], o["beam"], o["draft"])
    model = ShipModel(prm, DriftProfile(prm.cls))
    st0 = scn["start"]
    x0, y0 = to_xy(st0["lat"], st0["lon"])
    own = ShipState(float(st0["t"]), float(x0), float(y0), float(st0["cog"]), float(st0["sog"]))
    t0, t_end = own.t, own.t + scn.get("t_max_s", 9000)
    excl = scn.get("traffic", {}).get("exclude_track_ids", [])
    # organizatör senaryosu (kaptan/official.py): trafik hazır gelir; kaptan yalnızca nedensel görünümü görür
    traffic = scn.get("_traffic") or TrafficReplay(t0, t_end, dt, exclude=excl)
    seen = scn.get("_traffic_causal") or traffic
    excl_tr = scn.get("_exclude_transits") or ([scn["ghost"]["transit_id"]] if scn.get("ghost") else None)
    env = {"model": model, "exclude_transits": excl_tr, "traffic": seen}
    exit_lat = scn.get("exit_lat")
    cap_done = False
    captain.reset(prm, own, env)
    risk = make_risk(prm, model, env["exclude_transits"])
    ref_cl = Centerline.load(default_paths()["model"] / "centerline.csv")

    log, min_d = [], {}
    nearest = {"large": {"hull_m": np.inf}, "small": {"hull_m": np.inf}}
    events, in_conflict = [], {}
    while own.t <= t_end:
        if hasattr(captain, "forced_state"):
            own = captain.forced_state(own)
        snap = traffic.snapshot(own.t)
        if not cap_done:
            rc, vc, info = captain.act(own.t, own, seen.snapshot(own.t) if seen is not traffic else snap)
        else:                      # kaptanın rotası bitti, çıkış enlemine kadar dümen orta, hız sabit
            rc, vc, info = 0.0, own.sog, {}
        # mesafeler
        dx, dy = snap["x"] - own.x, snap["y"] - own.y
        dc = np.hypot(dx, dy)
        hull_min, hull_id = np.inf, None
        close = np.where(dc < CLOSE_M)[0]
        if len(close):
            P_own = Polygon(hull_polygon(own.x, own.y, own.heading, prm.length, prm.beam))
            for j in close:
                P_o = Polygon(hull_polygon(snap["x"][j], snap["y"][j], snap["heading"][j], snap["L"][j], snap["B"][j]))
                hd = float(distance(P_own, P_o))
                tid = int(snap["id"][j]); cat_ = "large" if snap["large"][j] else "small"
                if hd < hull_min:
                    hull_min, hull_id = hd, tid
                if hd < nearest[cat_]["hull_m"]:
                    nearest[cat_] = {"hull_m": hd, "track_id": tid, "t": own.t}
                # olay kaydı: gövde mesafesi < 0.5 L (büyük gemi) / 50 m (küçük tekne)
                thr = 0.5 * prm.length if cat_ == "large" else 50.0
                if hd < thr and tid not in in_conflict:
                    in_conflict[tid] = len(events)
                    so, do = ref_cl.project([snap["x"][j]], [snap["y"][j]])
                    s_own, d_own = ref_cl.project([own.x], [own.y])
                    rel = float(abs(((snap["heading"][j] - ref_cl.heading_at(so[0])) + 180) % 360 - 180))
                    ds_ = float(so[0] - s_own[0])
                    overtaker = rel < 35 and ds_ < 0 and snap["sog"][j] > own.sog + 0.3
                    events.append({"t": own.t, "track_id": tid, "kind": cat_, "min_hull_m": hd,
                                   "ds_m": ds_, "dd_m": float(do[0] - d_own[0]), "rel_heading": rel,
                                   "other_sog": float(snap["sog"][j]), "own_sog": own.sog,
                                   "geometry": "arkadan_sollayan" if overtaker else
                                               ("ayni_yon_onde" if rel < 35 else
                                                ("karsi_yon" if rel > 145 else "kesisen")),
                                   "their_duty": bool(overtaker)})
                elif tid in in_conflict:
                    ev = events[in_conflict[tid]]
                    ev["min_hull_m"] = min(ev["min_hull_m"], hd)
                    if hd > 1.5 * thr:
                        del in_conflict[tid]
        for tid, d in zip(snap["id"], dc):
            if d < min_d.get(tid, np.inf):
                min_d[tid] = float(d)
        s_ref, d_ref = ref_cl.project([own.x], [own.y])
        rk = risk.assess(own, snap, float(s_ref[0]), float(d_ref[0]))
        log.append({**rk, "t": own.t, "x": own.x, "y": own.y, "cog": own.cog, "sog": own.sog, "rot": own.rot,
                    "heading": own.heading, "rot_cmd": rc, "sog_cmd": vc, "s": float(s_ref[0]),
                    "d": float(d_ref[0]), "hull_min_m": hull_min, "hull_min_id": hull_id, **info})
        if exit_lat is None:
            if captain.done(own):
                break
        else:
            cap_done = cap_done or captain.done(own)
            if to_latlon(own.x, own.y)[0] >= exit_lat:
                break
        own = model.step(own, rc, vc, dt, s_along=float(s_ref[0]))

    L = pd.DataFrame(log)
    res = _build_result(scn, prm, captain, L, traffic, min_d, nearest, events)
    res["meta"]["wall_s"] = round(time.time() - t_wall, 1)
    if verbose:
        m = res["metrics"]
        print(f"[{scn.get('name')}] {m['duration_min']:.1f} dk | büyük gemiye en yakın {m['min_hull_large_m']:.0f} m "
              f"({m['n_events_large']} olay) | küçük tekneye en yakın {m['min_hull_small_m']:.0f} m ({m['n_events_small']} olay)"
              + (f" | gerçek gemiden sapma RMS {m['ghost_xte_rms_m']:.0f} m, süre farkı {m['ghost_dt_min']:+.1f} dk"
                 if "ghost_xte_rms_m" in m else "") + f" | {res['meta']['wall_s']} sn")
    return res, L


def _build_result(scn, prm, captain, L, traffic, min_d, nearest, events):
    lat, lon = to_latlon(L.x.values, L.y.values)
    own = {"t": L.t.round(1).tolist(), "lat": np.round(lat, 6).tolist(), "lon": np.round(lon, 6).tolist(),
           **{k: L[k].round(2).tolist() for k in ["cog", "sog", "rot", "heading", "s", "d"]},
           **{k: L[k].round(1).tolist() for k in ["risk", "risk_collision", "risk_grounding", "risk_speed",
                                                   "risk_maneuver"]},
           **{k: (L[k].round(1).where(L[k].notna(), None).tolist() if k in L else [])
              for k in ["risk_target", "risk_target_cpa", "risk_target_tcpa", "risk_target_range"]},
           **{k: (L[k].round(1).tolist() if k in L else []) for k in ["offset", "v_cmd"]},
           "intervened": (L["intervened"].fillna(False).astype(bool).tolist() if "intervened" in L else [])}
    t_first, t_last = L.t.iloc[0], L.t.iloc[-1]
    metrics = {"duration_min": (t_last - t_first) / 60,
               "min_hull_large_m": float(nearest["large"]["hull_m"]),
               "min_hull_large_id": nearest["large"].get("track_id"), "min_hull_large_t": nearest["large"].get("t"),
               "min_hull_small_m": float(nearest["small"]["hull_m"]),
               "min_hull_small_id": nearest["small"].get("track_id"), "min_hull_small_t": nearest["small"].get("t"),
               "collision_large": bool(nearest["large"]["hull_m"] <= 0),
               "collision_small": bool(nearest["small"]["hull_m"] <= 0),
               "n_events_large": sum(e["kind"] == "large" for e in events),
               "n_events_large_ours": sum(e["kind"] == "large" and not e["their_duty"] for e in events),
               "collision_large_ours": any(e["kind"] == "large" and not e["their_duty"] and e["min_hull_m"] <= 0
                                           for e in events),
               "n_events_small": sum(e["kind"] == "small" for e in events),
               "n_within_500m": int(sum(1 for v in min_d.values() if v < 500)),
               "max_abs_rot": float(L.rot.abs().max()), "mean_sog": float(L.sog.mean()),
               "risk_max": float(L.risk.max()), "risk_mean": float(L.risk.mean()),
               "risk_high_min": float((L.risk >= 60).sum() * (L.t.diff().median() or 2) / 60),
               "risk_med_min": float(((L.risk >= 30) & (L.risk < 60)).sum() * (L.t.diff().median() or 2) / 60)}
    ghost = None
    if scn.get("ghost"):
        g = load_ghost(scn["ghost"]["transit_id"])
        g = g[(g.ts >= t_first - 60) & (g.ts <= t_last + 3600)]
        gl, gn = to_latlon(g.cx_m.values, g.cy_m.values)
        ghost = {"t": g.ts.tolist(), "lat": np.round(gl, 6).tolist(), "lon": np.round(gn, 6).tolist(),
                 "heading": g.heading_f.round(1).tolist(), "sog": g.sog_calc.round(2).tolist()}
        core = g[g.in_core]
        px, py = resample_polyline(core.cx_m.values, core.cy_m.values, 5.0)
        gpath = Centerline(px, py)
        s, e = gpath.project(L.x.values, L.y.values)
        inside = (s > 0) & (s < gpath.length)
        metrics["ghost_xte_rms_m"] = float(np.sqrt(np.mean(e[inside] ** 2)))
        metrics["ghost_xte_max_m"] = float(np.abs(e[inside]).max())
        metrics["ghost_dt_min"] = metrics["duration_min"] - (core.ts.iloc[-1] - core.ts.iloc[0]) / 60
    # görselleştirme için trafik (bize yaklaşan gemiler, 10 s örnekleme)
    step = max(1, int(round(TRAFFIC_SAMPLE_S / traffic.dt)))
    ks = np.arange(traffic.index(t_first), traffic.index(t_last) + 1, step)
    tr = []
    for i, tid in enumerate(traffic.ids):
        if min_d.get(tid, np.inf) > KEEP_TRAFFIC_M:
            continue
        x, y = traffic.X[i, ks], traffic.Y[i, ks]
        ok = np.isfinite(x)
        la, lo = to_latlon(x[ok], y[ok])
        tt = traffic.t[ks][ok]
        ox, oy = np.interp(tt, L.t, L.x), np.interp(tt, L.t, L.y)
        ovx, ovy = velocity(np.interp(tt, L.t, L.sog), np.degrees(np.unwrap(np.radians(np.interp(tt, L.t, np.degrees(np.unwrap(np.radians(L.cog))))))) % 360)
        tvx, tvy = velocity(traffic.SOG[i, ks][ok], traffic.COG[i, ks][ok])
        cpa_, tcpa_ = cpa_tcpa(ox, oy, ovx, ovy, x[ok], y[ok], tvx, tvy)
        cpa_, tcpa_ = np.atleast_1d(cpa_), np.atleast_1d(tcpa_)
        tr.append({"cpa": np.round(cpa_, 0).tolist(), "tcpa": np.round(tcpa_, 0).tolist(), "id": int(tid), "L": float(traffic.L[i]), "B": float(traffic.B[i]),
                   "ship_type": None if pd.isna(traffic.ship_type[i]) else int(traffic.ship_type[i]),
                   "t": traffic.t[ks][ok].round(1).tolist(), "lat": np.round(la, 6).tolist(),
                   "lon": np.round(lo, 6).tolist(), "heading": np.round(traffic.HDG[i, ks][ok], 1).tolist(),
                   "sog": np.round(traffic.SOG[i, ks][ok], 2).tolist(), "min_dist_m": round(min_d[tid], 1),
                   "large": bool(traffic.large[i])})
    chart = _chart_layers(captain)
    meta = {"scenario": scn.get("name"), "captain": getattr(captain, "name", "?"), "dt": traffic.dt,
            "own_ship": {"length": prm.length, "beam": prm.beam, "draft": prm.draft, "class": prm.cls}}
    return {"meta": meta, "metrics": metrics, "events": events, "own": own, "ghost": ghost, "traffic": tr,
            "chart": chart}


BRIDGES = [  # ad, lat, lon, ana açıklık (m), deniz seviyesinden yükseklik (m)
    ("15 Temmuz Şehitler Köprüsü", 41.0453, 29.0342, 1074, 64),
    ("Fatih Sultan Mehmet Köprüsü", 41.0911, 29.0612, 1090, 64),
    ("Yavuz Sultan Selim Köprüsü", 41.2020, 29.1130, 1408, 70),
]


def _chart_layers(captain):
    """Görselleştirme katmanları: orta hat, şerit zarfı, kaptanın planlı yolu, köprüler."""
    from .reference import lane_bounds
    ref = _ref_model()
    cl = ref.centerline
    sg = np.arange(0, cl.length, 50.0)
    out = {}
    la, lo = to_latlon(*cl.to_xy(sg, 0 * sg)); out["centerline"] = [np.round(la, 6).tolist(), np.round(lo, 6).tolist()]
    lo_, hi_ = lane_bounds(ref, 0.5, 99.5)
    for name, b in (("lane_lo", lo_), ("lane_hi", hi_)):
        la, lo = to_latlon(*cl.to_xy(ref.s_grid, b))
        out[name] = [np.round(la, 6).tolist(), np.round(lo, 6).tolist()]
    path = getattr(captain, "path", None)
    if path is not None:
        ss = np.arange(0, path.length, 50.0)
        la, lo = to_latlon(np.interp(ss, path.s, path.x), np.interp(ss, path.s, path.y))
        out["plan"] = [np.round(la, 6).tolist(), np.round(lo, 6).tolist()]
    br = []
    for name, la, lo, span, h in BRIDGES:
        s_b, _ = cl.project(*to_xy([la], [lo]))
        br.append({"name": name, "lat": la, "lon": lo, "span": span, "height": h,
                   "heading": float(cl.heading_at(float(s_b[0])))})
    out["bridges"] = br
    return out


def save_result(res, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    def clean(o):
        if isinstance(o, float) and not np.isfinite(o):
            return None
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return clean(float(o))
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return o
    (out / "result.json").write_text(json.dumps(clean(res), ensure_ascii=False))
    (out / "meta.json").write_text(json.dumps(clean({"meta": res["meta"], "metrics": res["metrics"]}), ensure_ascii=False))
    update_run_index(out.parent)
    return out / "result.json"


def update_run_index(runs_dir):
    """runs/index.json: görselleştiricinin senaryo listesi."""
    runs_dir = Path(runs_dir); items = []
    for m in sorted(runs_dir.glob("*/meta.json")):
        d = json.loads(m.read_text()); mt = d["metrics"]
        lab = f"{d['meta']['scenario']} · {d['meta']['captain']} · risk maks {mt.get('risk_max', 0):.0f}"
        items.append({"path": f"/runs/{m.parent.name}/result.json", "label": lab, "mtime": m.stat().st_mtime})
    items.sort(key=lambda x: -x["mtime"])
    (runs_dir / "index.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
