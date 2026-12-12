"""Teslim izini (iz_<id>.csv, 30 sn) görüntüleyici kaydına çevirir: runs/<id>__teslim/result.json

  .venv/bin/python -I scripts/iz_to_viewer.py teslim/finaller/final_01.json teslim/cikti [--dt 2]
Gemi konumu 30 sn'lik adımlar arasında görüntü için ara değerlenir (kayıt değişmez). Risk skoru ve CPA/TCPA
her örnekte yalnızca o ana kadar gelmiş trafik kayıtlarıyla hesaplanır.
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from kaptan import official as O
from kaptan.dynamics import DriftProfile, ShipModel, ShipParams, ShipState
from kaptan.geo import to_xy, Centerline
from kaptan.reference import ReferenceModel
from kaptan.sim import _build_result, make_risk, save_result, update_run_index


class _Cap:
    name = "yapay_kaptan"

    def __init__(self, path):
        self.path = path


def anomaliler(T, t0, t1, iz):
    """Senaryo trafiğinde AIS anomalileri. Her olay, ilk işaretlendiği kaydın zamanında (yalnızca o ana kadar
    gelmiş kayıtlarla) tespit edilir; görüntüleyici olayı ancak o andan sonra gösterir."""
    from kaptan import anomali as A
    P, Or = A.seritler(ROOT / "data/raw/v1_1/veri/statik_harita.geojson")
    akis = A.AkisAlani.yukle(ROOT / "data/model/akis_alani.npz")
    st = T.groupby("track_id")[["length_m", "ship_type"]].max()
    x = A.isaretle(T, st.length_m, P, Or, akis, st.ship_type)
    o = A.olaylar(x)
    if o.empty:
        return []
    o = o[(o.bas_ts >= t0 - 300) & (o.bas_ts <= t1)].sort_values("bas_ts", kind="stable").reset_index(drop=True)
    olat = np.interp(o.bas_ts, iz.ts, iz.lat); olon = np.interp(o.bas_ts, iz.ts, iz.lon)
    mes = np.hypot((o.lat.values - olat) * 111195.0, (o.lon.values - olon) * 111195.0 * np.cos(np.radians(41.1)))
    out = []
    for (_, r), m in zip(o.iterrows(), mes):
        out.append({"t": float(r.bas_ts), "t_end": float(r.bit_ts), "id": int(r.track_id), "tur": r.tur,
                    "ad": A.TURLER[r.tur][0], "grup": A.TURLER[r.tur][1], "lat": round(float(r.lat), 6),
                    "lon": round(float(r.lon), 6), "L": None if pd.isna(r.boy) else float(r.boy),
                    "ship_type": None if pd.isna(st.ship_type.get(r.track_id)) else int(st.ship_type.get(r.track_id)),
                    "own_dist_m": round(float(m), 0)})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scn"); ap.add_argument("cikti"); ap.add_argument("--dt", type=float, default=2.0)
    a = ap.parse_args()
    s = O.load(a.scn); sid = s["senaryo_id"]
    iz = pd.read_csv(Path(a.cikti) / f"iz_{sid}.csv")
    g = s["gemi"]
    prm = ShipParams.from_dims(g["length_m"], g["beam_m"], g["draft_m"])
    model = ShipModel(prm, DriftProfile(prm.cls))
    ref = ReferenceModel.load(); cl = ref.centerline
    T = O.clean_records(s["trafik"])
    t0, t1 = float(iz.ts.iloc[0]), float(iz.ts.iloc[-1])
    truth = O.TruthTraffic(T, t0, t1, a.dt, 180)
    seen = O.CausalTraffic(T, t0, t1, a.dt, 180)
    risk = make_risk(prm, model)
    tt = np.arange(t0, t1 + 1e-9, a.dt)
    x30, y30 = to_xy(iz.lat.values, iz.lon.values)
    x, y = np.interp(tt, iz.ts, x30), np.interp(tt, iz.ts, y30)
    # rota: hareket yönünden (görüntüde düzgün dönüş); hız: adım hızları arası doğrusal
    cog_u = np.degrees(np.unwrap(np.radians(iz.cog.values)))
    cog = np.interp(tt, iz.ts, cog_u) % 360
    sog = np.interp(tt, iz.ts, iz.sog.values)
    rot = np.r_[0, np.diff(np.interp(tt, iz.ts, cog_u)) / a.dt * 60]
    s_, d_ = cl.project(x, y)
    log, min_d = [], {}
    nearest = {"large": {"hull_m": np.inf}, "small": {"hull_m": np.inf}}
    for i, t in enumerate(tt):
        own = ShipState(t, float(x[i]), float(y[i]), float(cog[i]), float(sog[i]), float(rot[i]))
        rk = risk.assess(own, seen.snapshot(t), float(s_[i]), float(d_[i]))
        sn = truth.snapshot(t)
        dc = np.hypot(sn["x"] - own.x, sn["y"] - own.y)
        for tid, dd, lg in zip(sn["id"], dc, sn["large"]):
            if dd < min_d.get(tid, np.inf):
                min_d[tid] = float(dd)
            k = "large" if lg else "small"
            if dd < nearest[k]["hull_m"]:
                nearest[k] = {"hull_m": float(dd), "track_id": int(tid), "t": float(t)}
        log.append({**rk, "t": t, "x": own.x, "y": own.y, "cog": own.cog, "sog": own.sog, "rot": own.rot,
                    "heading": own.cog, "s": float(s_[i]), "d": float(d_[i])})
    L = pd.DataFrame(log)
    from kaptan.geo import resample_polyline
    px, py = resample_polyline(x30, y30, 5.0)
    res = _build_result({"name": sid}, prm, _Cap(Centerline(px, py)), L, truth, min_d, nearest, [])
    res["meta"]["captain"] = "yapay kaptan (teslim izi)"
    res["anomalies"] = anomaliler(T, t0, t1, iz)
    save_result(res, ROOT / "runs" / f"{sid}__teslim")
    update_run_index(ROOT / "runs")
    print(sid, "->", f"runs/{sid}__teslim", f"risk maks {res['metrics']['risk_max']:.0f}")


if __name__ == "__main__":
    main()
