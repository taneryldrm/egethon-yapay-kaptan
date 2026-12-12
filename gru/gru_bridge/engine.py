import json
from pathlib import Path
import numpy as np
import pandas as pd
from .bogaz import ilerlet
from .model import Captain, velocity


def contacts(state, traffic, limits):
    now = state["ts"]
    start, end = traffic.ts.searchsorted([now - limits["kayit_yasi_max_sn"], now + 1])
    w = traffic.iloc[start:end].drop_duplicates("track_id", keep="last")
    w = w[(w.sog < 102.2) & (w.cog < 360)]
    lat, lon = ilerlet(
        w.lat.values, w.lon.values, w.cog.values, w.sog.values, now - w.ts.values
    )
    pos = np.column_stack(
        [(lon - state["lon"]) * np.cos(np.radians(state["lat"])), lat - state["lat"]]
    )
    pos = np.radians(pos) * 6371008.8
    near = np.linalg.norm(pos, axis=1) <= limits["yaricap_nm"] * 1852
    pos = pos[near]
    speed = velocity(w.cog.values[near], w.sog.values[near])
    rel = speed - velocity(state["cog"], state["sog"])
    square = (rel * rel).sum(axis=1)
    tcpa = np.divide(
        -(pos * rel).sum(axis=1), square, out=np.zeros_like(square), where=square > 0
    )
    cpa = np.linalg.norm(pos + rel * np.maximum(tcpa, 0)[:, None], axis=1) / 1852
    rows = [(now, int(i), d, t) for i, d, t in zip(w.track_id.values[near], cpa, tcpa)]
    return rows, pos, speed, w.loc[near], lat[near], lon[near]


def command(state, captain, f, pos, speed, dt):
    course, sog = captain.decide(state, pos, speed, dt)
    turn = f["rota_degisim_max_derece"]
    change = f["hiz_degisim_max_kn"]
    lower = max(f["sog_min_kn"], state["sog"] - change)
    upper = min(f["sog_max_kn"], state["sog"] + change)
    delta = np.clip((course - state["cog"] + 180) % 360 - 180, -turn, turn)
    sog = np.clip(sog, lower, upper)
    # Compare nearby legal actions only for predicted close approaches.
    if len(pos):
        times = np.array([dt, 2 * dt, 3 * dt])

        def clearance(turns, knots):
            own = velocity(state["cog"] + turns, knots)
            relative = speed[None, :, :] - own[:, None, :]
            future = (
                pos[None, :, None, :]
                + relative[:, :, None, :] * times[None, None, :, None]
            )
            return np.linalg.norm(future, axis=-1).min(axis=1)

        if clearance(np.array([delta]), np.array([sog])).min() < 115:
            turns, knots = np.meshgrid(
                np.r_[delta, np.linspace(-turn, turn, 15)], [sog, lower, upper]
            )
            turns, knots = turns.ravel(), knots.ravel()
            distances = clearance(turns, knots)
            penalty = np.maximum(0, 120 - distances) ** 2 @ [1.0, 0.6, 0.25]
            cost = penalty + (turns - delta) ** 2 + 80 * (knots - sog) ** 2
            cost += 3 * np.maximum(0, np.abs(turns - delta) - 7) ** 2
            choice = cost.argmin()
            delta, sog = turns[choice], knots[choice]
    return round(float((state["cog"] + delta) % 360), 6) % 360, round(float(sog), 6)


def frames(path, version="v2"):
    """Generate one state and its outgoing decision per simulation tick."""
    if version not in ("v1", "v2"):
        raise ValueError("Choose v1 or v2")
    scenario = json.loads(Path(path).read_text(encoding="utf-8"))
    dt = scenario["adim_sn"]
    state = dict(scenario["baslangic"], t=0)
    captain = Captain(scenario["gemi"], state["sog"], version)
    tr = pd.DataFrame(scenario["trafik"])
    tr = tr[(tr.lat.abs() <= 90) & (tr.lon.abs() <= 180)].sort_values(
        "ts", kind="stable"
    )
    end = scenario["t0_ts"] + scenario["bitis"]["max_sure_sn"]
    while True:
        rows, pos, speed, ships, lat, lon = contacts(state, tr, scenario["cpa_kontrol"])
        traffic = []
        for i, ship in enumerate(ships.itertuples(index=False)):
            item = dict(
                track_id=rows[i][1],
                lat=float(lat[i]),
                lon=float(lon[i]),
                cog=float(ship.cog),
                sog=float(ship.sog),
                cpa_nm=float(rows[i][2]),
                tcpa_sn=float(rows[i][3]),
                source_ts=int(ship.ts),
            )
            for key in ("heading", "length_m", "beam_m", "draft_m", "ship_type"):
                value = getattr(ship, key, None)
                item[key] = None if pd.isna(value) else float(value)
            traffic.append(item)
        arrived = state["lat"] >= scenario["bitis"]["cikis_enlemi"]
        done = arrived or state["ts"] + dt > end
        decision = None
        if not done:
            cog, sog = command(state, captain, scenario["fizik"], pos, speed, dt)
            decision = dict(captain.last, final_cog=cog, final_sog=sog)
        yield dict(
            scenario=scenario["senaryo_id"],
            model=version,
            elapsed_s=state["ts"] - scenario["t0_ts"],
            dt=dt,
            ship=scenario["gemi"],
            state=state.copy(),
            traffic=traffic,
            decision=decision,
            done=done,
            arrived=arrived,
        )
        if done:
            break
        next_lat, next_lon = ilerlet(state["lat"], state["lon"], cog, sog, dt)
        state = dict(
            t=state["t"] + 1,
            ts=state["ts"] + dt,
            lat=next_lat,
            lon=next_lon,
            cog=cog,
            sog=sog,
        )
