"""Adım 1b: Tanker boğaz geçişlerini çıkarır, kinematik değerleri türetir.

Girdi : data/processed/traffic/*.parquet, data/processed/vessels_static.parquet
Çıktı : data/processed/transits_catalog.csv   -> geçiş başına bir satır
        data/processed/transit_points.parquet -> geçiş noktaları + türetilmiş alanlar

Yöntem
  1. Tanker (ship_type 80-89) izleri tüm günler boyunca track_id ile birleştirilir
     (track_id günler arası tutarlı; gece yarısını geçen geçişler bölünmez).
  2. Sıçrama filtresi: hem öncekine hem sonrakine göre ima edilen hızı > 35 kn olan nokta atılır.
  3. 10 dakikadan uzun boşlukta iz segmentlere bölünür.
  4. Kapılar: Güney  lat=41.005 (lon 28.975-29.02)  |  Kuzey lat=41.210 (lon 29.09-29.17).
     Güney kapısından yukarı geçip arada geri dönmeden kuzey kapısını geçen segment = S->N geçiş.
     Tersi N->S olarak (trafik analizi için) ayrıca kaydedilir.
  5. Türetilmiş alanlar (±30 s zaman penceresinde doğrusal regresyon):
     x_m, y_m (yerel düzlem, m), sog_calc, cog_calc, heading_f (dolgu), rot_calc (°/dk),
     cx_m, cy_m (anten ofseti a,b,c,d ile gemi merkezi).

Kullanım: .venv/bin/python -I scripts/extract_transits.py data/processed
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAT0, LON0 = 41.10, 29.05
M_PER_DEG_LAT = 111_132.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(LAT0))
KN = 0.514444

SOUTH_LAT, SOUTH_LON = 41.005, (28.975, 29.020)
NORTH_LAT, NORTH_LON = 41.210, (29.090, 29.170)
GAP_SPLIT_S = 600
JUMP_KN = 35
PAD_S = 20 * 60          # kapıların dışında tutulan yaklaşma/ayrılma süresi
WIN_S = 30               # türetme penceresi (±)


def to_xy(lat, lon):
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def load_tankers(P: Path):
    st = pd.read_parquet(P / "vessels_static.parquet")
    tk = st[st.ship_type.between(80, 89)]
    parts = []
    for f in sorted((P / "traffic").glob("ais_*.parquet")):
        date = f.stem[4:]
        ids = tk.loc[tk.date == date, "track_id"].unique()
        x = pd.read_parquet(f)
        x = x[x.track_id.isin(ids)].copy()
        x["date"] = date
        parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values(["track_id", "ts"]).drop_duplicates(["track_id", "ts"])
    return df, st


def drop_jumps(g: pd.DataFrame) -> pd.DataFrame:
    for _ in range(3):
        if len(g) < 5:
            return g
        x, y = to_xy(g.lat.values, g.lon.values)
        t = g.ts.values.astype(float)
        d = np.hypot(np.diff(x), np.diff(y))
        dt = np.maximum(np.diff(t), 1.0)
        v = d / dt / KN
        prev_bad = np.r_[False, v > JUMP_KN]
        next_bad = np.r_[v > JUMP_KN, False]
        bad = prev_bad & next_bad
        # uç noktalar: tek taraflı kontrol
        bad[0] = next_bad[0] and len(g) > 1 and v[0] > JUMP_KN * 2
        bad[-1] = prev_bad[-1] and v[-1] > JUMP_KN * 2
        if not bad.any() or bad.all():
            return g
        g = g[~bad]
    return g


def find_crossings(lat, lon, gate_lat, lon_rng):
    """lat dizisinde gate_lat'in geçildiği indeksler (+1 yukarı, -1 aşağı)."""
    s = np.sign(lat - gate_lat)
    idx = np.where((s[:-1] < 0) & (s[1:] >= 0) | (s[:-1] >= 0) & (s[1:] < 0))[0]
    out = []
    for i in idx:
        lo = (lon[i] + lon[i + 1]) / 2
        if lon_rng[0] <= lo <= lon_rng[1]:
            out.append((i, 1 if s[i + 1] >= 0 else -1))
    return out


def interp_time(t, lat, i, gate):
    f = (gate - lat[i]) / (lat[i + 1] - lat[i]) if lat[i + 1] != lat[i] else 0.5
    return t[i] + f * (t[i + 1] - t[i])


def transits_in_segment(seg):
    t = seg.ts.values.astype(float)
    lat, lon = seg.lat.values, seg.lon.values
    events = [(interp_time(t, lat, i, SOUTH_LAT), "S", d) for i, d in find_crossings(lat, lon, SOUTH_LAT, SOUTH_LON)]
    events += [(interp_time(t, lat, i, NORTH_LAT), "N", d) for i, d in find_crossings(lat, lon, NORTH_LAT, NORTH_LON)]
    events.sort()
    res = []
    for (ta, ga, da), (tb, gb, db) in zip(events, events[1:]):
        if ga == "S" and gb == "N" and da == 1 and db == 1:
            res.append(("S2N", ta, tb))
        elif ga == "N" and gb == "S" and da == -1 and db == -1:
            res.append(("N2S", ta, tb))
    return res


def regress_slope(t, v, win):
    """Her nokta için ±win s penceresinde v(t) eğimi (kayan toplamlarla, O(n))."""
    n = len(t)
    lo = np.searchsorted(t, t - win, "left")
    hi = np.searchsorted(t, t + win, "right")
    tc = t - t[0]
    c1 = np.r_[0, np.cumsum(tc)]; c2 = np.r_[0, np.cumsum(tc * tc)]
    cv = np.r_[0, np.cumsum(v)]; ctv = np.r_[0, np.cumsum(tc * v)]
    k = hi - lo
    st, stt, sv, stv = c1[hi] - c1[lo], c2[hi] - c2[lo], cv[hi] - cv[lo], ctv[hi] - ctv[lo]
    den = k * stt - st * st
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (k * stv - st * sv) / den
    slope[(k < 2) | (den <= 1e-9)] = np.nan
    return slope


def derive(p: pd.DataFrame, a, b, c, d) -> pd.DataFrame:
    p = p.copy()
    t = p.ts.values.astype(float)
    x, y = to_xy(p.lat.values, p.lon.values)
    p["x_m"], p["y_m"] = x, y
    vx, vy = regress_slope(t, x, WIN_S), regress_slope(t, y, WIN_S)
    p["sog_calc"] = np.hypot(vx, vy) / KN
    p["cog_calc"] = np.degrees(np.arctan2(vx, vy)) % 360
    # heading dolgu: AIS heading > (hareketliyse) AIS cog > hesaplanan cog
    hdg = p.heading.values.copy()
    src = np.where(~np.isnan(hdg), "ais", "")
    moving = (p.sog.fillna(p.sog_calc).values >= 1.5)
    use_cog = np.isnan(hdg) & moving & ~np.isnan(p.cog.values)
    hdg[use_cog] = p.cog.values[use_cog]; src[use_cog] = "cog"
    use_calc = np.isnan(hdg) & ~np.isnan(p.cog_calc.values)
    hdg[use_calc] = p.cog_calc.values[use_calc]; src[use_calc] = "cog_calc"
    s = pd.Series(hdg)
    if s.notna().any():
        hdg = np.degrees(np.unwrap(np.radians(s.interpolate(limit_direction="both").values)))
    p["heading_f"] = hdg % 360
    p["heading_src"] = np.where(src == "", "interp", src)
    p["rot_calc"] = regress_slope(t, hdg, WIN_S) * 60.0
    # gemi merkezi (anten ofsetinden)
    if all(pd.notna(v_) for v_ in (a, b, c, d)) and (a + b) > 0:
        fwd, stb = (a - b) / 2.0, (d - c) / 2.0
        h = np.radians(p.heading_f.values)
        p["cx_m"] = x + fwd * np.sin(h) + stb * np.cos(h)
        p["cy_m"] = y + fwd * np.cos(h) - stb * np.sin(h)
    else:
        p["cx_m"], p["cy_m"] = x, y
    return p


def main(P):
    P = Path(P)
    df, st = load_tankers(P)
    print("tanker konum satırı:", len(df), "iz:", df.track_id.nunique())
    st_idx = st.set_index(["date", "track_id"])
    cat, pts = [], []
    n_jump = 0
    for tid, g in df.groupby("track_id", sort=False):
        n_before = len(g)
        g = drop_jumps(g)
        n_jump += n_before - len(g)
        seg_id = np.r_[0, np.cumsum(np.diff(g.ts.values) > GAP_SPLIT_S)]
        for _, seg in g.groupby(seg_id):
            if len(seg) < 20:
                continue
            for direction, t_in, t_out in transits_in_segment(seg):
                w = seg[(seg.ts >= t_in - PAD_S) & (seg.ts <= t_out + PAD_S)]
                date = pd.to_datetime(t_in, unit="s", utc=True).strftime("%Y-%m-%d")
                key = (date, tid) if (date, tid) in st_idx.index else (w.date.iloc[0], tid)
                s = st_idx.loc[key]
                tr_id = f"{direction}_{tid}_{int(t_in)}"
                core = w[(w.ts >= t_in) & (w.ts <= t_out)]
                dts = np.diff(core.ts.values)
                p = derive(w, s.a, s.b, s.c, s.d)
                p.insert(0, "transit_id", tr_id)
                p["in_core"] = (p.ts >= t_in) & (p.ts <= t_out)
                pts.append(p.drop(columns=["date"]))
                cat.append({
                    "transit_id": tr_id, "track_id": tid, "direction": direction,
                    "date": date,
                    "t_in_utc": pd.to_datetime(t_in, unit="s", utc=True),
                    "t_out_utc": pd.to_datetime(t_out, unit="s", utc=True),
                    "t_in": int(t_in), "t_out": int(t_out),
                    "duration_min": round((t_out - t_in) / 60, 1),
                    "ship_type": s.ship_type, "ais_class": s.ais_class,
                    "length_m": s.length_m, "beam_m": s.beam_m, "draft_m": s.draft_m,
                    "a": s.a, "b": s.b, "c": s.c, "d": s.d,
                    "n_points": len(core),
                    "median_dt_s": float(np.median(dts)) if len(dts) else np.nan,
                    "max_gap_s": int(dts.max()) if len(dts) else np.nan,
                    "sog_mean": round(core.sog.mean(), 2), "sog_min": core.sog.min(),
                    "sog_max": core.sog.max(),
                    "heading_valid_frac": round(core.heading.notna().mean(), 3),
                    "rot_valid_frac": round(core.rot_raw.notna().mean(), 3),
                    "max_abs_rot_calc": round(np.nanmax(np.abs(p.loc[p.in_core, "rot_calc"])), 1)
                                        if p.in_core.any() else np.nan,
                })
    catdf = pd.DataFrame(cat).sort_values("t_in").reset_index(drop=True)
    # kalite bayrakları
    catdf["is_large"] = (catdf.length_m >= 100) & (catdf.ais_class == "A")
    catdf["q_gap_ok"] = catdf.max_gap_s <= 180
    catdf["q_duration_ok"] = catdf.duration_min.between(25, 240)
    catdf["q_static_ok"] = (catdf[["length_m", "beam_m", "draft_m"]].notna().all(axis=1)
                            & catdf.beam_m.between(catdf.length_m / 12, catdf.length_m / 3)
                            & catdf.draft_m.between(1, 25))
    catdf["usable"] = catdf.is_large & catdf.q_gap_ok & catdf.q_duration_ok & catdf.q_static_ok
    catdf.to_csv(P / "transits_catalog.csv", index=False)
    ptdf = pd.concat(pts, ignore_index=True)
    ptdf.to_parquet(P / "transit_points.parquet", index=False)
    print("sıçrama ile atılan nokta:", n_jump)
    print("geçiş sayısı:\n", catdf.groupby("direction").size().to_string())
    print("S2N büyük tanker:", int((catdf.is_large & (catdf.direction == "S2N")).sum()),
          "| S2N kullanılabilir:", int((catdf.usable & (catdf.direction == "S2N")).sum()))
    print("nokta satırı:", len(ptdf))


if __name__ == "__main__":
    main(sys.argv[1])
