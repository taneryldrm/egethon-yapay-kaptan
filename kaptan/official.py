"""Organizatörün senaryo biçimi (v1.1, format_surumu 1.0) için adaptör.

  senaryo: adim_sn, t0_ts, gemi{length_m,beam_m,draft_m}, baslangic{ts,lat,lon,sog,cog}, gecmis[],
           fizik{rota_degisim_max_derece, hiz_degisim_max_kn, sog_min_kn, sog_max_kn},
           bitis{cikis_enlemi, max_sure_sn}, cpa_kontrol{yaricap_nm, kayit_yasi_max_sn},
           trafik[ {track_id, ts, lat, lon, sog, cog, heading, length_m, ...} ], gercek_iz[] (yalnız açık senaryolarda)

Kurallar (README):
  * Yapay kaptan her adımda yalnızca o ana kadar gelmiş kayıtları kullanabilir  -> CausalTraffic
  * Aynı gemi + aynı ts birden fazla kayıt: dosyada sonra gelen geçerli        -> drop_duplicates(keep="last")
  * Teslim edilen iz 30 sn adımlı; adımlar arası rota/hız değişimi fizik sınırları içinde -> export_trace
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import to_xy

DEFAULT_L, DEFAULT_B = 30.0, 8.0
V11 = Path(__file__).resolve().parents[1] / "data" / "raw" / "v1_1"
import sys as _sys
if str(V11 / "kod") not in _sys.path:
    _sys.path.insert(0, str(V11 / "kod"))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean_records(recs):
    T = pd.DataFrame(recs)
    T = T.drop_duplicates(["track_id", "ts"], keep="last")
    T = T[(T.lat.abs() <= 90) & (T.lon.abs() <= 180)]
    T.loc[T.sog >= 102.2, "sog"] = np.nan
    T.loc[T.cog >= 360, "cog"] = np.nan
    T.loc[T.heading >= 360, "heading"] = np.nan
    return T.sort_values(["track_id", "ts"], kind="stable").reset_index(drop=True)


R_EARTH = 6371008.8
NM = 1852.0


def traffic_at(T, Tq, max_age=180.0):
    """Kurallar 8.4 (1-4): T-180 <= ts <= T kayıtlarından her geminin son kaydı, kendi sog/cog'u ile
    ilerlet'le T anına taşınır. Hızı/rotası geçersiz gemi atılır. T: clean_records çıktısı (ham sog/cog için
    raw=True kopya kullanılır)."""
    from bogaz import ilerlet
    m = (T.ts.values >= Tq - max_age) & (T.ts.values <= Tq)
    W = T[m].drop_duplicates("track_id", keep="last")          # ts'e göre sıralı -> son kayıt
    W = W[W.sog.notna() & W.cog.notna()]
    if not len(W):
        return W.assign(lat_T=[], lon_T=[])
    la, lo = ilerlet(W.lat.values, W.lon.values, W.cog.values, W.sog.values, Tq - W.ts.values.astype(float))
    return W.assign(lat_T=np.asarray(la), lon_T=np.asarray(lo))


def cpa_step(lat, lon, cog, sog, W):
    """Kurallar 8.4 (5-6). Dönüş: r (m), cpa (m), tcpa (s) dizileri (W sırasıyla)."""
    la0 = np.radians(lat)
    x = np.radians(W.lon_T.values - lon) * R_EARTH * np.cos(la0)
    y = np.radians(W.lat_T.values - lat) * R_EARTH
    k = NM / 3600.0
    vx = W.sog.values * k * np.sin(np.radians(W.cog.values)) - sog * k * np.sin(np.radians(cog))
    vy = W.sog.values * k * np.cos(np.radians(W.cog.values)) - sog * k * np.cos(np.radians(cog))
    r = np.hypot(x, y); v2 = vx * vx + vy * vy
    with np.errstate(divide="ignore", invalid="ignore"):
        tc = np.where(v2 > 0, -(x * vx + y * vy) / v2, 0.0)
    tp = np.maximum(tc, 0.0)
    cpa = np.where(v2 > 0, np.hypot(x + vx * tp, y + vy * tp), r)
    return r, cpa, tc


def cpa_table(tr, scn, T=None):
    """İzin her adımı için 2 nm içindeki gemiler: ts, track_id, cpa_nm, tcpa_sn, menzil_m."""
    T = clean_records(scn["trafik"]) if T is None else T
    cp = scn.get("cpa_kontrol", {"yaricap_nm": 2.0, "kayit_yasi_max_sn": 180})
    out = []
    for row in tr.itertuples():
        W = traffic_at(T, float(row.ts), cp["kayit_yasi_max_sn"])
        if not len(W):
            continue
        r, cpa, tc = cpa_step(row.lat, row.lon, row.cog, row.sog, W)
        k = r <= cp["yaricap_nm"] * NM
        out.append(pd.DataFrame({"ts": int(row.ts), "track_id": W.track_id.values[k].astype(int),
                                 "cpa_nm": np.round(cpa[k] / NM, 4), "tcpa_sn": np.round(tc[k], 1),
                                 "menzil_m": np.round(r[k], 1)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ts", "track_id", "cpa_nm", "tcpa_sn", "menzil_m"])


class _Base:
    """TrafficReplay ile aynı arayüz: ids, t, dt, X/Y/COG/SOG/HDG (n_gemi, n_adım), L, B, large, snapshot(t)."""

    def __init__(self, T, t0, t1, dt, max_age):
        self.t = np.arange(t0, t1 + dt, dt, dtype=float); self.dt = dt
        ids, X, Y, C, V, H, Ls, Bs, ST = [], [], [], [], [], [], [], [], []
        for tid, g in T.groupby("track_id", sort=True):
            ts = g.ts.values.astype(float)
            x, y = to_xy(g.lat.values, g.lon.values)
            cog = pd.Series(g.cog.values).ffill().bfill().fillna(0).values
            sog = pd.Series(g.sog.values).ffill().bfill().fillna(0).values
            hd = np.where(np.isfinite(g.heading.values), g.heading.values, cog)
            arrs = self._sample(ts, x, y, cog, sog, hd, max_age)
            if arrs is None:
                continue
            ids.append(tid); X.append(arrs[0]); Y.append(arrs[1]); C.append(arrs[2]); V.append(arrs[3]); H.append(arrs[4])
            Ls.append(g.length_m.dropna().iloc[-1] if g.length_m.notna().any() else np.nan)
            Bs.append(g.beam_m.dropna().iloc[-1] if "beam_m" in g and g.beam_m.notna().any() else np.nan)
            ST.append(g.ship_type.dropna().iloc[-1] if "ship_type" in g and g.ship_type.notna().any() else np.nan)
        self.ids = np.array(ids)
        self.X, self.Y, self.COG, self.SOG, self.HDG = (np.array(a, dtype=np.float32).reshape(len(ids), len(self.t))
                                                        for a in (X, Y, C, V, H))
        L, B, st = np.array(Ls, float), np.array(Bs, float), np.array(ST, float)
        L = np.where(L > 0, L, np.nan); B = np.where(B > 0, B, np.nan)
        merchant = (st >= 60) & (st < 90)                     # yolcu / yük / tanker
        self.L = np.where(np.isnan(L), np.where(merchant, 100.0, DEFAULT_L), L)
        self.B = np.where(np.isnan(B), np.where(merchant, 16.0, np.maximum(self.L / 6.5, DEFAULT_B)), B)
        self.ship_type = st
        self.ais_class = np.where(np.isfinite(L) | merchant, "A", "B")
        self.large = (self.L >= 50) | (np.isnan(L) & merchant)

    def index(self, t):
        return int(np.clip(round((t - self.t[0]) / self.dt), 0, len(self.t) - 1))

    def snapshot(self, t):
        k = self.index(t)
        m = np.isfinite(self.X[:, k])
        return {"id": self.ids[m], "x": self.X[m, k], "y": self.Y[m, k], "cog": self.COG[m, k],
                "sog": self.SOG[m, k], "heading": self.HDG[m, k], "L": self.L[m], "B": self.B[m],
                "ship_type": self.ship_type[m], "large": self.large[m]}


class TruthTraffic(_Base):
    """Değerlendirme için: kayıtlar arası doğrusal ara değer (180 sn'den uzun boşlukta bilinmiyor)."""

    def _sample(self, ts, x, y, cog, sog, hd, max_age):
        i = np.searchsorted(ts, self.t)
        i0, i1 = np.clip(i - 1, 0, len(ts) - 1), np.clip(i, 0, len(ts) - 1)
        gap = ts[i1] - ts[i0]
        ok = ((i > 0) & (i < len(ts)) & (gap <= max_age)) | np.isin(self.t, ts)
        if not ok.any():
            return None
        f = np.where(gap > 0, (self.t - ts[i0]) / np.maximum(gap, 1e-9), 0.0)
        lerp = lambda a: a[i0] + f * (a[i1] - a[i0])
        alerp = lambda a: (a[i0] + f * ((a[i1] - a[i0] + 180) % 360 - 180)) % 360
        nan = np.where(ok, 1.0, np.nan)
        return lerp(x) * nan, lerp(y) * nan, alerp(cog) * nan, lerp(sog) * nan, alerp(hd) * nan


class CausalTraffic(_Base):
    """Kaptanın gördüğü: t anına kadar gelmiş son kayıt, yaşı kadar COG/SOG ile ileri kestirilir.
    Kayıt yaşı max_age'den büyükse gemi bilinmiyor sayılır."""

    def _sample(self, ts, x, y, cog, sog, hd, max_age):
        j = np.searchsorted(ts, self.t, side="right") - 1
        ok = j >= 0
        jj = np.clip(j, 0, len(ts) - 1)
        age = self.t - ts[jj]
        ok &= age <= max_age
        if not ok.any():
            return None
        v = sog[jj] * 0.514444; c = np.radians(cog[jj])
        nan = np.where(ok, 1.0, np.nan)
        return ((x[jj] + v * np.sin(c) * age) * nan, (y[jj] + v * np.cos(c) * age) * nan,
                cog[jj] * nan, sog[jj] * nan, hd[jj] * nan)


def match_transit(scn):
    """Senaryonun gerçek geçişini bizim katalogda bul (bırak-birini-dışarıda: referanstan çıkarmak için)."""
    C = pd.read_csv(Path(__file__).resolve().parents[1] / "data/processed/transits_catalog.csv")
    K = pd.read_csv(V11 / "veri/gecis_katalogu.csv", dtype={"passage_id": str})
    k = K[(K.giris_ts - scn["t0_ts"]).abs() < 120]
    if not len(k):
        return None, None
    tid = int(k.track_id.iloc[0])
    c = C[(C.track_id == tid) & (C.direction == "S2N")]
    c = c[(c.t_in - scn["t0_ts"]).abs() < 3600]
    return (c.transit_id.iloc[0] if len(c) else None), k.passage_id.iloc[0]


def to_internal(scn, dt=2.0):
    """Organizatör senaryosu -> sim.run_scenario'nun beklediği sözlük (+ hazır trafik nesneleri)."""
    b, g, fz = scn["baslangic"], scn["gemi"], scn["fizik"]
    T = clean_records(scn["trafik"])
    t0 = float(b["ts"]); t1 = t0 + scn["bitis"]["max_sure_sn"]
    age = scn.get("cpa_kontrol", {}).get("kayit_yasi_max_sn", 180)
    transit_id, passage_id = match_transit(scn)
    return {
        "name": scn["senaryo_id"],
        "own_ship": {"length": g["length_m"], "beam": g["beam_m"], "draft": g["draft_m"]},
        "start": {"t": t0, "lat": b["lat"], "lon": b["lon"], "cog": b["cog"], "sog": b["sog"]},
        "t_max_s": scn["bitis"]["max_sure_sn"],
        "exit_lat": scn["bitis"]["cikis_enlemi"],
        "sog_limits": (fz["sog_min_kn"], fz["sog_max_kn"]),
        "_traffic": TruthTraffic(T, t0, t1, dt, age),
        "_traffic_causal": CausalTraffic(T, t0, t1, dt, age),
        "_exclude_transits": [transit_id] if transit_id else None,
        "_gercek_iz": scn.get("gercek_iz"),
        "passage_id": passage_id,
    }


def export_trace(L, scn):
    """2 sn'lik simülasyon günlüğü -> 30 sn adımlı teslim izi.

    Her adımda (cog, sog) resmi `ilerlet` ile bir sonraki noktaya götürecek şekilde seçilir,
    fizik sınırlarına kırpılır ve konum yeniden ilerletilir (iz kendi içinde tutarlı kalır).
    Çıkış enlemi geçilince durur.
    """
    import sys
    sys.path.insert(0, str(V11 / "kod"))
    from bogaz import ilerlet, _GEOD
    from .geo import to_latlon
    fz, b = scn["fizik"], scn["baslangic"]
    dt = scn["adim_sn"]; dcmax, dvmax = fz["rota_degisim_max_derece"], fz["hiz_degisim_max_kn"]
    vmin, vmax = fz["sog_min_kn"], fz["sog_max_kn"]
    t = L.t.values - L.t.values[0]
    lat_s, lon_s = to_latlon(L.x.values, L.y.values)
    lat, lon, cog, sog = b["lat"], b["lon"], float(b["cog"]), float(b["sog"])
    rows = [{"t": 0, "ts": int(b["ts"]), "lat": lat, "lon": lon, "sog": sog, "cog": cog}]
    k, n_clip = 1, 0
    while True:
        tk = k * dt
        if tk > t[-1] + dt:
            break
        tla, tlo = np.interp(min(tk, t[-1]), t, lat_s), np.interp(min(tk, t[-1]), t, lon_s)
        if tk > t[-1]:           # sim bitti: son yönde devam
            az, dist = cog, sog * 0.514444 * dt
        else:
            az, _, dist = _GEOD.inv(lon, lat, tlo, tla)
        v_want = dist / dt / 0.514444
        dc = (az - cog + 180) % 360 - 180
        c_new = (cog + np.clip(dc, -dcmax, dcmax)) % 360
        v_new = float(np.clip(np.clip(v_want, sog - dvmax, sog + dvmax), vmin, vmax))
        n_clip += int(abs(dc) > dcmax + 1e-6 or abs(v_new - v_want) > 1e-3)
        lat, lon = ilerlet(lat, lon, c_new, v_new, dt)
        cog, sog = float(c_new), v_new
        rows.append({"t": tk, "ts": int(b["ts"] + tk), "lat": round(float(lat), 6), "lon": round(float(lon), 6),
                     "sog": round(sog, 2), "cog": round(cog, 2)})
        k += 1
        if lat >= scn["bitis"]["cikis_enlemi"] or tk >= scn["bitis"]["max_sure_sn"]:
            break
    return pd.DataFrame(rows), n_clip


def evaluate_trace(tr, scn, eksen=None, hk=None):
    """Resmi araçlarla ölçüm: karaya oturma adımı, gerçek ize s-e sapması, CPA (kayıt tabanlı), süre, bitiş."""
    import sys
    sys.path.insert(0, str(V11 / "kod"))
    from bogaz import Eksen
    from harita_kontrol import HaritaKontrol
    eksen = eksen or Eksen(V11 / "veri/eksen.csv")
    hk = hk or HaritaKontrol(V11 / "veri")
    m = {}
    fl = hk.adim_kontrol(tr.lat.values, tr.lon.values)
    m["karaya_oturma_adim"] = int(fl["karaya_oturma"].sum())
    m["kara_adim"] = int(fl["kara_ihlali"].sum()); m["sig_su_adim"] = int(fl["sig_su_ihlali"].sum())
    m["kapsam_disi_adim"] = int(fl["kapsam_disi"].sum())
    m["sure_dk"] = float(tr.t.iloc[-1] / 60)
    m["cikti"] = bool(tr.lat.iloc[-1] >= scn["bitis"]["cikis_enlemi"])
    s, e, _ = eksen.s_e(tr.lat.values, tr.lon.values)
    tr["s_m"], tr["e_m"] = s, e
    if scn.get("gercek_iz"):
        G = pd.DataFrame(scn["gercek_iz"])
        sg, eg, _ = eksen.s_e(G.lat.values, G.lon.values)
        o = np.argsort(sg); ok = (s >= sg.min()) & (s <= sg.max())
        de = e[ok] - np.interp(s[ok], sg[o], eg[o])
        m["e_rms_gercek_m"] = float(np.sqrt(np.mean(de ** 2)))
        m["e_ort_mutlak_gercek_m"] = float(np.mean(np.abs(de)))
        m["gercek_sure_dk"] = float((G.ts.max() - G.ts.min()) / 60)
        m["gercek_karaya_oturma_adim"] = hk.karaya_oturma_adimi(G.lat.values, G.lon.values)
        # zaman eşlemeli konum farkı
        gt = G.ts.values - G.ts.values[0]
        gx, gy = to_xy(G.lat.values, G.lon.values); x, y = to_xy(tr.lat.values, tr.lon.values)
        okt = tr.t.values <= gt[-1]
        m["konum_rms_m"] = float(np.sqrt(np.mean((x[okt] - np.interp(tr.t.values[okt], gt, gx)) ** 2 +
                                                 (y[okt] - np.interp(tr.t.values[okt], gt, gy)) ** 2)))
    C = cpa_table(tr, scn)
    m["resmi_min_menzil_m"] = float(C.menzil_m.min()) if len(C) else np.nan
    m["resmi_carpisma"] = bool(len(C) and C.menzil_m.min() < 50.0)
    m["_cpa"] = C
    # CPA: her adımda, kayıt yaşı <= max olan ve 2 nm içindeki gemilere göre gerçekleşen en yakın merkez mesafesi
    T = clean_records(scn["trafik"])
    cp = scn.get("cpa_kontrol", {"yaricap_nm": 2.0, "kayit_yasi_max_sn": 180})
    tru = TruthTraffic(T, float(tr.ts.iloc[0]), float(tr.ts.iloc[-1]), 10.0, cp["kayit_yasi_max_sn"])
    ox, oy = to_xy(np.interp(tru.t, tr.ts, tr.lat), np.interp(tru.t, tr.ts, tr.lon))
    D = np.hypot(tru.X - ox, tru.Y - oy)
    big = tru.large
    with np.errstate(invalid="ignore"):
        m["min_mesafe_buyuk_m"] = float(np.nanmin(D[big])) if big.any() else np.nan
        m["min_mesafe_kucuk_m"] = float(np.nanmin(D[~big])) if (~big).any() else np.nan
    return m


def _first_arrival(s, t, v, e, grid):
    """Her s ızgara noktasına ilk varış: geriye gidişler yok sayılır (s'nin kümülatif maksimumu)."""
    sm = np.maximum.accumulate(s)
    keep = np.r_[True, np.diff(sm) > 0]
    sm, t, v, e = sm[keep], t[keep], v[keep], e[keep]
    ok = (grid >= sm[0]) & (grid <= sm[-1])
    g = grid[ok]
    return ok, np.interp(g, sm, t), np.interp(g, sm, v), np.interp(g, sm, e)


def score_errors(tr, G, eksen):
    """Kurallar 11.1: ortak kısımda 100 m aralıklı s noktalarında e, varış zamanı, hız farkı ortalamaları.
    tr: teslim izi (ts, lat, lon, sog); G: gerçek iz (ts, lat, lon, sog)."""
    s1, e1, _ = eksen.s_e(tr.lat.values, tr.lon.values)
    s2, e2, _ = eksen.s_e(G.lat.values, G.lon.values)
    grid = np.arange(0, eksen.uzunluk, 100.0)
    ok1, t1, v1, ee1 = _first_arrival(s1, tr.ts.values - tr.ts.values[0], tr.sog.values, e1, grid)
    ok2, t2, v2, ee2 = _first_arrival(s2, G.ts.values - G.ts.values[0], G.sog.values, e2, grid)
    both = ok1 & ok2
    a, b = both[ok1], both[ok2]
    return {"hata_rota_m": float(np.mean(np.abs(ee1[a] - ee2[b]))),
            "hata_zaman_sn": float(np.mean(np.abs(t1[a] - t2[b]))),
            "hata_hiz_kn": float(np.mean(np.abs(v1[a] - v2[b]))), "n_nokta": int(both.sum())}


def baseline_trace(scn, eksen):
    """Kurallar 11.1'deki örnek kaptanın yeniden yazımı: hız 9,1 kn'ye doğru, rota = eksen yönü - arctan(e/300),
    trafiği dikkate almaz, fizik sınırlarına uyar."""
    from bogaz import ilerlet
    fz, b = scn["fizik"], scn["baslangic"]; dt = scn["adim_sn"]
    lat, lon, cog, sog = b["lat"], b["lon"], float(b["cog"]), float(b["sog"])
    rows = [(0, b["ts"], lat, lon, cog, sog)]
    for k in range(1, int(scn["bitis"]["max_sure_sn"] // dt) + 1):
        _, e, yon = eksen.s_e(lat, lon)
        want = (yon[0] - np.degrees(np.arctan(e[0] / 300.0))) % 360
        dc = (want - cog + 180) % 360 - 180
        cog = (cog + np.clip(dc, -fz["rota_degisim_max_derece"], fz["rota_degisim_max_derece"])) % 360
        sog = float(np.clip(sog + np.clip(9.1 - sog, -fz["hiz_degisim_max_kn"], fz["hiz_degisim_max_kn"]),
                            fz["sog_min_kn"], fz["sog_max_kn"]))
        lat, lon = ilerlet(lat, lon, cog, sog, dt); lat, lon = float(lat), float(lon)
        rows.append((k, b["ts"] + k * dt, lat, lon, cog, sog))
        if lat >= scn["bitis"]["cikis_enlemi"]:
            break
    return pd.DataFrame(rows, columns=["t", "ts", "lat", "lon", "cog", "sog"])
