"""Politika kaptanı eğitim verisi: gerçek kaptanların 30 sn'lik rota/hız kararları.

Her kullanılabilir güneyden kuzeye geçiş (data/model/profiles.npz'deki 381 geçiş) için, resmî senaryolarla aynı biçimde:
  - başlangıç: geminin 41,02° K'yi geçtiği ilk AIS kaydı (t0); 3 faz (t0, t0+10, t0+20 sn) ile çoğaltılır
  - adımlar: 30 sn; gerçek konumlar (10 sn ızgaraya örneklenip 15 sn Gauss ile düzgünleştirilmiş)
  - kaptanın k. adımdaki kararı (resmî `ilerlet` biriminde): konum_k -> konum_{k+1} yönü (rota) ve mesafe/30 sn (hız)
  - durum: konum_k, rota/hız = bir önceki karar (simülasyondaki gibi), bir önceki karar değişimi
  - hedef: y_drota = rota_k - rota_{k-1}, y_dhiz = hız_k - hız_{k-1}  (fizik sınırlarına kırpılır)
  - trafik: o geçişin zamanındaki gerçek AIS kayıtları (kendi gemi hariç), calistir.py'deki AYNI fonksiyonlarla
            (son_kayitlar: yalnızca ts <= t, en fazla 180 sn yaşında; goruntu: kendi rota/hızıyla t'ye taşınır)
  - kNN profili: geçişin KENDİSİ hariç tutularak kurulur (sızıntı yok)
  - hız kararları 60 sn'lik Gauss ile düzgünleştirilir (AIS hız gürültüsü yerine kaptanın hız değişimi öğrenilsin)

--dagger (2. tur, DAgger): mevcut model (o gemiyi görmemiş kat modeli) geçişi kendi kararlarıyla sürer; kapalı
döngüde ulaştığı her durum "gerçek kaptanın izine geri dön" kararıyla etiketlenir: gerçek izin ileri bakış
noktasındaki yönü + yanal farkı ılımlı kapatan kesişme açısı (atan(e / 1000 m), en çok 20°), o noktadaki gerçek
hız + zaman farkını kapatan düzeltme. Trafik aynı (gerçek) trafiktir; gerçek iz
o trafiğe verilen gerçek tepkiyi içerdiği için etiketler de trafik tepkisini taşır.

Kullanım:  .venv/bin/python -I teslim/kod/egitim/politika_veri.py [--veri data/processed] [--limit N]
Çıktı:     teslim/kod/data/model/politika/egitim_verisi.parquet
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KOD = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOD)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Geod  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

GEOD = Geod(ellps="WGS84")
KNOT = 1852.0 / 3600.0
DT, FAZLAR = 30.0, (0.0, 10.0, 20.0)
GIRIS_LAT, CIKIS_LAT = 41.02, 41.22
KUTU = (40.97, 41.27, 28.95, 29.18)        # resmî senaryoların trafik kutusu (lat_min, lat_max, lon_min, lon_max)
ROTA_MAX, HIZ_MAX = 14.9, 0.8
_G = {}


def _init(veri, dagger=False):
    import calistir as C
    from kaptan import politika as P
    _G.update(C=C, P=P, veri=Path(veri), dagger=dagger)
    _G["pts"] = pd.read_parquet(Path(veri) / "transit_points.parquet", columns=["transit_id", "ts", "lat", "lon", "sog"])
    _G["cat"] = pd.read_csv(Path(veri) / "transits_catalog.csv").set_index("transit_id")
    st = pd.read_parquet(Path(veri) / "vessels_static.parquet")
    _G["st"] = st.sort_values("date").groupby("track_id")[["length_m", "beam_m", "ship_type"]].last()


def trafik_yukle(t_bas, t_son, haric_track):
    gunler = pd.date_range(pd.to_datetime(t_bas, unit="s").normalize(), pd.to_datetime(t_son, unit="s").normalize())
    parca = []
    for g in gunler:
        f = _G["veri"] / "traffic" / f"ais_{g:%Y-%m-%d}.parquet"
        if f.exists():
            x = pd.read_parquet(f, columns=["track_id", "ts", "lat", "lon", "sog", "cog", "heading"])
            x = x[(x.ts >= t_bas) & (x.ts <= t_son) & (x.track_id != haric_track)
                  & x.lat.between(KUTU[0], KUTU[1]) & x.lon.between(KUTU[2], KUTU[3])]
            parca.append(x)
    t = pd.concat(parca, ignore_index=True)
    t = t.join(_G["st"], on="track_id")
    for k in ("ts", "track_id", "lat", "lon", "sog", "cog", "heading", "length_m", "beam_m", "ship_type"):
        t[k] = pd.to_numeric(t[k], errors="coerce")
    return t.sort_values("ts", kind="mergesort").reset_index(drop=True)


def _modeller():
    if "m" not in _G:
        import joblib
        md = KOD / "data/model/politika"
        import json
        bilgi = json.loads((md / "model_bilgi.json").read_text(encoding="utf-8"))
        _G["m"] = {k: (joblib.load(md / f"kat{k}_y_drota.joblib"), joblib.load(md / f"kat{k}_y_dhiz.joblib"))
                   for k in range(5)}
        _G["kat_gemi"] = bilgi["kat_gemi"]
    return _G["m"], _G["kat_gemi"]


def dagger_gecis(tid, p, trf, trf_ts, st, tb, la0, lo0, cog0, sog0, tg, gx, gy, track_id, faz):
    """Mevcut modelle kapalı döngü sürüş; her durum gerçek ize dönüş kararıyla etiketlenir."""
    C, P = _G["C"], _G["P"]
    from bogaz import ilerlet
    M, kat_gemi = _modeller()
    m_rota, m_hiz = M[kat_gemi[str(track_id)]]
    cl = p.cl
    rs, _ = cl.project(gx, gy)
    rs = np.maximum.accumulate(rs)
    ok = np.r_[True, np.diff(rs) > 0.5]
    rs_, gx_, gy_, tg_ = rs[ok], gx[ok], gy[ok], tg[ok]
    vr = gaussian_filter1d(np.r_[0.0, np.hypot(np.diff(gx_), np.diff(gy_)) / np.maximum(np.diff(tg_), 1e-6)] / KNOT, 3,
                           mode="nearest")
    hr = np.degrees(np.unwrap(np.arctan2(np.gradient(gx_), np.gradient(gy_))))
    hr = gaussian_filter1d(hr, 3, mode="nearest")
    lat, lon, cog, sog, onceki = la0, lo0, cog0, sog0, None
    satir = []
    for k in range(400):
        T_ = tb + k * DT
        if lat >= CIKIS_LAT:
            break
        od, ov = (0.0, 0.0) if onceki is None else (float(P.wrap180(cog - onceki[0])), float(sog - onceki[1]))
        w = C.son_kayitlar(trf.iloc[: np.searchsorted(trf_ts, T_, side="right")], T_, 180.0)
        f = P.ozellikler(p, lat, lon, cog, sog, C.goruntu(w, st, T_), od, ov, DT)
        x, y = P.to_xy(lat, lon)
        s_sim = float(cl.project([float(x)], [float(y)])[0][0])
        bakis = max(P.BAKIS_MIN_M, P.BAKIS_ADIM * max(sog, 3.0) * (P.NM / 3600.0) * DT)
        px, py = np.interp(s_sim, rs_, gx_), np.interp(s_sim, rs_, gy_)
        h0 = np.radians(np.interp(s_sim, rs_, hr))
        e_sag = (float(x) - px) * np.cos(h0) - (float(y) - py) * np.sin(h0)      # gerçek ize göre sancak (+)
        c_exp = float(np.interp(s_sim + bakis / 2, rs_, hr) - np.clip(np.degrees(np.arctan(e_sag / 1000.0)), -20, 20))
        v_exp = float(np.interp(s_sim, rs_, vr)) + float(np.clip((T_ - np.interp(s_sim, rs_, tg_)) / 300.0, -1.5, 1.5))
        f["y_drota"] = float(np.clip(P.wrap180(c_exp - cog), -ROTA_MAX, ROTA_MAX))
        f["y_dhiz"] = float(np.clip(v_exp - sog, -HIZ_MAX, HIZ_MAX))
        f.update(transit_id=tid, track_id=int(track_id), faz=faz, k=k, ts=T_, dagger=1, e_gercek=float(e_sag),
                 c_uzman=c_exp % 360, cog_sim=cog)
        satir.append(f)
        X = np.array([[f[q] for q in P.OZELLIKLER]], dtype=float)
        dr = float(np.clip(m_rota.predict(X)[0], -ROTA_MAX, ROTA_MAX))
        dv = float(np.clip(m_hiz.predict(X)[0], -HIZ_MAX, HIZ_MAX))
        onceki = (cog, sog)
        cog, sog = (cog + dr) % 360, float(np.clip(sog + dv, 0.5, 13.3))
        la_, lo_ = ilerlet(lat, lon, cog, sog, DT)
        lat, lon = float(la_), float(lo_)
    return satir


def gecis(tid, L, B, T):
    C, P = _G["C"], _G["P"]
    r = _G["cat"].loc[tid]
    g = _G["pts"][_G["pts"].transit_id == tid].sort_values("ts")
    g = g[np.isfinite(g.lat) & np.isfinite(g.lon)]
    gir = g[g.lat >= GIRIS_LAT]
    if not len(gir) or not (g.lat >= CIKIS_LAT).any():
        return None
    t0 = float(gir.ts.iloc[0])
    # düzgün konum fonksiyonu (10 sn ızgara, 15 sn Gauss)
    tg = np.arange(g.ts.iloc[0], g.ts.iloc[-1], 10.0)
    x, y = P.to_xy(g.lat.values, g.lon.values)
    gx = gaussian_filter1d(np.interp(tg, g.ts.values, x), 1.5, mode="nearest")
    gy = gaussian_filter1d(np.interp(tg, g.ts.values, y), 1.5, mode="nearest")

    def konum(t):
        la, lo = P.to_latlon(np.interp(t, tg, gx), np.interp(t, tg, gy))
        return np.asarray(la, float), np.asarray(lo, float)

    t_cik = float(g.ts[g.lat >= CIKIS_LAT].iloc[0])
    trf = trafik_yukle(t0 - 300.0, t_cik + 60.0, int(r.track_id))
    trf_ts = trf.ts.values
    st = C.statik_bilgi(trf)          # gemi ölçüleri: kayıt boyunca sabit (vessels_static) -> ts <= t ile aynı sonuç
    satir = []
    for faz in FAZLAR:
        tb = t0 + faz
        if tb - 2 * DT < tg[0]:
            continue
        tk = np.arange(tb - 2 * DT, t_cik + 2 * DT, DT)       # k = -2, -1, 0, 1, ...
        la, lo = konum(tk)
        az, _, dist = GEOD.inv(lo[:-1], la[:-1], lo[1:], la[1:])
        rota, hiz = np.asarray(az) % 360, np.asarray(dist) / DT / KNOT   # rota[j]: tk[j] -> tk[j+1] kararı
        hiz = gaussian_filter1d(hiz, 2.0, mode="nearest")                  # 60 sn düzgünleştirme
        gec = g[(g.ts >= tb - 60) & (g.ts <= tb)].sog.tolist()
        v0 = P.baslangic_hizi(gec[:-1], gec[-1] if gec else hiz[1])
        p = P.Profil(L, B, T, float(la[2]), float(lo[2]), v0, exclude=[tid])
        if _G.get("dagger"):
            if faz in (0.0, 20.0):
                satir += dagger_gecis(tid, p, trf, trf_ts, st, tb, float(la[2]), float(lo[2]), float(rota[1]),
                                      float(hiz[1]), tg, gx, gy, int(r.track_id), faz)
            continue
        for j in range(2, len(tk) - 1):                       # j: tk[j] karar anı
            if la[j] >= CIKIS_LAT:
                break
            cog, sog = float(rota[j - 1]), float(hiz[j - 1])
            od = 0.0 if j == 2 else float(P.wrap180(rota[j - 1] - rota[j - 2]))
            ov = 0.0 if j == 2 else float(hiz[j - 1] - hiz[j - 2])
            T_ = float(tk[j])
            w = C.son_kayitlar(trf.iloc[: np.searchsorted(trf_ts, T_, side="right")], T_, 180.0)
            f = P.ozellikler(p, float(la[j]), float(lo[j]), cog, sog, C.goruntu(w, st, T_), od, ov, DT)
            f["y_drota"] = float(np.clip(P.wrap180(rota[j] - rota[j - 1]), -ROTA_MAX, ROTA_MAX))
            f["y_dhiz"] = float(np.clip(hiz[j] - hiz[j - 1], -HIZ_MAX, HIZ_MAX))
            f.update(transit_id=tid, track_id=int(r.track_id), faz=faz, k=j - 2, ts=T_)
            satir.append(f)
    return pd.DataFrame(satir)


def _bir(a):
    try:
        return gecis(*a)
    except Exception as ex:          # bir geçiş bozuksa atla, raporla
        print("atlandı", a[0], ex, flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=str(KOD.parents[1] / "data" / "processed"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--isci", type=int, default=8)
    ap.add_argument("--dagger", action="store_true")
    a = ap.parse_args()
    z = np.load(KOD / "data/model/profiles.npz", allow_pickle=True)
    isler = list(zip(z["transit_id"], z["length"], z["beam"], z["draft"]))
    if a.limit:
        isler = isler[: a.limit]
    with ProcessPoolExecutor(a.isci, initializer=_init, initargs=(a.veri, a.dagger)) as ex:
        parcalar = [d for d in ex.map(_bir, isler, chunksize=2) if d is not None and len(d)]
    D = pd.concat(parcalar, ignore_index=True)
    out = KOD / "data/model/politika"
    out.mkdir(parents=True, exist_ok=True)
    D.to_parquet(out / ("egitim_verisi_dagger.parquet" if a.dagger else "egitim_verisi.parquet"), index=False)
    print(f"örnek: {len(D)}  geçiş: {D.transit_id.nunique()}  gemi: {D.track_id.nunique()}")
    print(D[["y_drota", "y_dhiz", "takip_fark", "e_d", "cpa_min", "n_large_1km"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
