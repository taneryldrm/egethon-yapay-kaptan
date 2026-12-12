"""Güvenli uzmanlı DAgger verisi: model geçişi dağıtımdaki gibi (model -> fizik -> koruma) kendi kararlarıyla sürer;
ulaştığı her durum GÜVENLİ UZMAN kararıyla etiketlenir:
  uzman = "gerçek kaptanın izine dön" komutu (politika_veri.py'deki tanım) -> fizik sınırı -> uzun ufuklu koruma
          (karaya 8 adım = 4 dk ileri bakış, kara yakınsa uzak seçenek; trafik payı aynı) -> fizik sınırı
Böylece model, kendi sürüşünde düştüğü zor durumlarda (tekne kalabalığı, kıyıya yaklaşma) ne yapılacağını görür.
Her geçiş o gemiyi görmemiş kat modeliyle sürülür (çapraz doğrulama sızıntısız kalır). Trafik: yalnızca ts <= T.

  deneyler/.venv/bin/python -I deneyler/catboost_politika/dagger.py <model_klasoru> <cikti.parquet> [--her 2]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KOK = Path(__file__).resolve().parent
KOD = KOK.parents[1] / "teslim" / "kod"
sys.path[:0] = [str(KOK), str(KOD), str(KOD / "egitim")]

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

import politika_veri as PV  # noqa: E402
from kara import KARA_OZELLIKLER, kara_ozellik  # noqa: E402

DT, KNOT = PV.DT, PV.KNOT
_M = {}


def _init(veri, model_dir, pay=1.0):
    PV._init(veri)
    import koruma
    _M["pay"] = (koruma.PAY_M, tuple(x * pay for x in koruma.PAY_M))
    import calistir as C
    md = Path(model_dir)
    bilgi = json.loads((md / "model_bilgi.json").read_text(encoding="utf-8"))
    _M.update(md=md, bilgi=bilgi, kat_gemi=bilgi["kat_gemi"], C=C,
              m={k: (joblib.load(md / f"kat{k}_y_drota.joblib"), joblib.load(md / f"kat{k}_y_dhiz.joblib")) for k in range(5)})
    base = C.KORUMA_AYAR["politika"]
    _M["uzman"] = {**base, "n_kara": 8, "kara_mesafe": True}
    _M["dagitim"] = dict(base)


def _ayar(a):
    a = dict(a)
    if a.pop("bellek", False):
        a["bellek"] = {}
    return a


def gecis(arg):
    tid, L, B, T = arg
    C, P, G = _M["C"], PV._G["P"], PV._G
    import koruma
    from bogaz import ilerlet
    r = G["cat"].loc[tid]
    kat = _M["kat_gemi"].get(str(int(r.track_id)))
    if kat is None:
        return None
    m_rota, m_hiz = _M["m"][kat]
    oz = _M["bilgi"]["ozellikler"]
    pay_dagitim, pay_uzman = _M["pay"]
    g = G["pts"][G["pts"].transit_id == tid].sort_values("ts")
    g = g[np.isfinite(g.lat) & np.isfinite(g.lon)]
    gir = g[g.lat >= PV.GIRIS_LAT]
    if not len(gir) or not (g.lat >= PV.CIKIS_LAT).any():
        return None
    t0 = float(gir.ts.iloc[0])
    tg = np.arange(g.ts.iloc[0], g.ts.iloc[-1], 10.0)
    x, y = P.to_xy(g.lat.values, g.lon.values)
    gx = gaussian_filter1d(np.interp(tg, g.ts.values, x), 1.5, mode="nearest")
    gy = gaussian_filter1d(np.interp(tg, g.ts.values, y), 1.5, mode="nearest")
    t_cik = float(g.ts[g.lat >= PV.CIKIS_LAT].iloc[0])
    trf = PV.trafik_yukle(t0 - 300.0, t_cik + 1800.0, int(r.track_id))
    trf_ts = trf.ts.values
    st = C.statik_bilgi(trf)
    tk = np.arange(t0 - 2 * DT, t0 + 2 * DT, DT)
    la, lo = P.to_latlon(np.interp(tk, tg, gx), np.interp(tk, tg, gy))
    az, _, dist = PV.GEOD.inv(lo[:-1], la[:-1], lo[1:], la[1:])
    rota, hiz = np.asarray(az) % 360, np.asarray(dist) / DT / KNOT
    v0 = P.baslangic_hizi(g[(g.ts >= t0 - 60) & (g.ts <= t0)].sog.tolist()[:-1], float(hiz[1]))
    p = P.Profil(L, B, T, float(la[2]), float(lo[2]), v0, exclude=[tid])
    # gerçek iz (uzman etiketi için): orta hat boyunca ilerleme, yön, hız, zaman
    cl = p.cl
    rs, _ = cl.project(gx, gy); rs = np.maximum.accumulate(rs); ok = np.r_[True, np.diff(rs) > 0.5]
    rs_, gx_, gy_, tg_ = rs[ok], gx[ok], gy[ok], tg[ok]
    vr = gaussian_filter1d(np.r_[0.0, np.hypot(np.diff(gx_), np.diff(gy_)) / np.maximum(np.diff(tg_), 1e-6)] / KNOT, 3, mode="nearest")
    hr = gaussian_filter1d(np.degrees(np.unwrap(np.arctan2(np.gradient(gx_), np.gradient(gy_)))), 3, mode="nearest")
    f_ = {"rota_degisim_max_derece": 14.9, "hiz_degisim_max_kn": 0.8, "sog_min_kn": 0.5, "sog_max_kn": 13.3}
    uz_ayar, dg_ayar = _ayar(_M["uzman"]), _ayar(_M["dagitim"])
    lat, lon, cog, sog, onceki = float(la[2]), float(lo[2]), float(rota[1]), float(hiz[1]), None
    satir = []
    for k in range(400):
        T_ = t0 + k * DT
        if lat >= PV.CIKIS_LAT:
            break
        trafik = trf.iloc[: np.searchsorted(trf_ts, T_, side="right")]            # yalnızca ts <= T
        w = C.son_kayitlar(trafik, T_, 180.0)
        od, ov = (0.0, 0.0) if onceki is None else (float(P.wrap180(cog - onceki[0])), float(sog - onceki[1]))
        f = P.ozellikler(p, lat, lon, cog, sog, C.goruntu(w, st, T_), od, ov, DT)
        xx, yy = P.to_xy(lat, lon)
        f.update(zip(KARA_OZELLIKLER, kara_ozellik([float(xx)], [float(yy)], [cog])[0]))
        durum = {"ts": T_, "lat": lat, "lon": lon, "cog": cog, "sog": sog}
        # uzman: gerçek ize dönüş komutu -> uzun ufuklu koruma
        s_sim = float(cl.project([float(xx)], [float(yy)])[0][0])
        bakis = max(P.BAKIS_MIN_M, P.BAKIS_ADIM * max(sog, 3.0) * (P.NM / 3600.0) * DT)
        px, py = np.interp(s_sim, rs_, gx_), np.interp(s_sim, rs_, gy_)
        h0 = np.radians(np.interp(s_sim, rs_, hr))
        e_sag = (float(xx) - px) * np.cos(h0) - (float(yy) - py) * np.sin(h0)
        c_exp = float(np.interp(s_sim + bakis / 2, rs_, hr) - np.clip(np.degrees(np.arctan(e_sag / 1000.0)), -20, 20)) % 360
        v_exp = float(np.interp(s_sim, rs_, vr)) + float(np.clip((T_ - np.interp(s_sim, rs_, tg_)) / 300.0, -1.5, 1.5))
        u1 = C.sinirla(durum, c_exp, v_exp, f_)
        koruma.PAY_M = pay_uzman                                                   # uzman: daha geniş trafik payı
        u2 = koruma.guvenli(durum, *u1, w, f_, DT, C.HARITA, C.EKSEN, gecmis=trafik, **uz_ayar)
        koruma.PAY_M = pay_dagitim
        ur, uv = C.sinirla(durum, *u2, f_)
        f["y_drota"] = float(P.wrap180(ur - cog)); f["y_dhiz"] = float(uv - sog)
        f.update(transit_id=tid, track_id=int(r.track_id), faz=0.0, k=k, ts=T_, dagger=1,
                 uzman_koruma=bool(abs(P.wrap180(u2[0] - u1[0])) > 1e-6 or abs(u2[1] - u1[1]) > 1e-6),
                 e_gercek=float(e_sag))
        satir.append(f)
        # öğrenci (model) dağıtımdaki gibi sürer
        X = np.array([[f[q] for q in oz]], dtype=float)                           # model 1 kara girdisini kullanmaz, 2 kullanır
        mr = (cog + float(m_rota.predict(X)[0])) % 360; mv = sog + float(m_hiz.predict(X)[0])
        a1 = C.sinirla(durum, mr, mv, f_)
        a2 = koruma.guvenli(durum, *a1, w, f_, DT, C.HARITA, C.EKSEN, gecmis=trafik, **dg_ayar)
        nr, nv = C.sinirla(durum, *a2, f_)
        onceki = (cog, sog)
        cog, sog = round(float(nr), 6), round(float(nv), 6)
        la_, lo_ = ilerlet(lat, lon, cog, sog, DT)
        lat, lon = float(la_), float(lo_)
    return pd.DataFrame(satir)


def _bir(a):
    try:
        return gecis(a)
    except Exception as ex:
        print("atlandı", a[0], repr(ex), flush=True)
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model_dir"); ap.add_argument("cikti")
    ap.add_argument("--her", type=int, default=2); ap.add_argument("--pay", type=float, default=1.0)
    ap.add_argument("--kaydir", type=int, default=0); ap.add_argument("--isci", type=int, default=9)
    a = ap.parse_args()
    z = np.load(KOD / "data/model/profiles.npz", allow_pickle=True)
    isler = list(zip(z["transit_id"], z["length"], z["beam"], z["draft"]))[a.kaydir:: a.her]
    with ProcessPoolExecutor(a.isci, initializer=_init, initargs=(str(KOD.parents[1] / "data" / "processed"), a.model_dir, a.pay)) as ex:
        D = pd.concat([d for d in ex.map(_bir, isler, chunksize=1) if d is not None and len(d)], ignore_index=True)
    D.to_parquet(a.cikti, index=False)
    print(f"DAgger örnek {len(D)}, geçiş {D.transit_id.nunique()}, uzman korumayla düzeltti %{100 * D.uzman_koruma.mean():.1f}, "
          f"kara_min<150 m örnek {(D.kara_min < 150).sum()}")


if __name__ == "__main__":
    main()
