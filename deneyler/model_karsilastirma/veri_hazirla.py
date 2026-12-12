"""1) Veri ayrımı  2) ortak eğitim veri seti (bir kez)  3) ayrılmış büyük tanker senaryoları.

  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/veri_hazirla.py

Kaynaklar: tanker hareketi -> paketteki kesilmis_gecisler.csv (+ gecis_katalogu.csv);
           çevre trafiği    -> 53 günlük ham AIS'in temizlenmiş hali (data/processed/traffic, vessels_static).
Çıktılar:  veri/ayrim.json, veri/ornekler.npz, veri/ornek_meta.parquet, senaryolar/<grup>_<passage>.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import ortak as O

TOHUM, N_DOG, N_TEST = 2026, 12, 12
PROC = O.PROJE / "data" / "processed"


def ayrim_yap():
    K = pd.read_csv(O.V11 / "veri/gecis_katalogu.csv", dtype={"passage_id": str})
    K = K[K.egitime_uygun & ~K.veri_hatasi].copy()
    acik = set(O.ACIK.values())
    buyuk = sorted(set(K[(K.length_m >= 250)].track_id) - acik)
    perm = np.random.default_rng(TOHUM).permutation(buyuk)
    dog, test = sorted(int(x) for x in perm[:N_DOG]), sorted(int(x) for x in perm[N_DOG:N_DOG + N_TEST])
    tum = set(K.track_id)
    egitim = sorted(int(x) for x in tum - acik - set(dog) - set(test))
    grup = {**{t: "egitim" for t in egitim}, **{t: "dogrulama" for t in dog}, **{t: "test" for t in test},
            **{t: "acik" for t in acik}}
    K["grup"] = K.track_id.map(grup)
    A = {"aciklama": "Gemi (track_id) bazında ayrım. acik_01-03 tankerleri ve 250 m+ tankerlerden rastgele seçilen "
                     f"{N_DOG}+{N_TEST} gemi eğitimden tamamen çıkarıldı (tohum {TOHUM}). Finaller hiçbir adımda kullanılmadı.",
         "acik": {k: v for k, v in O.ACIK.items()}, "dogrulama_track": dog, "test_track": test, "egitim_track": egitim,
         "gecis_sayisi": K.grup.value_counts().to_dict(),
         "gecisler": {g: K[K.grup == g].passage_id.tolist() for g in ("egitim", "dogrulama", "test", "acik")}}
    O.VERI.mkdir(parents=True, exist_ok=True)
    (O.VERI / "ayrim.json").write_text(json.dumps(A, ensure_ascii=False, indent=1))
    return K, A


@lru_cache(maxsize=4)
def gun_trafik(gun):
    p = PROC / "traffic" / f"ais_{gun}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    st = pd.read_parquet(PROC / "vessels_static.parquet")
    st = st[st.date == gun].drop_duplicates("track_id", keep="last").set_index("track_id")
    d = d.join(st[["ship_type", "length_m", "beam_m", "draft_m"]], on="track_id")
    return d


def gunler(t_a, t_b):
    g = pd.date_range(datetime.fromtimestamp(t_a, timezone.utc).date(), datetime.fromtimestamp(t_b, timezone.utc).date())
    return [x.strftime("%Y-%m-%d") for x in g]


@lru_cache(maxsize=1)
def kapsam():
    """Senaryolardaki trafik, haritanın kapsama alanındaki kayıtlardan oluşur (açık senaryolarda doğrulandı)."""
    import shapely
    g = json.loads((O.TESLIM / "veri" / "harita_kapsami.geojson").read_text())
    p = shapely.union_all([shapely.geometry.shape(f["geometry"]) for f in g["features"]])
    shapely.prepare(p)
    return p


def trafik_pencere(t_a, t_b, haric):
    import shapely
    parca = [d for d in (gun_trafik(g) for g in gunler(t_a, t_b)) if d is not None]
    d = pd.concat(parca, ignore_index=True)
    d = d[(d.ts >= t_a) & (d.ts <= t_b) & (d.track_id != haric)]
    d = d[shapely.contains_xy(kapsam(), d.lon.values, d.lat.values)]
    return d.sort_values("ts", kind="mergesort").reset_index(drop=True)


_KNN = None


def _init(izinli):
    global _KNN
    _KNN = O.KnnProfil(izinli)


def gecis_isle(arg):
    r, P, senaryo_yaz = arg
    t0, t_end = float(r["giris_ts"]), float(r["cikis_ts"])
    P = P.sort_values("ts", kind="mergesort")
    P = P[(P.lat.abs() <= 90) & (P.lon.abs() <= 180)]
    tum_rec = {k: P[k].to_numpy(float) for k in ("ts", "lat", "lon", "cog", "sog")}
    gir = P[P.ts >= t0 - 300]                          # senaryodaki 'gecmis' ile aynı başlangıç
    rec = {k: gir[k].to_numpy(float) for k in ("ts", "lat", "lon", "cog", "sog")}
    T_son = min(t_end, tum_rec["ts"][-1] - O.DT)
    J = int(np.floor((T_son - (t0 - 300)) / O.DT))
    z = t0 - 300 + O.DT * np.arange(J + 1)
    tr_df = trafik_pencere(t0 - 300, t_end + 60, int(r["track_id"]))
    tr = O.TrafikDizi(tr_df)
    lat, lon, c0, v0, eks = O.kendi_noktalar(rec, z)
    rota, hiz = O.kendi_hareket(lat, lon, c0[0], v0[0])
    S, E, Y = [], [], []
    for a in range(0, len(z), 2000):
        s_, e_, y_ = O.EKSEN.s_e(lat[a:a + 2000], lon[a:a + 2000]); S.append(s_); E.append(e_); Y.append(y_)
    S, E, Y = np.concatenate(S), np.concatenate(E), np.concatenate(Y)
    TF = np.array([O.trafik_ozellik(tr, z[j], *((lat[j], lon[j], rota[j], hiz[j]) if not eks[j]
                                                 else (np.nan,) * 4)) for j in range(len(z))])
    KO = O.kendi_ozellik(S, E, Y, rota, hiz, eks)
    ADIM = np.c_[KO, TF]
    g = {"length_m": float(r["length_m"]), "beam_m": float(np.nan_to_num(r["beam_m"])),
         "draft_m": float(np.nan_to_num(r["draft_m"]))}
    sabit0 = O.sabit_ozellik(g)
    prof = _KNN.profil(g["length_m"], r["draft_m"], r["beam_m"], haric_track=int(r["track_id"]))
    # hedef: gerçek iz T ve T+30'da (ara değer; yalnızca hedef için gelecekteki kayıt kullanılır)
    ts_all = tum_rec["ts"]
    xs, Xa, Xs, Yh, meta = [], [], [], [], []
    for jT in range(O.N_GECMIS - 1, len(z)):
        T = z[jT]
        ok = True; pts = []
        for tq in (T, T + O.DT):
            i = int(np.searchsorted(ts_all, tq, side="right"))
            if i == 0 or i >= len(ts_all) or ts_all[i] - ts_all[i - 1] > 60:
                ok = False; break
            a = (tq - ts_all[i - 1]) / (ts_all[i] - ts_all[i - 1])
            pts.append((tum_rec["lat"][i - 1] + a * (tum_rec["lat"][i] - tum_rec["lat"][i - 1]),
                        tum_rec["lon"][i - 1] + a * (tum_rec["lon"][i] - tum_rec["lon"][i - 1])))
        if not ok or eks[jT] or pts[0][0] >= 41.22:
            continue
        az, _, d = O._GEOD.inv(pts[0][1], pts[0][0], pts[1][1], pts[1][0])
        h_hiz = d / O.DT / O.KNOT
        if h_hiz > 20:
            continue
        h_rel = float(O.wrap(az - Y[jT]))
        Xa.append(ADIM[jT - O.N_GECMIS + 1: jT + 1])
        Xs.append(np.r_[sabit0, O.profil_ozellik(prof, S[jT], E[jT])])
        Yh.append([h_rel, h_hiz])
        meta.append((r["passage_id"], int(r["track_id"]), r["grup"], jT - O.N_GECMIS + 1, T, T - t0, S[jT], E[jT],
                     Y[jT], rota[jT], hiz[jT], float(r["length_m"])))
    if senaryo_yaz:
        senaryo_olustur(r, P, tr_df)
    return (np.array(Xa, np.float32), np.array(Xs, np.float32), np.array(Yh, np.float32), meta)


def senaryo_olustur(r, P, _):
    """Ayrılmış gemi için resmi biçimde senaryo (trafik ayrı parquet dosyasında)."""
    t0 = float(r["giris_ts"])
    sablon = json.loads((O.TESLIM / "acik" / "acik_03.json").read_text(encoding="utf-8"))
    bas = P[P.ts >= t0].iloc[0]
    kayit = lambda q: {"ts": int(q.ts), "lat": float(q.lat), "lon": float(q.lon),
                       "sog": None if pd.isna(q.sog) else float(q.sog), "cog": None if pd.isna(q.cog) else float(q.cog),
                       "heading": None if pd.isna(q.heading) else float(q.heading)}
    sid = f"{r['grup']}_{r['passage_id']}"
    s = {"format_surumu": "1.0", "senaryo_id": sid, "tur": r["grup"], "adim_sn": 30, "t0_ts": int(bas.ts),
         "gemi": {"length_m": float(r["length_m"]), "beam_m": float(r["beam_m"]), "draft_m": float(r["draft_m"])},
         "baslangic": {"t": 0, **{k: v for k, v in kayit(bas).items() if k != "heading"}},
         "gecmis": [kayit(q) for q in P[(P.ts >= bas.ts - 300) & (P.ts < bas.ts)].itertuples()],
         "fizik": sablon["fizik"], "bitis": sablon["bitis"], "cpa_kontrol": sablon["cpa_kontrol"],
         "gercek_iz": [kayit(q) for q in P[P.ts >= bas.ts].itertuples()]}
    tr = trafik_pencere(bas.ts - 300, bas.ts + s["bitis"]["max_sure_sn"], int(r["track_id"]))
    O.SENARYO.mkdir(parents=True, exist_ok=True)
    tr[["track_id", "ts", "lat", "lon", "sog", "cog", "heading", "ship_type", "length_m", "beam_m", "draft_m"]].to_parquet(
        O.SENARYO / f"{sid}_trafik.parquet", index=False)
    (O.SENARYO / f"{sid}.json").write_text(json.dumps(s, ensure_ascii=False))


def main():
    K, A = ayrim_yap()
    print("ayrım:", A["gecis_sayisi"])
    X = pd.read_csv(O.V11 / "veri/kesilmis_gecisler.csv", dtype={"passage_id": str})
    gr = dict(tuple(X.groupby("passage_id")))
    K = K.sort_values(["gun", "giris_ts"])
    isler = [(r, gr[r["passage_id"]], r["grup"] in ("dogrulama", "test")) for _, r in K.iterrows()
             if r["passage_id"] in gr]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count()), initializer=_init,
                             initargs=(A["egitim_track"],)) as ex:
        sonuc = list(ex.map(gecis_isle, isler, chunksize=4))
    Xa = np.concatenate([s[0] for s in sonuc if len(s[0])]); Xs = np.concatenate([s[1] for s in sonuc if len(s[1])])
    Y = np.concatenate([s[2] for s in sonuc if len(s[2])])
    meta = pd.DataFrame([m for s in sonuc for m in s[3]],
                        columns=["passage_id", "track_id", "grup", "j0", "T", "T_rel", "s", "e", "eksen_yon",
                                 "rota_simdi", "hiz_simdi", "length_m"])
    adim_k, sabit_k = O.kolonlar(True)
    np.savez_compressed(O.VERI / "ornekler.npz", X_adim=Xa, X_sabit=Xs, Y=Y,
                        adim_kolon=np.array(adim_k), sabit_kolon=np.array(sabit_k), hedef_kolon=np.array(O.HEDEF_KOLON))
    meta.to_parquet(O.VERI / "ornek_meta.parquet", index=False)
    print("örnek:", Xa.shape, Xs.shape, Y.shape, meta.grup.value_counts().to_dict())


if __name__ == "__main__":
    main()
