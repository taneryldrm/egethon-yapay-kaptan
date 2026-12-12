"""Kapalı döngü değerlendirme: eski kaptan ile politika kaptanı aynı simülasyonda (calistir.calistir) yan yana.

1) Tekrar senaryoları: eğitim geçişlerinden her n.'si resmî senaryo biçimine çevrilir (başlangıç 41,02° K'deki ilk
   kayıt, 300 sn geçmiş, trafik kutusu, gerçek iz). Her senaryoda politika kaptanı o GEMİYİ GÖRMEMİŞ kat modelini,
   iki kaptan da o geçişi HARİÇ tutan kNN profilini kullanır (sızıntısız).
2) Resmî açık senaryolar (aynı sızıntısız ayar) ve 7 final (teslim ayarı: tam model).
Ölçümler kontrol.py fonksiyonlarıyla: çıkış, fizik ihlali, karaya oturma, en yakın geçiş, < 50 m, yol/zaman/hız hatası.

Kullanım: .venv/bin/python -I teslim/kod/egitim/politika_degerlendir.py <calisma_klasoru> [--her 8]
"""
import argparse
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KOD = Path(__file__).resolve().parents[1]
TESLIM = KOD.parent
GEMI = TESLIM.parent
sys.path[:0] = [str(KOD)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VERI = GEMI / "data/processed"
KUTU = (40.97, 41.27, 28.95, 29.18)
_K = {}


def kontrol_mod():
    if "k" not in _K:
        sp = importlib.util.spec_from_file_location("kontrol_resmi", TESLIM / "kontrol.py")
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        _K["k"] = m
    return _K["k"]


def senaryo_uret(tid, cat, pts, st, sablon):
    r = cat.loc[tid]
    g = pts[pts.transit_id == tid].sort_values("ts")
    gir = g[g.lat >= 41.02]
    b = gir.iloc[0]
    t0 = int(b.ts)
    gunler = pd.date_range(pd.to_datetime(t0 - 300, unit="s").normalize(), pd.to_datetime(t0 + 12000, unit="s").normalize())
    tr = []
    for gun in gunler:
        f = VERI / "traffic" / f"ais_{gun:%Y-%m-%d}.parquet"
        if f.exists():
            x = pd.read_parquet(f)
            tr.append(x[(x.ts >= t0 - 300) & (x.ts <= t0 + 12000) & (x.track_id != r.track_id)
                        & x.lat.between(KUTU[0], KUTU[1]) & x.lon.between(KUTU[2], KUTU[3])])
    tr = pd.concat(tr).join(st, on="track_id").sort_values("ts", kind="mergesort")
    tr = tr.astype(object).where(pd.notna(tr), None)
    cik = g[(g.ts >= t0)]
    son = cik[cik.lat >= 41.22]
    cik = cik[cik.ts <= (son.ts.iloc[0] if len(son) else cik.ts.max())]
    s = dict(sablon)
    s.update(senaryo_id=f"tekrar_{tid}", tur="acik", t0_ts=t0,
             gemi={"length_m": float(r.length_m), "beam_m": float(r.beam_m), "draft_m": float(r.draft_m)},
             baslangic={"t": 0, "ts": t0, "lat": float(b.lat), "lon": float(b.lon), "sog": float(b.sog), "cog": float(b.cog)},
             gecmis=[{"ts": int(a.ts), "lat": float(a.lat), "lon": float(a.lon), "sog": float(a.sog), "cog": float(a.cog),
                      "heading": None} for a in g[(g.ts >= t0 - 300) & (g.ts < t0)].itertuples()],
             trafik=tr.to_dict("records"),
             gercek_iz=[{"ts": int(a.ts), "lat": float(a.lat), "lon": float(a.lon), "sog": float(a.sog), "cog": float(a.cog)}
                        for a in cik.itertuples()])
    return s


def olc(senaryo_yolu, cikti, ek):
    K = kontrol_mod()
    s = json.loads(Path(senaryo_yolu).read_text(encoding="utf-8"))
    iz, hata = K.iz_oku(Path(cikti) / f"iz_{s['senaryo_id']}.csv", s)
    if iz is None:
        return {**ek, "hata": hata}
    iz, cikti_var = K.cikisa_kes(iz, s)
    yakin = K.en_yakin_gemi(s, iz)
    out = {**ek, "cikis": bool(cikti_var), "fizik_ihlal_adim": K.fizik_ihlal_adimi(iz, s),
           "karaya_adim": K.HARITA.karaya_oturma_adimi(iz["lat"].values, iz["lon"].values),
           "en_yakin_m": float(yakin.mesafe_m.min()) if len(yakin) else np.nan,
           "alti50_adim": int((yakin.mesafe_m < 50).sum()) if len(yakin) else 0}
    if "gercek_iz" in s:
        m = K.iz_metrikleri(iz, pd.DataFrame(s["gercek_iz"]))
        out.update(yol_m=m["yol_hatasi_m"], zaman_sn=m["zaman_hatasi_sn"], hiz_kn=m["hiz_hatasi_kn"])
    return out


def kos(is_):
    import calistir as C
    yol, cikti, tur, kat, haric, ek = is_
    r = C.calistir(yol, cikti, tur, kat=kat, exclude=haric)
    return olc(yol, cikti, {**ek, "kaptan": tur, "koruma_mudahale": r["mudahale"], "adim": r["adim"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calisma")
    ap.add_argument("--her", type=int, default=8)
    ap.add_argument("--kaptanlar", default="eski,politika")
    a = ap.parse_args()
    W = Path(a.calisma); (W / "senaryo").mkdir(parents=True, exist_ok=True)
    bilgi = json.loads((KOD / "data/model/politika/model_bilgi.json").read_text(encoding="utf-8"))
    sablon = {k: v for k, v in json.loads((TESLIM / "acik/acik_01.json").read_text(encoding="utf-8")).items()
              if k in ("format_surumu", "adim_sn", "fizik", "bitis", "cpa_kontrol")}
    z = np.load(KOD / "data/model/profiles.npz", allow_pickle=True)
    tids = [t for t in z["transit_id"] if t in bilgi["kat_gecis"]][:: a.her]
    cat = pd.read_csv(VERI / "transits_catalog.csv").set_index("transit_id")
    pts = pd.read_parquet(VERI / "transit_points.parquet", columns=["transit_id", "ts", "lat", "lon", "sog", "cog"])
    st = pd.read_parquet(VERI / "vessels_static.parquet").sort_values("date").groupby("track_id")[
        ["length_m", "beam_m", "draft_m", "ship_type"]].last()
    isler = []
    for tid in tids:
        yol = W / "senaryo" / f"tekrar_{tid}.json"
        if not yol.exists():
            yol.write_text(json.dumps(senaryo_uret(tid, cat, pts, st, sablon)), encoding="utf-8")
        for tur in a.kaptanlar.split(","):
            isler.append((str(yol), str(W / f"cikti_{tur}"), tur, bilgi["kat_gecis"][tid], [tid], {"grup": "tekrar", "senaryo": tid}))
    # resmî açık senaryolar: o gemiyi görmemiş kat + kendi geçişi hariç
    K = pd.read_csv(GEMI / "data/raw/v1_1/veri/gecis_katalogu.csv", dtype={"passage_id": str})
    catr = cat.reset_index()
    for f in sorted((TESLIM / "acik").glob("*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        tr_id = int(K[(K.giris_ts - s["t0_ts"]).abs() < 120].track_id.iloc[0])
        c = catr[(catr.track_id == tr_id) & (catr.direction == "S2N") & ((catr.t_in - s["t0_ts"]).abs() < 3600)]
        haric = [c.transit_id.iloc[0]] if len(c) else None
        kat = bilgi["kat_gemi"].get(str(tr_id))
        for tur in a.kaptanlar.split(","):
            isler.append((str(f), str(W / f"acik_{tur}"), tur, kat, haric, {"grup": "acik", "senaryo": f.stem}))
    for f in sorted((TESLIM / "finaller").glob("*.json")):
        for tur in a.kaptanlar.split(","):
            isler.append((str(f), str(W / f"final_{tur}"), tur, None, None, {"grup": "final", "senaryo": f.stem}))
    with ProcessPoolExecutor(8) as ex:
        R = pd.DataFrame(list(ex.map(kos, isler)))
    R.to_csv(W / "sonuclar.csv", index=False)
    pd.set_option("display.width", 200)
    for grup in ("tekrar", "acik", "final"):
        G = R[R.grup == grup]
        print(f"\n=== {grup} ({G.senaryo.nunique()} senaryo) ===")
        if grup != "tekrar":
            print(G.drop(columns=["grup"]).round(2).to_string(index=False))
        o = G.groupby("kaptan").agg(senaryo=("senaryo", "count"), cikis=("cikis", "mean"),
                                    fizik=("fizik_ihlal_adim", "sum"), karaya=("karaya_adim", "sum"),
                                    alti50_senaryo=("alti50_adim", lambda x: int((x > 0).sum())),
                                    en_yakin_min_m=("en_yakin_m", "min"), en_yakin_medyan_m=("en_yakin_m", "median"),
                                    koruma_orani=("koruma_mudahale", "sum"), adim=("adim", "sum"),
                                    **({"yol_m": ("yol_m", "mean"), "zaman_sn": ("zaman_sn", "mean"), "hiz_kn": ("hiz_kn", "mean")}
                                       if "yol_m" in G and G.yol_m.notna().any() else {}))
        o["koruma_orani"] = o.koruma_orani / o.adim
        print("ÖZET\n" + o.drop(columns="adim").round(3).to_string())


if __name__ == "__main__":
    main()
