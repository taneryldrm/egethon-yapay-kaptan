"""Denetim: model girdileri, acik_03'te örnek adım ve 'gelecek kayıtları değiştirme' testi.

  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/denetim.py mlp gru cnn catboost [--adim K]

Çıktı: sonuclar/denetim/
  model_girdileri.md                       her model: eğitim ve koşuda kullanılan kolonlar, dizi boyutu, hedefler, yüklü dosya
  egitim_kosu_tutarlilik.csv              aynı gerçek geçmiş için eğitim verisindeki ve koşu kodundaki girdi farkı
  <model>_adim<K>_trafik_kayitlari.csv     adım K'de modele giren trafik kayıtları (ts <= T, son 180 sn, gemi başına son)
  <model>_adim<K>_girdi.csv                adım K'de modele verilen 11 x F girdi (kolon adlarıyla) + sabit girdiler
  <model>_adim<K>_karar.json               önerilen / fizik sonrası / koruma sonrası uygulanan rota-hız
  gelecek_testi.csv                        T'den sonraki kayıtlar değiştirilince öneri aynı mı (+ pozitif kontrol)
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import ortak as O
from modeller import Model

D = O.SONUC / "denetim"
AYRIM = json.loads((O.VERI / "ayrim.json").read_text())


def kaptan(ad):
    return O.OgrenilmisKaptan(Model.yukle(O.MODELLER / ad), O.KnnProfil(AYRIM["egitim_track"]), "model:" + ad)


def model_girdileri(adlar):
    z = np.load(O.VERI / "ornekler.npz")
    sat = ["# Model girdileri (eğitimde ve koşuda aynı kolon listesi)\n",
           f"Ortak veri seti: `veri/ornekler.npz` — X_adim {tuple(z['X_adim'].shape)}, X_sabit {tuple(z['X_sabit'].shape)}, "
           f"Y {tuple(z['Y'].shape)}. Hedefler: {[str(x) for x in z['hedef_kolon']]} (rota = eksen yönü + rota_eksen_farki).\n"]
    for ad in adlar:
        m = Model.yukle(O.MODELLER / ad).meta
        k = kaptan(ad)
        s = O.senaryo_oku(O.TESLIM / "acik" / "acik_03.json")
        iz, _, log = O.kos(s, k, adim_sinir=1)
        adim, sabit = k.son_girdi[0], k.son_girdi[1]
        assert list(m["adim_kolon"]) == list(z["adim_kolon"][: m["F"]])
        sat += [f"\n## {ad} ({m['tur']}, trafik girdisi: {'var' if m['trafik'] else 'yok'})\n",
                f"- Yüklü model dosyası: {', '.join('`' + str(Path(p).relative_to(O.PROJE)) + '`' for p in m['yuklu_dosya'])}",
                f"- Giriş dizisi: {m['giris_boyutu'][0]} zaman noktası (T-300 ... T, 30 sn) x {m['giris_boyutu'][1]} kolon"
                f" + {m['sabit_boyutu']} sabit kolon"
                + (f" (düzleştirilmiş vektör: {m['duz_boyut']})" if m["tur"] in ("mlp", "catboost", "ridge", "rf") else
                   " (sabit kolonlar her zaman adımına eklenir)"),
                f"- Koşuda acik_03 adım 0'da modele giden dizi: {tuple(adim.shape)} + {tuple(sabit.shape)}"
                f" — eğitimdekiyle aynı: {tuple(adim.shape) == tuple(m['giris_boyutu']) and len(sabit) == m['sabit_boyutu']}",
                f"- Hedefler: {', '.join(m['hedef_kolon'])}" + (" (iki ayrı CatBoostRegressor)" if m["tur"] == "catboost" else " (tek model, iki çıkış)"),
                f"- Ayarlar: `{json.dumps(m['ayar'], ensure_ascii=False)}`",
                f"- Zaman adımı kolonları ({m['F']}): " + ", ".join(m["adim_kolon"]),
                f"- Sabit kolonlar ({m['S']}): " + ", ".join(m["sabit_kolon"])]
    (D / "model_girdileri.md").write_text("\n".join(sat) + "\n")


def tutarlilik(ad):
    """Gerçek acik_03 geçmişi koşu kodundan geçirilir; eğitim verisindeki aynı T örneğiyle karşılaştırılır.
    (Trafik kaynağı farklıdır: eğitim = 53 günlük temizlenmiş AIS, koşu = senaryo dosyası.)"""
    M = pd.read_parquet(O.VERI / "ornek_meta.parquet"); z = np.load(O.VERI / "ornekler.npz")
    s = O.senaryo_oku(O.TESLIM / "acik" / "acik_03.json")
    pid = "3832_1792672479"
    idx = np.flatnonzero((M.passage_id == pid).values)
    adim_k, sabit_k = O.kolonlar(True)
    gercek = [r for r in s["gecmis"] + s["gercek_iz"] if abs(r["lat"]) <= 90]
    gercek = sorted({r["ts"]: r for r in gercek}.values(), key=lambda r: r["ts"])
    tum = O.trafik_tablosu(s); sat = []
    for i in idx[::20]:
        T = float(M["T"].values[i])
        k = kaptan(ad); k.baslat(s, tum)
        k.rec = {c: [float(r[c]) if r.get(c) is not None else np.nan for r in gercek if r["ts"] <= T]
                 for c in ("ts", "lat", "lon", "cog", "sog")}
        k._rec_ekle = lambda durum: None
        adim, sabit, _ = k.girdi({"ts": T}, tum[tum.ts <= T])
        fa = np.abs(adim - z["X_adim"][i]); fs = np.abs(sabit - z["X_sabit"][i])
        sat.append({"T_rel": M.T_rel.values[i], "kendi_max_fark": fa[:, :5].max(), "trafik_max_fark": fa[:, 5:].max(),
                    "trafik_ortalama_fark": fa[:, 5:].mean(), "sabit_profil_max_fark": fs.max()})
    pd.DataFrame(sat).round(5).to_csv(D / "egitim_kosu_tutarlilik.csv", index=False)
    return pd.DataFrame(sat)


def ornek_adim(ad, s, adim_no):
    k = kaptan(ad)
    iz, cpa, log = O.kos(s, k, adim_sinir=adim_no + 1)
    adim, sabit, yon, rel, hiz = k.son_girdi
    r = log.iloc[adim_no]
    T = float(r.ts)
    tum = O.trafik_tablosu(s)
    w = O.TK.son_kayitlar(tum[tum.ts <= T], T, s["cpa_kontrol"]["kayit_yasi_max_sn"]).copy()
    d = iz.iloc[adim_no]
    dx = np.radians(w.lon - d.lon) * O.R_DUNYA * np.cos(np.radians(d.lat)); dy = np.radians(w.lat - d.lat) * O.R_DUNYA
    w["kayit_yasi_sn"] = T - w.ts; w["mesafe_m_kayit_aninda"] = np.hypot(dx, dy)
    w = w.sort_values("mesafe_m_kayit_aninda")
    w[w.mesafe_m_kayit_aninda <= 2 * O.NM].to_csv(D / f"{ad}_adim{adim_no}_trafik_kayitlari.csv", index=False)
    adim_k = k.model.meta["adim_kolon"]
    G = pd.DataFrame(adim, columns=adim_k); G.insert(0, "zaman", [f"T-{30 * (10 - i)}s" for i in range(11)])
    G.to_csv(D / f"{ad}_adim{adim_no}_girdi.csv", index=False, float_format="%.5f")
    karar = {"senaryo": "acik_03", "adim": int(adim_no), "T_rel_sn": T - s["t0_ts"], "kaynak": r.kaynak,
             "konum": {"lat": float(d.lat), "lon": float(d.lon), "cog": float(d.cog), "sog": float(d.sog)},
             "modele_giren_trafik_gemi_sayisi_2nm": int((w.mesafe_m_kayit_aninda <= 2 * O.NM).sum()),
             "en_son_kayit_ts_rel": float(tum[tum.ts <= T].ts.max() - s["t0_ts"]),
             "modelin_T_anindaki_trafik_ozeti": dict(zip(adim_k[5:], np.round(adim[-1, 5:], 4).tolist())) if len(adim_k) > 5 else {},
             "sabit_girdiler": dict(zip(k.model.meta["sabit_kolon"], np.round(sabit, 4).tolist())),
             "model_cikti": {"rota_eksen_farki_der": rel, "eksen_yonu_der": yon, "hiz_kn": hiz},
             "onerilen": {"rota": r.onerilen_rota, "hiz": r.onerilen_hiz},
             "fizik_sinirindan_sonra": {"rota": r.fizik_sonrasi_rota, "hiz": r.fizik_sonrasi_hiz},
             "uygulanan_koruma_sonrasi": {"rota": r.uygulanan_rota, "hiz": r.uygulanan_hiz},
             "koruma_mudahale": bool(r.koruma_mudahale)}
    (D / f"{ad}_adim{adim_no}_karar.json").write_text(json.dumps(karar, ensure_ascii=False, indent=1))
    return karar, log


def gelecek_testi(ad, s, adim_no):
    """T = adım K'nin zamanı. T'den sonraki bütün trafik kayıtları ve gerçek iz değiştirilir; 0..K adımlarının
    önerileri bit düzeyinde aynı kalmalı. Pozitif kontrol: T'den önceki bir kaydı değiştirmek öneriyi değiştirir."""
    k0 = kaptan(ad)
    iz0, _, log0 = O.kos(s, k0, adim_sinir=adim_no + 1)
    girdi0 = k0.son_girdi
    T = float(log0.ts.iloc[adim_no])
    rng = np.random.default_rng(0)
    s2 = copy.deepcopy(s); tr = s2["trafik"].copy()
    gel = tr.ts > T
    tr.loc[gel, "lat"] += rng.normal(0, 0.003, gel.sum()); tr.loc[gel, "lon"] += rng.normal(0, 0.003, gel.sum())
    tr.loc[gel, "sog"] = (tr.loc[gel, "sog"].fillna(5) * 2).clip(upper=40)
    tr.loc[gel, "cog"] = (tr.loc[gel, "cog"].fillna(0) + 90) % 360
    tr = tr.drop(tr[gel].sample(frac=0.3, random_state=0).index)
    d = iz0.iloc[adim_no]      # T anındaki kendi konum: sahte gelecek gemi tam üstümüze konur
    sahte = pd.DataFrame([{"track_id": 999999, "ts": T + dt_, "lat": float(d.lat), "lon": float(d.lon),
                           "sog": 8.0, "cog": 180.0, "length_m": 300.0, "ship_type": 80} for dt_ in (1, 30, 60, 300)])
    s2["trafik"] = pd.concat([tr, sahte], ignore_index=True)
    s2["gercek_iz"] = [{**r, "lat": r["lat"] + 0.01} for r in s2["gercek_iz"]]
    k1 = kaptan(ad)
    _, _, log1 = O.kos(s2, k1, adim_sinir=adim_no + 1)
    cols = ["onerilen_rota", "onerilen_hiz", "uygulanan_rota", "uygulanan_hiz"]
    ayni = bool((log0[cols].values == log1[cols].values).all())
    girdi_ayni = bool(np.array_equal(girdi0[0], k1.son_girdi[0]) and np.array_equal(girdi0[1], k1.son_girdi[1]))
    degisen = int(gel.sum())
    # pozitif kontrol: T'ye kadar olan son kayıtlardan T'deki en yakın gemininkini 300 m kaydır
    s3 = copy.deepcopy(s); tr3 = s3["trafik"]
    tum = O.trafik_tablosu(s); w = O.TK.son_kayitlar(tum[tum.ts <= T], T, 180)
    iz_lat, iz_lon = float(d.lat), float(d.lon)
    dist = np.hypot(np.radians(w.lon - iz_lon) * O.R_DUNYA * np.cos(np.radians(iz_lat)), np.radians(w.lat - iz_lat) * O.R_DUNYA)
    hedef = w.iloc[int(np.argmin(dist.values))]
    m = (tr3.track_id == hedef.track_id) & (tr3.ts == hedef.ts)
    tr3.loc[m, "lat"] += 300 / 111132.0
    k3 = kaptan(ad)
    _, _, log3 = O.kos(s3, k3, adim_sinir=adim_no + 1)
    poz = not np.array_equal(log0[cols].values[adim_no], log3[cols].values[adim_no]) or not np.array_equal(girdi0[0], k3.son_girdi[0])
    return {"model": ad, "adim": adim_no, "T_rel_sn": T - s["t0_ts"], "degistirilen_gelecek_kayit": degisen,
            "silinen_gelecek_kayit_orani": 0.3, "eklenen_sahte_gelecek_kayit": 4, "gercek_iz_kaydirildi": True,
            "onerilen_rota_orijinal": float(log0.onerilen_rota.iloc[adim_no]),
            "onerilen_rota_bozulmus": float(log1.onerilen_rota.iloc[adim_no]),
            "onerilen_hiz_orijinal": float(log0.onerilen_hiz.iloc[adim_no]),
            "onerilen_hiz_bozulmus": float(log1.onerilen_hiz.iloc[adim_no]),
            "0..K_tum_oneri_ve_uygulanan_ayni": ayni, "K_adim_girdi_dizisi_bit_ayni": girdi_ayni,
            "pozitif_kontrol_gecmis_kayit_300m": f"track {int(hedef.track_id)} ts_rel {float(hedef.ts) - s['t0_ts']:.0f}",
            "pozitif_kontrol_girdi_veya_oneri_degisti": bool(poz),
            "pozitif_kontrol_onerilen_rota": float(log3.onerilen_rota.iloc[adim_no]),
            "pozitif_kontrol_onerilen_hiz": float(log3.onerilen_hiz.iloc[adim_no])}


def adim_sec(ad, s):
    """Koruma devreye girdiyse ilk müdahale adımı (önerilen ve uygulanan farklı), değilse orta adım."""
    _, _, log = O.kos(s, kaptan(ad))
    if log.koruma_mudahale.any():
        return int(log.index[log.koruma_mudahale.values][0])
    return int(len(log) // 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("modeller", nargs="+"); ap.add_argument("--adim", type=int)
    a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    model_girdileri(a.modeller)
    print(tutarlilik(a.modeller[0]).describe().round(4).to_string())
    s = O.senaryo_oku(O.TESLIM / "acik" / "acik_03.json")
    adim_no = a.adim if a.adim is not None else adim_sec(a.modeller[0], s)
    sat = []
    for ad in a.modeller:
        karar, _ = ornek_adim(ad, s, adim_no)
        print(ad, json.dumps({k: karar[k] for k in ("adim", "T_rel_sn", "onerilen", "fizik_sinirindan_sonra",
                                                     "uygulanan_koruma_sonrasi", "koruma_mudahale")}, ensure_ascii=False))
        sat.append(gelecek_testi(ad, s, adim_no))
    G = pd.DataFrame(sat); G.to_csv(D / "gelecek_testi.csv", index=False)
    print(G.T.to_string())


if __name__ == "__main__":
    main()
