"""Kapalı döngü koşu: her kaptanı aynı senaryolarda baştan sona çalıştırır ve resmi ölçülerle değerlendirir.

  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/kos_degerlendir.py mlp gru cnn catboost knn ornek \
        [--gruplar acik dogrulama test]

Her 30 sn: model önerisi -> fizik sınırı (sinirla) -> adım koruması (koruma.guvenli) -> fizik sınırı.
Önerilen ve uygulanan komut ayrı kaydedilir (sonuclar/kosular/<kaptan>/<senaryo>/karar_log.csv).
Ölçüler resmi kontrol.py'den: eksen bazlı yanal sapma / varış zamanı / hız hatası, çıkış, karaya oturma,
fizik ihlali, en yakın gemi mesafesi (<50 m = çarpışma).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import ortak as O

sys.path.insert(0, str(O.TESLIM))
import kontrol as K  # noqa: E402  (resmi kontrol: iz_metrikleri, fizik_ihlalleri, en_yakin_gemi)


def senaryolar(gruplar):
    out = []
    for g in gruplar:
        if g == "acik":
            out += sorted((O.TESLIM / "acik").glob("acik_0*.json"))
        else:
            out += sorted(p for p in O.SENARYO.glob(f"{g}_*.json"))
    return out


def kaptan_kur(ad):
    ayrim = json.loads((O.VERI / "ayrim.json").read_text())
    if ad == "ornek":
        return O.OrnekKaptan(), False
    if ad == "knn":
        return O.KnnKaptan(ayrim["egitim_track"]), True
    from modeller import Model
    m = Model.yukle(O.MODELLER / ad)
    return O.OgrenilmisKaptan(m, O.KnnProfil(ayrim["egitim_track"]), "model:" + ad), True


def degerlendir(s, iz, log, sid, kaptan_ad):
    iz_k, cikti = K.cikisa_kes(iz, s)
    fz = K.fizik_ihlalleri(iz_k, s)
    kk = O.HARITA.adim_kontrol(iz_k["lat"].values, iz_k["lon"].values)
    yakin = K.en_yakin_gemi(s, iz_k, K.trafik_hazirla(s))
    r = {"kaptan": kaptan_ad, "senaryo": sid, "grup": s.get("tur", ""), "boy_m": s["gemi"]["length_m"],
         "adim": len(iz_k) - 1, "cikis": bool(cikti), "karaya_oturma_adim": int(np.sum(kk["karaya_oturma"])),
         "fizik_ihlal_adim": int(fz["adim"].nunique()) if len(fz) else 0,
         "min_mesafe_m": float(yakin["mesafe_m"].min()) if len(yakin) else np.nan,
         "carpisma_adim_50m": int((yakin["mesafe_m"] < K.CARPISMA_M).sum()) if len(yakin) else 0,
         "koruma_mudahale": int(log["koruma_mudahale"].sum()) if len(log) else 0,
         "karar_adim": len(log)}
    r["koruma_orani"] = r["koruma_mudahale"] / max(r["karar_adim"], 1)
    if "gercek_iz" in s:
        g = pd.DataFrame(s["gercek_iz"])
        r.update(K.iz_metrikleri(iz_k, g))
        r["sure_sn"] = float(iz_k["ts"].iloc[-1] - iz_k["ts"].iloc[0])
        gl = g[(g.lat.abs() <= 90)]
        gc = gl[gl.lat >= s["bitis"]["cikis_enlemi"]]
        r["gercek_sure_sn"] = float((gc.ts.iloc[0] if len(gc) else gl.ts.iloc[-1]) - gl.ts.iloc[0])
        r["varis_farki_sn"] = r["sure_sn"] - r["gercek_sure_sn"] if cikti else np.nan
    r["gecerli"] = bool(cikti and r["karaya_oturma_adim"] == 0 and r["fizik_ihlal_adim"] == 0 and r["carpisma_adim_50m"] == 0)
    return r


def gercek_iz_30sn(s):
    """Gerçek izin 30 sn ızgarasında ara değeri (yalnızca referans ölçüm: gerçek kaptan da <50 m'ye iniyor mu?)."""
    g = pd.DataFrame(s["gercek_iz"]); g = g[g.lat.abs() <= 90].drop_duplicates("ts", keep="last").sort_values("ts")
    t = s["t0_ts"] + 30.0 * np.arange(int(np.ceil((g.ts.max() - s["t0_ts"]) / 30)) + 1)
    iz = pd.DataFrame({"t": np.arange(len(t)), "ts": t, "lat": np.interp(t, g.ts, g.lat), "lon": np.interp(t, g.ts, g.lon),
                       "cog": np.interp(t, g.ts, g.cog.fillna(0)), "sog": np.interp(t, g.ts, g.sog.fillna(0))})
    return iz, pd.DataFrame(columns=["ts", "track_id", "cpa_nm", "tcpa_sn"]), pd.DataFrame(columns=["koruma_mudahale"])


def is_kos(arg):
    kaptan_ad, yol, cikti_kok = arg
    s = O.senaryo_oku(yol)
    if kaptan_ad == "gercek":
        iz, cpa, log = gercek_iz_30sn(s)
        r = degerlendir(s, iz, log, s["senaryo_id"], kaptan_ad)
        r["fizik_ihlal_adim"] = 0; r["karar_adim"] = 0
        r["gecerli"] = bool(r["cikis"] and r["karaya_oturma_adim"] == 0 and r["carpisma_adim_50m"] == 0)
        return r
    kaptan, koruma = kaptan_kur(kaptan_ad)
    iz, cpa, log = O.kos(s, kaptan, koruma_acik=koruma)
    k = Path(cikti_kok) / kaptan_ad / s["senaryo_id"]; k.mkdir(parents=True, exist_ok=True)
    iz.to_csv(k / f"iz_{s['senaryo_id']}.csv", index=False, float_format="%.8f")
    cpa.to_csv(k / f"cpa_{s['senaryo_id']}.csv", index=False)
    log.to_csv(k / "karar_log.csv", index=False)
    return degerlendir(s, iz, log, s["senaryo_id"], kaptan_ad)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("kaptanlar", nargs="+")
    ap.add_argument("--gruplar", nargs="+", default=["acik", "dogrulama", "test"])
    ap.add_argument("--cikti", default=str(O.SONUC / "kosular"))
    ap.add_argument("--tablo", default=str(O.SONUC / "kapali_dongu.csv"))
    a = ap.parse_args()
    isler = [(k, str(p), a.cikti) for k in a.kaptanlar for p in senaryolar(a.gruplar)]
    with ProcessPoolExecutor(max_workers=min(9, os.cpu_count())) as ex:
        R = pd.DataFrame(list(ex.map(is_kos, isler)))
    yol = Path(a.tablo)
    if yol.exists():
        eski = pd.read_csv(yol)
        eski = eski[~(eski.kaptan.isin(R.kaptan) & eski.senaryo.isin(R.senaryo))]
        R = pd.concat([eski, R], ignore_index=True)
    R.to_csv(yol, index=False)
    oz = R.groupby(["kaptan", "grup"]).agg(n=("senaryo", "size"), yol_m=("yol_hatasi_m", "mean"),
                                          zaman_sn=("zaman_hatasi_sn", "mean"), hiz_kn=("hiz_hatasi_kn", "mean"),
                                          cikis=("cikis", "mean"), gecerli=("gecerli", "mean"),
                                          min_mesafe=("min_mesafe_m", "min"), koruma=("koruma_orani", "mean"))
    print(oz.round(3).to_string())


if __name__ == "__main__":
    main()
