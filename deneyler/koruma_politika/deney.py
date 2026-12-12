"""Politika kaptanı için koruma ayarı deneyi.

Ayar SEÇİMİ yalnızca tekrar senaryolarında (eğitim geçişleri; politika o gemiyi görmemiş kat modeliyle, kNN profili
o geçiş hariç) yapılır. Açık senaryolar ve finaller seçimden sonra yalnızca kontrol içindir (gelecek verisi yok).
Kullanım: .venv/bin/python -I deneyler/koruma_politika/deney.py <calisma> [--senaryo_kaynak <klasör>] [--varyant A,B]
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

GEMI = Path(__file__).resolve().parents[2]
KOD = GEMI / "teslim/kod"
sys.path[:0] = [str(KOD), str(KOD / "egitim")]
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pandas as pd  # noqa: E402

UC = ("eksen", "tut", "don")
VARYANT = {
    "eski_ref":  ("eski", {}),
    "P0_yok":    ("politika", {}),
    "P1_donus":  ("politika", {"donus": True}),
    "P2_devam":  ("politika", {"devamlar": UC, "bellek": True}),
    "P3_hepsi":  ("politika", {"donus": True, "devamlar": UC, "bellek": True}),
    "P4_hepsi6": ("politika", {"donus": True, "devamlar": UC, "bellek": True, "n": 6}),
    "P5_kara6":  ("politika", {"donus": True, "devamlar": UC, "bellek": True, "n_kara": 6, "kara_mesafe": True}),
    "P6_sancak": ("politika", {"donus": True, "devamlar": UC, "bellek": True, "n_kara": 6, "kara_mesafe": True, "sancak": 1.0}),
    "P7_bellsiz": ("politika", {"donus": True, "devamlar": UC, "n_kara": 6, "kara_mesafe": True, "sancak": 1.0}),
    "P8_kara8":  ("politika", {"donus": True, "devamlar": UC, "bellek": True, "n_kara": 8, "kara_mesafe": True, "sancak": 1.0}),
    # D*: politika + önceden önlem alan güvenlik denetçisi (kaptan/politika.py: denetci=True)
    "D0_temel":  ("politika", {}, True),
    "D3_hepsi":  ("politika", {"donus": True, "devamlar": UC, "bellek": True}, True),
    "D5_kara6":  ("politika", {"donus": True, "devamlar": UC, "bellek": True, "n_kara": 6, "kara_mesafe": True}, True),
    "D6_kara":   ("politika", {"n_kara": 6, "kara_mesafe": True}, True),
    "D7_karadon": ("politika", {"n_kara": 6, "kara_mesafe": True, "donus": True}, True),
    "D8_kara8":  ("politika", {"n_kara": 8, "kara_mesafe": True}, True),
    # C*: aynı zincir, model CatBoost (teslim/kod/data/model/catboost)
    "C8_kara8":  ("catboost", {"n_kara": 8, "kara_mesafe": True}, True),
}


def kos(is_):
    import calistir as C
    import politika_degerlendir as PD
    yol, cikti, ad, kat, haric, ek = is_
    tur, ayar, *dn = VARYANT[ad]
    C.KORUMA_AYAR[tur] = dict(ayar)
    C.POLITIKA_DENETCI = bool(dn and dn[0])
    r = C.calistir(yol, cikti, tur, kat=kat, exclude=haric)
    return PD.olc(yol, cikti, {**ek, "varyant": ad, "koruma_mudahale": r["mudahale"], "adim": r["adim"],
                               "denetci": r.get("denetci", 0)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calisma"); ap.add_argument("--senaryo_kaynak", required=True)
    ap.add_argument("--varyant", default=",".join(VARYANT)); ap.add_argument("--gruplar", default="tekrar,acik,final")
    a = ap.parse_args()
    W = Path(a.calisma); W.mkdir(parents=True, exist_ok=True)
    bilgi = json.loads((KOD / "data/model/politika/model_bilgi.json").read_text(encoding="utf-8"))
    gruplar = a.gruplar.split(",")
    isler = []
    for ad in a.varyant.split(","):
        if "tekrar" in gruplar:
            for f in sorted(Path(a.senaryo_kaynak).glob("tekrar_*.json")):
                tid = f.stem.replace("tekrar_", "")
                isler.append((str(f), str(W / f"tekrar_{ad}"), ad, bilgi["kat_gecis"][tid], [tid], {"grup": "tekrar", "senaryo": tid}))
        if "acik" in gruplar:
            import politika_degerlendir as PD
            K = pd.read_csv(GEMI / "data/raw/v1_1/veri/gecis_katalogu.csv", dtype={"passage_id": str})
            cat = pd.read_csv(PD.VERI / "transits_catalog.csv")
            for f in sorted((PD.TESLIM / "acik").glob("*.json")):
                s = json.loads(f.read_text(encoding="utf-8"))
                tr_id = int(K[(K.giris_ts - s["t0_ts"]).abs() < 120].track_id.iloc[0])
                c = cat[(cat.track_id == tr_id) & (cat.direction == "S2N") & ((cat.t_in - s["t0_ts"]).abs() < 3600)]
                isler.append((str(f), str(W / f"acik_{ad}"), ad, bilgi["kat_gemi"].get(str(tr_id)),
                              [c.transit_id.iloc[0]] if len(c) else None, {"grup": "acik", "senaryo": f.stem}))
        if "final" in gruplar:
            for f in sorted((KOD.parent / "finaller").glob("*.json")):
                isler.append((str(f), str(W / f"final_{ad}"), ad, None, None, {"grup": "final", "senaryo": f.stem}))
    with ProcessPoolExecutor(8) as ex:
        R = pd.DataFrame(list(ex.map(kos, isler, chunksize=1)))
    R.to_csv(W / "sonuclar.csv", index=False)
    pd.set_option("display.width", 220)
    for grup in gruplar:
        G = R[R.grup == grup]
        o = G.groupby("varyant", sort=False).agg(n=("senaryo", "count"), cikis=("cikis", "mean"), fizik=("fizik_ihlal_adim", "sum"),
                                     karaya=("karaya_adim", "sum"), alti50=("alti50_adim", lambda x: int((x > 0).sum())),
                                     en_yakin_min=("en_yakin_m", "min"), en_yakin_p10=("en_yakin_m", lambda x: x.quantile(.1)),
                                     mudahale=("koruma_mudahale", "sum"), denetci=("denetci", "sum"), adim=("adim", "sum"),
                                     **({"yol_m": ("yol_m", "mean"), "zaman_sn": ("zaman_sn", "mean"), "hiz_kn": ("hiz_kn", "mean")}
                                        if G.get("yol_m") is not None and G.yol_m.notna().any() else {}))
        o["mudahale"] = (o.mudahale / o.adim).round(3); o["denetci"] = (o.denetci / o.adim).round(3)
        print(f"\n=== {grup} ===\n" + o.drop(columns="adim").round(2).to_string())


if __name__ == "__main__":
    main()
