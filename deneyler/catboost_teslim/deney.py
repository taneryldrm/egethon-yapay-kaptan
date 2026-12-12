"""CatBoost iyileştirme denemeleri: teslim zinciri (denetçi + koruma n_kara=8) aynen, yalnızca model değişir.
Seçim tekrar senaryolarında (o gemiyi görmemiş kat modeli); finaller yalnızca sonradan kontrol.
  .venv/bin/python -I deneyler/catboost_teslim/deney.py <calisma> --varyant karma50,...
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
GEMI = Path(__file__).resolve().parents[2]; KOD = GEMI / "teslim/kod"
sys.path[:0] = [str(KOD), str(KOD / "egitim")]
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pandas as pd  # noqa: E402

SEN = Path(os.environ.get("SEN", GEMI / "deneyler/catboost_teslim/senaryo"))


class Karma:
    def __init__(self, a, b, w): self.a, self.b, self.w = a, b, w
    def predict(self, X): return self.w * self.a.predict(X) + (1 - self.w) * self.b.predict(X)


def kaptan(s, ad, kat, exclude):
    import calistir as C
    from kaptan.politika import PolitikaKaptan, model_yukle
    tur, _, arg = ad.partition(":")
    if tur == "pol":
        return PolitikaKaptan(s, C.goruntu, kat=kat, exclude=exclude, denetci=True)
    if tur == "cb":
        return PolitikaKaptan(s, C.goruntu, kat=kat, exclude=exclude, denetci=True, model_dir=Path(arg))
    if tur == "karma":   # karma:<w catboost>
        k = PolitikaKaptan(s, C.goruntu, kat=kat, exclude=exclude, denetci=True, model_dir=KOD / "data/model/catboost")
        r, h, _ = model_yukle(None, kat)
        w = float(arg); k.m_rota, k.m_hiz = Karma(k.m_rota, r, w), Karma(k.m_hiz, h, w)
        return k
    raise ValueError(ad)


def kos(is_):
    import calistir as C
    import politika_degerlendir as PD
    yol, cikti, ad, kat, haric, ek = is_
    C.KORUMA_AYAR[ad] = {"n_kara": 8, "kara_mesafe": True}
    C.kaptan_kur = lambda s, tur, kat=None, exclude=None: kaptan(s, tur, kat, exclude)
    try:
        r = C.calistir(yol, cikti, ad, kat=kat, exclude=haric)
    except Exception as e:   # senaryo üretim hatası: hepsinde atlanır, raporlanır
        print("HATA", ad, ek["senaryo"], repr(e)[:120])
        return {**ek, "varyant": ad, "hata": 1}
    return PD.olc(yol, cikti, {**ek, "varyant": ad, "koruma_mudahale": r["mudahale"], "adim": r["adim"], "denetci": r.get("denetci", 0)})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("calisma"); ap.add_argument("--varyant", required=True)
    ap.add_argument("--gruplar", default="tekrar,final")
    a = ap.parse_args(); W = Path(a.calisma); W.mkdir(parents=True, exist_ok=True)
    bilgi = json.loads((KOD / "data/model/politika/model_bilgi.json").read_text(encoding="utf-8"))
    isler = []
    for i, ad in enumerate(a.varyant.split(",")):
        if "tekrar" in a.gruplar:
            for f in sorted(SEN.glob("tekrar_*.json")):
                tid = f.stem.replace("tekrar_", "")
                isler.append((str(f), str(W / f"tekrar_{i}"), ad, bilgi["kat_gecis"][tid], [tid], {"grup": "tekrar", "senaryo": tid}))
        if "final" in a.gruplar:
            for f in sorted((KOD.parent / "finaller").glob("*.json")):
                isler.append((str(f), str(W / f"final_{i}"), ad, None, None, {"grup": "final", "senaryo": f.stem}))
    with ProcessPoolExecutor(8) as ex:
        R = pd.DataFrame(list(ex.map(kos, isler, chunksize=1)))
    R.to_csv(W / "sonuclar.csv", index=False)
    if "hata" in R:
        bad = set(R[R.hata == 1].senaryo); print("hatalı senaryo (hepsinden çıkarıldı):", bad); R = R[~R.senaryo.isin(bad)]
    pd.set_option("display.width", 220)
    for grup in a.gruplar.split(","):
        G = R[R.grup == grup]
        o = G.groupby("varyant", sort=False).agg(n=("senaryo", "count"), cikis=("cikis", "mean"), karaya=("karaya_adim", "sum"),
            fizik=("fizik_ihlal_adim", "sum"), alti50=("alti50_adim", lambda x: int((x > 0).sum())),
            en_yakin_min=("en_yakin_m", "min"), p10=("en_yakin_m", lambda x: x.quantile(.1)),
            mudahale=("koruma_mudahale", "sum"), denetci=("denetci", "sum"), adim=("adim", "sum"),
            **({"yol_m": ("yol_m", "mean"), "zaman_sn": ("zaman_sn", "mean"), "hiz_kn": ("hiz_kn", "mean")} if grup == "tekrar" else {}))
        o["mudahale"] = (o.mudahale / o.adim).round(3); o["denetci"] = (o.denetci / o.adim).round(3)
        print(f"\n=== {grup} ===\n" + o.drop(columns="adim").round(2).to_string())


if __name__ == "__main__":
    main()
