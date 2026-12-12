"""Kapalı döngü: ekibin politika_degerlendir.py betiği aynen, yalnızca 'catboost' kaptanı eklenir.

  deneyler/.venv/bin/python -I deneyler/catboost_politika/simulasyon.py deneyler/catboost_politika/sim --kaptanlar politika,catboost

'catboost' = PolitikaKaptan (aynı özellikler, aynı koruma/fizik zinciri) + deneyler/catboost_politika/model.
Teslim klasörüne yazmaz.
"""
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent
KOD = KOK.parents[1] / "teslim" / "kod"
sys.path[:0] = [str(KOD), str(KOD / "egitim")]

import politika_degerlendir as PD  # noqa: E402

MODEL = KOK / "model"
MODEL2 = Path(__import__("os").environ.get("MODEL2", KOK / "model2"))


def _kendi_kat(md, kat, exclude):
    """Deney modelinin kendi gemi->kat eşlemesi (sızıntı olmasın): tekrar/açık geçişinde o gemiyi görmemiş kat."""
    import json
    if not exclude:
        return None if kat is None else kat
    b = json.loads((Path(md) / "model_bilgi.json").read_text(encoding="utf-8"))
    return b["kat_gecis"].get(str(exclude[0]), kat)


def kos(is_):
    import calistir as C
    from kaptan.politika import PolitikaKaptan
    orj = C.kaptan_kur

    def kur(s, tur, kat=None, exclude=None):
        if tur == "catboost":
            k = PolitikaKaptan(s, C.goruntu, kat=_kendi_kat(MODEL, kat, exclude), exclude=exclude, model_dir=MODEL)
            k.ad = "catboost (aynı politika girdileri)"
            return k
        if tur == "catboost2":
            sys.path.insert(0, str(KOK))
            from kara_kaptan import KaraKaptan
            return KaraKaptan(s, C.goruntu, kat=_kendi_kat(MODEL2, kat, exclude), exclude=exclude, model_dir=MODEL2)
        return orj(s, tur, kat, exclude)

    C.kaptan_kur = kur
    for k_ in ("catboost", "catboost2"):
        C.KORUMA_AYAR.setdefault(k_, C.KORUMA_AYAR["politika"])   # politikayla aynı koruma ayarı
    import os, json
    ek = json.loads(os.environ.get("KORUMA_EK", "{}"))           # deneme: iki kaptana da aynı ek koruma ayarı
    if ek:
        for k_ in ("politika", "catboost"):
            C.KORUMA_AYAR[k_] = {**C.KORUMA_AYAR["politika" if k_ == "catboost" else k_], **ek}
    yol, cikti, tur, kat, haric, ek = is_
    r = C.calistir(yol, cikti, tur, kat=kat, exclude=haric)
    return PD.olc(yol, cikti, {**ek, "kaptan": tur, "koruma_mudahale": r["mudahale"], "adim": r["adim"]})


if __name__ == "__main__":
    PD.kos = kos
    PD.main()
