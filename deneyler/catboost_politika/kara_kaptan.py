"""Koşu sınıfı: PolitikaKaptan + kara girdileri; model_bilgi.json'daki özellik listesini kullanır."""
import json
from pathlib import Path

import joblib
import numpy as np

from kaptan.geo import to_xy, wrap180
from kaptan.politika import PolitikaKaptan, ozellikler
from kara import KARA_OZELLIKLER, kara_ozellik


class KaraKaptan(PolitikaKaptan):
    ad = "catboost + kara girdileri + güvenli DAgger"

    def __init__(self, s, goruntu, kat=None, exclude=None, model_dir=None):
        import kaptan.politika as KP
        orj = KP.model_yukle
        KP.model_yukle = lambda md, k: (None, None, None)
        try:
            super().__init__(s, goruntu, kat=kat, exclude=exclude)
        finally:
            KP.model_yukle = orj
        md = Path(model_dir); ad = "tam" if kat is None else f"kat{kat}"
        self.bilgi = json.loads((md / "model_bilgi.json").read_text(encoding="utf-8"))
        self.oz = self.bilgi["ozellikler"]
        self.m_rota, self.m_hiz = joblib.load(md / f"{ad}_y_drota.joblib"), joblib.load(md / f"{ad}_y_dhiz.joblib")

    def karar(self, durum, w, st, adim_sn):
        T = float(durum["ts"])
        od, ov = (0.0, 0.0) if self.onceki is None else (float(wrap180(durum["cog"] - self.onceki[0])),
                                                        float(durum["sog"] - self.onceki[1]))
        self.onceki = (float(durum["cog"]), float(durum["sog"]))
        self._snap = self.goruntu(w, st, T)
        cog = float(durum["cog"])
        f = ozellikler(self.p, durum["lat"], durum["lon"], cog, float(durum["sog"]), self._snap, od, ov, adim_sn)
        x, y = to_xy(durum["lat"], durum["lon"])
        f.update(zip(KARA_OZELLIKLER, kara_ozellik([float(x)], [float(y)], [cog])[0]))
        X = np.array([[f[k] for k in self.oz]], dtype=float)
        return (cog + float(self.m_rota.predict(X)[0])) % 360, float(durum["sog"]) + float(self.m_hiz.predict(X)[0])
