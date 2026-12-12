"""CatBoost (simetrik ağaç) modelini catboost paketi OLMADAN değerlendirir.

Model eğitimde CatBoost ile eğitildi (teslim/kod/egitim/catboost_egit.py), sonra ağaçlar .npz dosyasına çevrildi
(teslim/kod/egitim/catboost_donustur.py). Çalışırken yalnızca numpy gerekir: jüri ortamına yeni bağımlılık girmez.
Tahmin, CatBoost'un kendi tahminiyle aynıdır (dönüştürücü bunu eğitim verisinde denetler).

CatBoost kuralı: özellik float32'ye çevrilir; ağaçtaki k. bölme "x > eşik" ise yaprak indeksinin k. biti 1'dir;
eksik değer (NaN) "koşul yanlış" sayılır (nan_value_treatment = AsFalse / Min). Sonuç = ölçek * Σ yaprak + sapma.
"""
from pathlib import Path

import numpy as np


class SimetrikAgac:
    def __init__(self, yol):
        z = np.load(Path(yol))
        self.oz = z["ozellik"].astype(np.int64)        # (ağaç, derinlik)
        self.esik = z["esik"].astype(np.float32)        # (ağaç, derinlik)
        self.yaprak = z["yaprak"].astype(np.float64)    # (ağaç, 2**derinlik)
        self.olcek, self.sapma = float(z["olcek"]), float(z["sapma"])
        self.agirlik = (1 << np.arange(self.oz.shape[1])).astype(np.int64)
        self.n_ozellik = int(z["n_ozellik"])

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.n_ozellik:
            raise ValueError(f"özellik sayısı {X.shape[1]} != {self.n_ozellik}")
        t = np.arange(len(self.oz))
        out = np.empty(len(X))
        for i in range(0, len(X), 2048):                # bellek: parça parça
            B = X[i:i + 2048][:, self.oz] > self.esik     # (n, ağaç, derinlik); NaN > eşik -> False
            idx = B.astype(np.int64) @ self.agirlik       # (n, ağaç)
            out[i:i + 2048] = self.yaprak[t, idx].sum(axis=1)
        return self.olcek * out + self.sapma
