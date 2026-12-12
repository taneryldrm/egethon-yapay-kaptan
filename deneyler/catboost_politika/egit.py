"""CatBoost politika modeli: teslimdeki politika modeliyle (politika_egit.py) AYNI veri, girdi, hedef, kat ve DAgger
ağırlığı; yalnızca model HistGradientBoosting yerine CatBoost. Teslim klasörüne yazmaz.

  deneyler/.venv/bin/python -I deneyler/catboost_politika/egit.py

Çıktı: deneyler/catboost_politika/model/ — tam_y_*.joblib, kat{0..4}_y_*.joblib, model_bilgi.json
(PolitikaKaptan(model_dir=...) ile doğrudan yüklenir; dosya adları politika modeliyle aynı biçimde)
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

KOK = Path(__file__).resolve().parent
GEMI = KOK.parents[1]
KOD = GEMI / "teslim" / "kod"
sys.path[:0] = [str(KOD), str(KOD / "egitim")]

import catboost  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402

from kaptan.politika import HEDEFLER, OZELLIKLER  # noqa: E402
import politika_egit as PE  # noqa: E402  (SINIR, DAGGER_AGIRLIK, ozet: aynı ayarlar)

MD_GIRDI = KOK / "veri"          # ekibin egitim_verisi.parquet kopyası (12:55 itibarıyla, DAgger yok)
MD = KOK / "model"
HP = dict(iterations=1000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0, loss_function="RMSE", random_seed=0,
          thread_count=8, verbose=False, allow_writing_files=False)


def model():
    return CatBoostRegressor(**HP)


def main():
    MD.mkdir(parents=True, exist_ok=True)
    D = pd.read_parquet(MD_GIRDI / "egitim_verisi.parquet")
    dagger_dosya = []                 # ekibin güncel politika modeli DAgger'sız: aynı koşul
    Dd = pd.concat([pd.read_parquet(f) for f in dagger_dosya], ignore_index=True) if dagger_dosya else D.iloc[:0]
    X = D[OZELLIKLER].to_numpy(float)
    gemiler = np.sort(D.track_id.unique())
    kat_of = {int(t): int(i % 5) for i, t in enumerate(gemiler)}      # politika_egit.py ile aynı gemi -> kat
    kat = D.track_id.map(kat_of).to_numpy()
    Xd, katd = Dd[OZELLIKLER].to_numpy(float), Dd.track_id.map(kat_of).to_numpy()
    XA = np.vstack([X, Xd]); katA = np.r_[kat, katd]
    wA = np.r_[np.ones(len(D)), np.full(len(Dd), PE.DAGGER_AGIRLIK)]
    print(f"gerçek örnek {len(D)}, DAgger örnek {len(Dd)}, özellik {len(OZELLIKLER)}", flush=True)
    metrik, sure = {}, {}
    for h in HEDEFLER:
        t0 = time.time()
        y = D[h].to_numpy(float)
        yA = np.r_[y, Dd[h].to_numpy(float)]
        tahmin = np.zeros(len(D))
        for k in range(5):
            m = model().fit(XA[katA != k], yA[katA != k], sample_weight=wA[katA != k])
            tahmin[kat == k] = np.clip(m.predict(X[kat == k]), -PE.SINIR[h], PE.SINIR[h])
            joblib.dump(m, MD / f"kat{k}_{h}.joblib", compress=3)
            print(f"  {h} kat {k} bitti ({time.time() - t0:.0f} sn)", flush=True)
        tam = model().fit(XA, yA, sample_weight=wA)
        joblib.dump(tam, MD / f"tam_{h}.joblib", compress=3)
        trafik_yakin = (D.n_large_1km > 0) | (D.cpa_min < 500)
        metrik[h] = {
            "mae_model": float(np.mean(np.abs(tahmin - y))),
            "mae_degistirme": float(np.mean(np.abs(y))),
            "mae_model_trafik_yakin": float(np.mean(np.abs(tahmin - y)[trafik_yakin])),
            "mae_degistirme_trafik_yakin": float(np.mean(np.abs(y)[trafik_yakin])),
            "r2_model": float(1 - np.sum((tahmin - y) ** 2) / np.sum((y - y.mean()) ** 2)),
        }
        sure[h] = round(time.time() - t0, 1)
        print(h, {k: round(v, 4) for k, v in metrik[h].items()}, flush=True)
    bilgi = {
        "model": "CatBoostRegressor x2 (Δrota °, Δhız kn), 30 sn karar ufku — politika modeliyle aynı veri/girdi/kat",
        "hedefler": list(HEDEFLER), "ozellikler": OZELLIKLER, "hiperparametreler": HP,
        "karar_araligi_sn": 30, "tahmin_ufku_sn": 30,
        "dagger": {"dosyalar": [f.name for f in dagger_dosya], "ornek": int(len(Dd)), "agirlik": PE.DAGGER_AGIRLIK},
        "veri": {"ornek": int(len(D)), "gecis": int(D.transit_id.nunique()), "gemi": int(len(gemiler))},
        "girdi_sha256": {"egitim_verisi.parquet": PE.ozet(MD_GIRDI / "egitim_verisi.parquet"),
                         **{f.name: PE.ozet(f) for f in dagger_dosya}},
        "dogrulama": "gemiye göre gruplanmış 5 katlı çapraz doğrulama (politika modeliyle aynı katlar)",
        "metrikler": metrik, "egitim_suresi_sn": sure,
        "kat_gemi": {str(t): k for t, k in kat_of.items()},
        "kat_gecis": {str(t): kat_of[int(g)] for t, g in D.groupby("transit_id").track_id.first().items()},
        "surumler": {"python": sys.version.split()[0], "catboost": catboost.__version__, "numpy": np.__version__},
        "uretim_zamani_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    (MD / "model_bilgi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1), encoding="utf-8")
    print("kaydedildi:", MD)


if __name__ == "__main__":
    main()
