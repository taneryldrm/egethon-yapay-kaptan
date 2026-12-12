"""Politika kaptanı eğitimi: gerçek kaptanların 30 sn'lik Δrota ve Δhız kararları (HistGradientBoosting).

Girdi : data/model/politika/egitim_verisi.parquet (egitim/politika_veri.py: gerçek kaptan kararları)
        data/model/politika/egitim_verisi_dagger*.parquet (varsa; politika_veri.py --dagger: modelin kendi
        sürüşünde ulaştığı durumlar, gerçek ize dönüş kararıyla etiketli; ağırlık DAGGER_AGIRLIK)
Çıktı : data/model/politika/tam_y_drota.joblib, tam_y_dhiz.joblib     (teslimde kullanılan: tüm veri)
        data/model/politika/kat{0..4}_y_*.joblib                       (değerlendirme: o gemiyi görmemiş modeller)
        data/model/politika/model_bilgi.json                           (özellikler, hiperparametreler, kat eşlemesi,
                                                                       girdi dosyası özetleri, doğrulama metrikleri)
Doğrulama: gemiye göre gruplanmış 5 katlı çapraz doğrulama (aynı gemi hem eğitimde hem testte olmaz).
Karşılaştırma: "değiştirme" (Δ=0) ve elle yazılmış dümen kuralı (profil ileri bakış noktasına dön, hızı koru).
Kullanım: .venv/bin/python -I teslim/kod/egitim/politika_egit.py
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

KOD = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOD)]

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from kaptan.politika import HEDEFLER, OZELLIKLER  # noqa: E402

MD = KOD / "data/model/politika"
HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
          loss="squared_error", early_stopping=False, random_state=0)
SINIR = {"y_drota": 14.9, "y_dhiz": 0.8}
DAGGER_AGIRLIK = 0.5


def ozet(yol):
    return hashlib.sha256(Path(yol).read_bytes()).hexdigest()


def model():
    return HistGradientBoostingRegressor(**HP)


def main():
    D = pd.read_parquet(MD / "egitim_verisi.parquet")
    dagger_dosya = sorted(MD.glob("egitim_verisi_dagger*.parquet"))
    Dd = pd.concat([pd.read_parquet(f) for f in dagger_dosya], ignore_index=True) if dagger_dosya else D.iloc[:0]
    X = D[OZELLIKLER].to_numpy(float)
    gemiler = np.sort(D.track_id.unique())
    kat_of = {int(t): int(i % 5) for i, t in enumerate(gemiler)}      # deterministik gemi -> kat
    kat = D.track_id.map(kat_of).to_numpy()
    Xd, katd = Dd[OZELLIKLER].to_numpy(float), Dd.track_id.map(kat_of).to_numpy()
    XA = np.vstack([X, Xd]); katA = np.r_[kat, katd]
    wA = np.r_[np.ones(len(D)), np.full(len(Dd), DAGGER_AGIRLIK)]
    print(f"gerçek örnek {len(D)}, DAgger örnek {len(Dd)} ({[f.name for f in dagger_dosya]})")
    kural = {"y_drota": np.clip(D.takip_fark.to_numpy(), -14.9, 14.9), "y_dhiz": np.zeros(len(D))}
    metrik = {}
    for h in HEDEFLER:
        y = D[h].to_numpy(float)
        yA = np.r_[y, Dd[h].to_numpy(float)]
        tahmin = np.zeros(len(D))
        for k in range(5):
            m = model().fit(XA[katA != k], yA[katA != k], sample_weight=wA[katA != k])
            tahmin[kat == k] = np.clip(m.predict(X[kat == k]), -SINIR[h], SINIR[h])
            joblib.dump(m, MD / f"kat{k}_{h}.joblib", compress=3)
        tam = model().fit(XA, yA, sample_weight=wA)
        joblib.dump(tam, MD / f"tam_{h}.joblib", compress=3)
        trafik_yakin = (D.n_large_1km > 0) | (D.cpa_min < 500)
        metrik[h] = {
            "mae_model": float(np.mean(np.abs(tahmin - y))),
            "mae_degistirme": float(np.mean(np.abs(y))),
            "mae_kural": float(np.mean(np.abs(kural[h] - y))),
            "mae_model_trafik_yakin": float(np.mean(np.abs(tahmin - y)[trafik_yakin])),
            "mae_degistirme_trafik_yakin": float(np.mean(np.abs(y)[trafik_yakin])),
            "r2_model": float(1 - np.sum((tahmin - y) ** 2) / np.sum((y - y.mean()) ** 2)),
        }
        print(h, {k: round(v, 4) for k, v in metrik[h].items()})
    bilgi = {
        "model": "HistGradientBoostingRegressor x2 (Δrota °, Δhız kn), 30 sn karar ufku",
        "hedefler": list(HEDEFLER), "ozellikler": OZELLIKLER, "hiperparametreler": HP,
        "karar_araligi_sn": 30, "tahmin_ufku_sn": 30,
        "dagger": {"dosyalar": [f.name for f in dagger_dosya], "ornek": int(len(Dd)), "agirlik": DAGGER_AGIRLIK},
        "veri": {"ornek": int(len(D)), "gecis": int(D.transit_id.nunique()), "gemi": int(len(gemiler)),
                 "fazlar_sn": sorted(D.faz.unique().tolist()),
                 "ts_araligi": [str(pd.to_datetime(D.ts.min(), unit="s")), str(pd.to_datetime(D.ts.max(), unit="s"))]},
        "kaynak": "53 günlük ham AIS (ais_*.json) -> clean_ais -> extract_transits -> build_reference (profiles.npz) "
                  "-> politika_veri -> politika_egit",
        "girdi_sha256": {"egitim_verisi.parquet": ozet(MD / "egitim_verisi.parquet"),
                         **{f.name: ozet(f) for f in dagger_dosya},
                         "profiles.npz": ozet(KOD / "data/model/profiles.npz"),
                         "centerline.csv": ozet(KOD / "data/model/centerline.csv")},
        "dogrulama": "gemiye göre gruplanmış 5 katlı çapraz doğrulama", "metrikler": metrik,
        "kat_gemi": {str(t): k for t, k in kat_of.items()},
        "kat_gecis": {str(t): kat_of[int(g)] for t, g in D.groupby("transit_id").track_id.first().items()},
        "surumler": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__},
        "uretim_zamani_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    (MD / "model_bilgi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1), encoding="utf-8")
    print("kaydedildi:", MD)


if __name__ == "__main__":
    main()
