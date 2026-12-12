"""CatBoost v2: politika girdileri + KARA girdileri (7 yöne yasak alana uzaklık), gerçek veri + güvenli uzmanlı DAgger.
Aynı gemi->kat eşlemesi (gemi bazlı 5 kat). Finaller kullanılmaz. Teslim klasörüne yazmaz.

  deneyler/.venv/bin/python -I deneyler/catboost_politika/egit2.py <cikti_model_klasoru> <dagger1.parquet> [...]
"""
import json, sys, time
from datetime import datetime, timezone
from pathlib import Path

KOK = Path(__file__).resolve().parent
KOD = KOK.parents[1] / "teslim" / "kod"
sys.path[:0] = [str(KOK), str(KOD), str(KOD / "egitim")]

import catboost, joblib, numpy as np, pandas as pd  # noqa: E402,E401
from catboost import CatBoostRegressor  # noqa: E402
from kaptan.politika import HEDEFLER, OZELLIKLER, _ref  # noqa: E402
from kara import KARA_OZELLIKLER, kara_ozellik  # noqa: E402
import politika_egit as PE  # noqa: E402
from egit import HP  # noqa: E402

OZ2 = OZELLIKLER + KARA_OZELLIKLER


def main():
    MD = Path(sys.argv[1]); MD.mkdir(parents=True, exist_ok=True)
    dosyalar = [Path(f) for f in sys.argv[2:]]
    D = pd.read_parquet(KOK / "veri" / "egitim_verisi.parquet")
    cl = _ref()[0].centerline
    x, y = cl.to_xy(D.s.to_numpy(), D.d.to_numpy())
    cog = (np.asarray(cl.heading_at(D.s.to_numpy())) + D.cog_hat_fark.to_numpy()) % 360
    D[KARA_OZELLIKLER] = kara_ozellik(x, y, cog)
    Dd = pd.concat([pd.read_parquet(f) for f in dosyalar], ignore_index=True) if dosyalar else D.iloc[:0]
    gemiler = np.sort(D.track_id.unique())
    kat_of = {int(t): int(i % 5) for i, t in enumerate(gemiler)}
    kat = D.track_id.map(kat_of).to_numpy(); katd = Dd.track_id.map(kat_of).to_numpy()
    X, Xd = D[OZ2].to_numpy(float), Dd[OZ2].to_numpy(float)
    XA, katA = np.vstack([X, Xd]), np.r_[kat, katd]
    wA = np.r_[np.ones(len(D)), np.full(len(Dd), PE.DAGGER_AGIRLIK)]
    print(f"gerçek {len(D)}, DAgger {len(Dd)}, özellik {len(OZ2)}", flush=True)
    metrik = {}
    for h in HEDEFLER:
        t0 = time.time(); y = D[h].to_numpy(float); yA = np.r_[y, Dd[h].to_numpy(float)]
        tahmin = np.zeros(len(D))
        for k in range(5):
            m = CatBoostRegressor(**HP).fit(XA[katA != k], yA[katA != k], sample_weight=wA[katA != k])
            tahmin[kat == k] = np.clip(m.predict(X[kat == k]), -PE.SINIR[h], PE.SINIR[h])
            joblib.dump(m, MD / f"kat{k}_{h}.joblib", compress=3)
        joblib.dump(CatBoostRegressor(**HP).fit(XA, yA, sample_weight=wA), MD / f"tam_{h}.joblib", compress=3)
        metrik[h] = {"mae_model": float(np.mean(np.abs(tahmin - y))), "mae_degistirme": float(np.mean(np.abs(y)))}
        print(h, metrik[h], f"{time.time() - t0:.0f} sn", flush=True)
    bilgi = {"model": "CatBoostRegressor x2 + kara girdileri + güvenli uzmanlı DAgger", "hedefler": list(HEDEFLER),
             "ozellikler": OZ2, "hiperparametreler": HP,
             "dagger": {"dosyalar": [f.name for f in dosyalar], "ornek": int(len(Dd)), "agirlik": PE.DAGGER_AGIRLIK},
             "metrikler": metrik, "kat_gemi": {str(t): k for t, k in kat_of.items()},
             "kat_gecis": {str(t): kat_of[int(g)] for t, g in D.groupby("transit_id").track_id.first().items()},
             "surumler": {"python": sys.version.split()[0], "catboost": catboost.__version__},
             "uretim_zamani_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
    (MD / "model_bilgi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1), encoding="utf-8")
    print("kaydedildi:", MD)


if __name__ == "__main__":
    main()
