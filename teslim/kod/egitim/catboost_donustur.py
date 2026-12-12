"""CatBoost modellerini (joblib) catboost paketi gerektirmeyen .npz biçimine çevirir ve birebir aynı tahmin verdiğini denetler.

  <catboost kurulu python> -I egitim/catboost_donustur.py <joblib_klasoru> <cikti_klasoru> [<egitim_verisi.parquet>]

Her <ad>.joblib için <cikti>/<ad>.npz yazılır; model_bilgi.json kopyalanır. Çalışırken kaptan/agac.py okur.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

KOD = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOD)]

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from kaptan.agac import SimetrikAgac  # noqa: E402


def donustur(joblib_yol, npz_yol):
    m = joblib.load(joblib_yol)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.json"
        m.save_model(str(p), format="json")
        j = json.loads(p.read_text())
    ff = j["features_info"]["float_features"]
    for f in ff:
        assert f["nan_value_treatment"] in ("AsFalse", "AsIs"), f
        assert f["feature_index"] == f["flat_feature_index"]
    agac = j["oblivious_trees"]
    D = len(agac[0]["splits"])
    assert all(len(a["splits"]) == D for a in agac), "farklı derinlik"
    oz = np.array([[s["float_feature_index"] for s in a["splits"]] for a in agac], np.int16)
    esik = np.array([[s["border"] for s in a["splits"]] for a in agac], np.float32)
    yaprak = np.array([a["leaf_values"] for a in agac], np.float64)
    olcek, sapma = j["scale_and_bias"]
    np.savez_compressed(npz_yol, ozellik=oz, esik=esik, yaprak=yaprak, olcek=float(olcek),
                        sapma=float(sapma[0]), n_ozellik=len(ff))
    return m


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    X = None
    if len(sys.argv) > 3:
        import pandas as pd
        bilgi = json.loads((src / "model_bilgi.json").read_text(encoding="utf-8"))
        D = pd.read_parquet(sys.argv[3])
        X = D[bilgi["ozellikler"]].to_numpy(float)
        X = X[np.random.default_rng(0).choice(len(X), min(20000, len(X)), replace=False)]
    for f in sorted(src.glob("*.joblib")):
        m = donustur(f, dst / (f.stem + ".npz"))
        if X is not None:
            a, b = m.predict(X), SimetrikAgac(dst / (f.stem + ".npz")).predict(X)
            fark = float(np.abs(a - b).max())
            print(f"{f.stem}: en büyük fark {fark:.2e}")
            assert fark < 1e-6, f"{f.stem}: tahmin farkı {fark}"
        else:
            print(f.stem)
    shutil.copy(src / "model_bilgi.json", dst / "model_bilgi.json")


if __name__ == "__main__":
    main()
