"""Adım 0.5b: Davranış klonlama modeli (HistGradientBoosting = LightGBM benzeri), gemi bazında 5 katlı.

Çıktı: data/model/bc/fold{k}_{y_d,y_v}.joblib, full_{y_d,y_v}.joblib, folds.json, metrics.json
       reports/bc_importance.png
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold
from kaptan.features import FEATURES

OUT = ROOT / "data/model/bc"; OUT.mkdir(parents=True, exist_ok=True)
HZ = int(sys.argv[sys.argv.index("--h") + 1]) if "--h" in sys.argv else 300
TARGETS = {f"y_d_{HZ}": ("e_d", 500), f"y_v_{HZ}": ("e_v", 6)}

def model():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=48,
                                         min_samples_leaf=80, l2_regularization=1.0, loss="absolute_error",
                                         random_state=0)

def mae(a, b): return float(np.nanmean(np.abs(a - b)))

def main():
    D = pd.read_parquet(ROOT / "data/model/bc_dataset.parquet")
    for y, (_, c) in TARGETS.items():
        D[y] = D[y].clip(-c, c)
    D = D.dropna(subset=list(TARGETS))
    X, groups = D[FEATURES], D.track_id.values
    gkf = GroupKFold(5)
    folds, metrics = {}, {}
    oof = {y: np.zeros(len(D)) for y in TARGETS}
    for k, (tr, va) in enumerate(gkf.split(X, groups=groups)):
        for tid in D.transit_id.iloc[va].unique():
            folds[tid] = k
        for y in TARGETS:
            m = model().fit(X.iloc[tr], D[y].iloc[tr])
            oof[y][va] = m.predict(X.iloc[va])
            joblib.dump(m, OUT / f"fold{k}_{y}.joblib")
        print(f"kat {k} tamam", flush=True)
    close_ahead = ((D.as_ds < 800) & (D.as_dv < -0.5) & (D.as_dd.abs() < 100)).values  # önünde yavaş gemi
    for y, (pers, _) in TARGETS.items():
        t = D[y].values; p = oof[y]; per = D[pers].values
        metrics[y] = {"mae_model": mae(t, p), "mae_persistence": mae(t, per), "mae_reference": mae(t, 0 * t),
                      "mae_model_close_ahead": mae(t[close_ahead], p[close_ahead]),
                      "mae_persistence_close_ahead": mae(t[close_ahead], per[close_ahead])}
    for y in TARGETS:
        joblib.dump(model().fit(X, D[y]), OUT / f"full_{y}.joblib")
    json.dump({"horizon_s": HZ, "folds": folds}, open(OUT / "folds.json", "w"))
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    print(json.dumps(metrics, indent=1))
    # özellik önemi (son katın doğrulama verisinden örneklem)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    va_idx = np.where(np.array([folds[t] for t in D.transit_id]) == 4)[0]
    smp = np.random.default_rng(0).choice(va_idx, min(15000, len(va_idx)), replace=False)
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    for a, y in zip(ax, TARGETS):
        m = joblib.load(OUT / f"fold4_{y}.joblib")
        pi = permutation_importance(m, X.iloc[smp], D[y].iloc[smp], n_repeats=3, random_state=0,
                                    scoring="neg_mean_absolute_error", n_jobs=8)
        imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values().tail(15)
        imp.plot.barh(ax=a); a.set_title({"y_d": "Yanal konum kararı", "y_v": "Hız kararı"}[y[:3]] + f" ({HZ} s)" + " – en önemli özellikler")
    plt.tight_layout(); plt.savefig(ROOT / "reports/bc_importance.png", dpi=100)

if __name__ == "__main__":
    main()
