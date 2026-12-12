"""Modelleri ortak veri setinde (veri/ornekler.npz) aynı ayrımla eğitir ve tek adım hatasını raporlar.

  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/egit.py mlp gru cnn catboost ridge rf
  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/egit.py gru --trafiksiz     # ablasyon

Eğitim: 'egitim' grubu; erken durdurma / ayar seçimi: 'dogrulama' grubu (250 m+ ayrılmış gemiler).
'test' ve 'acik' grupları yalnızca raporlanır. Finaller hiç kullanılmaz.
Çıktı: modeller/<ad>/ (model dosyası + meta.json), sonuclar/tek_adim_<ad>.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import ortak as O
from modeller import Model, Normal, ag_kur, duzlestir, _sec

AYAR = {
    "mlp": {"gizli": 128, "dropout": 0.1, "lr": 2e-3, "batch": 512, "epok": 40, "sabir": 5, "wd": 1e-5},
    "gru": {"gizli": 64, "dropout": 0.0, "lr": 2e-3, "batch": 512, "epok": 40, "sabir": 5, "wd": 1e-5},
    "cnn": {"gizli": 64, "dropout": 0.0, "lr": 2e-3, "batch": 512, "epok": 40, "sabir": 5, "wd": 1e-5},
    "catboost": {"iterations": 2000, "depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 3, "od_wait": 100},
    "ridge": {"alpha_izgara": [0.1, 1.0, 10.0, 100.0, 1000.0]},
    "rf": {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 5, "max_features": 0.3},
}


def veri():
    z = np.load(O.VERI / "ornekler.npz")
    meta = pd.read_parquet(O.VERI / "ornek_meta.parquet")
    return z["X_adim"], z["X_sabit"], z["Y"], meta


def egit_ag(tur, a, s, y, av, sv, yv, ayar, log):
    import torch
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    g = ag_kur(tur, a.shape[-1], s.shape[-1], ayar)
    opt = torch.optim.Adam(g.parameters(), lr=ayar["lr"], weight_decay=ayar["wd"])
    A, S, Y = map(torch.from_numpy, (a, s, y)); Av, Sv, Yv = map(torch.from_numpy, (av, sv, yv))
    en_iyi, durum, sabir = np.inf, None, 0
    gen = torch.Generator().manual_seed(0)
    for ep in range(ayar["epok"]):
        g.train(); perm = torch.randperm(len(A), generator=gen); top = 0.0
        for i in range(0, len(A), ayar["batch"]):
            k = perm[i:i + ayar["batch"]]
            opt.zero_grad(); kayip = ((g(A[k], S[k]) - Y[k]) ** 2).mean(); kayip.backward(); opt.step()
            top += float(kayip) * len(k)
        g.eval()
        with torch.no_grad():
            v = float(((g(Av, Sv) - Yv) ** 2).mean())
        log.append({"epok": ep, "egitim_mse": top / len(A), "dogrulama_mse": v})
        if v < en_iyi - 1e-4:
            en_iyi, durum, sabir = v, {k: t.clone() for k, t in g.state_dict().items()}, 0
        else:
            sabir += 1
            if sabir >= ayar["sabir"]:
                break
    g.load_state_dict(durum); g.eval()
    return g


def tek_adim(model, a, s, y, meta):
    rel, hiz = model.tahmin(a, s)
    d = meta[["passage_id", "track_id", "grup", "T_rel", "length_m"]].copy()
    d["rota_hata_der"] = np.abs(O.wrap(rel - y[:, 0])); d["hiz_hata_kn"] = np.abs(hiz - y[:, 1])
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("modeller", nargs="+"); ap.add_argument("--trafiksiz", action="store_true")
    ap.add_argument("--ek", default="")
    arg = ap.parse_args()
    A, S, Y, M = veri()
    tr, dg = (M.grup == "egitim").values, (M.grup == "dogrulama").values
    for tur in arg.modeller:
        t_bas = time.time()
        ad = tur + ("_trafiksiz" if arg.trafiksiz else "") + arg.ek
        adim_k, sabit_k = O.kolonlar(not arg.trafiksiz)
        meta = {"ad": ad, "tur": tur, "trafik": not arg.trafiksiz, "adim_kolon": adim_k, "sabit_kolon": sabit_k,
                "hedef_kolon": O.HEDEF_KOLON, "giris_boyutu": [O.N_GECMIS, len(adim_k)], "sabit_boyutu": len(sabit_k),
                "duz_boyut": O.N_GECMIS * len(adim_k) + len(sabit_k), "F": len(adim_k), "S": len(sabit_k),
                "ayar": AYAR[tur], "egitim_ornek": int(tr.sum()), "dogrulama_ornek": int(dg.sum())}
        a = _sec(A, meta)
        norm = Normal.ogren(a[tr], S[tr], Y[tr])
        an, sn = norm.x(a, S); yn = norm.y(Y)
        log = []
        if tur in ("mlp", "gru", "cnn"):
            g = egit_ag(tur, an[tr], sn[tr], yn[tr], an[dg], sn[dg], yn[dg], AYAR[tur], log)
        elif tur == "catboost":
            from catboost import CatBoostRegressor
            X, Xv = duzlestir(an[tr], sn[tr]), duzlestir(an[dg], sn[dg])
            g = []
            for h in range(2):
                p = AYAR[tur]
                m = CatBoostRegressor(iterations=p["iterations"], depth=p["depth"], learning_rate=p["learning_rate"],
                                      l2_leaf_reg=p["l2_leaf_reg"], loss_function="RMSE", random_seed=0,
                                      thread_count=8, od_type="Iter", od_wait=p["od_wait"], use_best_model=True,
                                      verbose=False, allow_writing_files=False)
                m.fit(X, yn[tr, h], eval_set=(Xv, yn[dg, h]))
                log.append({"hedef": O.HEDEF_KOLON[h], "en_iyi_iterasyon": int(m.get_best_iteration())})
                g.append(m)
            g = tuple(g)
        elif tur == "ridge":
            from sklearn.linear_model import Ridge
            X, Xv = duzlestir(an[tr], sn[tr]), duzlestir(an[dg], sn[dg])
            en = None
            for al in AYAR[tur]["alpha_izgara"]:
                m = Ridge(alpha=al).fit(X, yn[tr]); v = float(((m.predict(Xv) - yn[dg]) ** 2).mean())
                log.append({"alpha": al, "dogrulama_mse": v})
                if en is None or v < en[0]:
                    en = (v, m, al)
            g = en[1]; meta["secilen_alpha"] = en[2]
        elif tur == "rf":
            from sklearn.ensemble import RandomForestRegressor
            p = AYAR[tur]
            g = RandomForestRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                      n_jobs=8, random_state=0).fit(duzlestir(an[tr], sn[tr]), yn[tr])
        meta["egitim_log"] = log
        meta["egitim_sn"] = round(time.time() - t_bas, 1)
        model = Model(meta, g, norm)
        model.kaydet(O.MODELLER / ad)
        model = Model.yukle(O.MODELLER / ad)
        d = tek_adim(model, A, S, Y, M)
        O.SONUC.mkdir(parents=True, exist_ok=True)
        d.to_csv(O.SONUC / f"tek_adim_{ad}.csv", index=False)
        oz = d.groupby("grup")[["rota_hata_der", "hiz_hata_kn"]].mean().round(3)
        print(f"== {ad}  ({meta['egitim_sn']} sn)\n{oz}", flush=True)


if __name__ == "__main__":
    main()
