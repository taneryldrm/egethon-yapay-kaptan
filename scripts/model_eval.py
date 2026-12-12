"""Model karşılaştırması (açık döngü, bırak-birini-dışarıda): 377 kaliteli geçişte, puanlamadaki ölçüyle
(eksen boyunca 100 m'de e farkı, varış zamanı farkı, hız farkı) modelleri ve baseline'ı karşılaştırır.

  .venv/bin/python -I scripts/model_eval.py [--limit N]
Çıktı: reports/model_eval.csv (geçiş x model), reports/model_eval_ozet.csv, reports/model_eval.png

Modeller:
  baseline   organizatörün örnek kaptanı (eksen + 9,1 kn)
  knn        benzer gemilerin (boy/su çekimi/genişlik) gerçek geçişlerinin ortalama yol/hız profili
  knn_bas    knn + başlangıç durumuna koşullama: başlangıçtaki yanal konum ve hız farkı üstel sönümle taşınır
             (e: lambda_e, v: lambda_v; hiperparametreler bu betikte ızgara aramasıyla seçilir)
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from kaptan import official as O
from kaptan.geo import to_latlon
from kaptan.reference import ReferenceModel, smooth_profile
from bogaz import Eksen, ilerlet

EK = Eksen(O.V11 / "veri/eksen.csv")
GRID = np.arange(0, EK.uzunluk, 100.0)
KN = 1852.0 / 3600.0


def ilk_varis(s, t, v, e):
    s = np.maximum.accumulate(s); k = np.r_[True, np.diff(s) > 0]
    return s[k], t[k], v[k], e[k]


def gercek_profil(P):
    s, e, _ = EK.s_e(P.lat.values, P.lon.values)
    return ilk_varis(s, P.ts.values - P.ts.values[0], P.sog.values, e)


def hatalar(pred, real):
    """pred/real: (s, t, v, e) dizileri -> 3 hata (kontrol.py iz_metrikleri ile aynı)."""
    s1, t1, v1, e1 = pred; s2, t2, v2, e2 = real
    lo = np.ceil(max(s1[0], s2[0]) / 100) * 100; hi = min(s1[-1], s2[-1])
    g = np.arange(lo, hi + 1e-9, 100.0)
    ok = np.isfinite(v2) & (v2 < 102.2)
    return (float(np.mean(np.abs(np.interp(g, s1, e1) - np.interp(g, s2, e2)))),
            float(np.mean(np.abs(np.interp(g, s1, t1) - np.interp(g, s2, t2)))),
            float(np.mean(np.abs(np.interp(g, s1, v1) - np.interp(g, s2[ok], v2[ok])))))


def baseline(b, n=400):
    lat, lon, cog, sog = b["lat"], b["lon"], b["cog"], b["sog"]
    S, E, V, T = [], [], [], []
    for k in range(n):
        s, e, yon = EK.s_e(lat, lon)
        S.append(s[0]); E.append(e[0]); V.append(sog); T.append(30.0 * k)
        if lat >= 41.22:
            break
        want = (yon[0] - np.degrees(np.arctan(e[0] / 300.0))) % 360
        cog = (cog + np.clip((want - cog + 180) % 360 - 180, -14.9, 14.9)) % 360
        sog = float(np.clip(sog + np.clip(9.1 - sog, -0.8, 0.8), 0.5, 13.3))
        lat, lon = ilerlet(lat, lon, cog, sog, 30.0); lat, lon = float(lat), float(lon)
    return ilk_varis(np.array(S), np.array(T), np.array(V), np.array(E))


def knn_profil(ref, L, B, D, excl):
    p = ref.profile_for(L, D, B, exclude=excl)
    d, v = smooth_profile(p)
    x, y = ref.centerline.to_xy(p["s"], d)
    la, lo = to_latlon(x, y)
    s, e, _ = EK.s_e(la, lo)
    o = np.argsort(s)
    return s[o], e[o], np.asarray(v)[o]


def knn_durum(ref, L, B, D, excl, s0o, d0o, v0, k=25, w_s=1.0, sd=100.0, sv=1.0):
    """Komşuları boyutlarla birlikte başlangıçtaki yanal konum ve hıza göre de seçer (bizim orta hat koordinatı)."""
    S = ref.s_grid; j = int(np.clip(np.searchsorted(S, s0o + 300.0), 0, len(S) - 1))
    dist2 = ((ref.length - L) / 50.0) ** 2
    if np.isfinite(D): dist2 = dist2 + ((ref.draft - D) / 2.5) ** 2
    if np.isfinite(B): dist2 = dist2 + ((ref.beam - B) / 10.0) ** 2
    dd = np.nan_to_num((ref.D[:, j] - d0o) / sd, nan=3.0); vv = np.nan_to_num((ref.V[:, j] - v0) / sv, nan=3.0)
    dist2 = dist2 + w_s * (dd ** 2 + vv ** 2)
    if excl: dist2 = np.where(np.isin(ref.transit_id, excl), np.inf, dist2)
    idx = np.argsort(dist2)[:k]; w = np.exp(-0.5 * dist2[idx]); w = w / w.sum()
    from kaptan.reference import _wquantile
    p = {"s": S, "d": _wquantile(ref.D[idx], w, 0.5), "v": _wquantile(ref.V[idx], w, 0.5)}
    d, v = smooth_profile(p)
    x, y = ref.centerline.to_xy(S, d); la, lo = to_latlon(x, y)
    s, e, _ = EK.s_e(la, lo); o = np.argsort(s)
    return s[o], e[o], np.asarray(v)[o]


def kosullu(s, e, v, s0, e0, v0, lam_e, lam_v, v_kal=0.0):
    """Başlangıç farkı üstel sönümle: e(s) += (e0 - e(s0)) exp(-(s-s0)/lam_e); hız için de aynı;
    v_kal: hız farkının kalıcı kısmı (geminin genel hız seviyesi)."""
    ds = np.maximum(s - s0, 0)
    de = e0 - np.interp(s0, s, e); dv = v0 - np.interp(s0, s, v)
    e2 = e + de * np.exp(-ds / lam_e)
    v2 = v + dv * (v_kal + (1 - v_kal) * np.exp(-ds / lam_v))
    return e2, np.clip(v2, 0.5, 13.3)


def zamanla(s, e, v, s0):
    k = s >= s0
    s, e, v = s[k], e[k], v[k]
    t = np.r_[0, np.cumsum(np.diff(s) / (0.5 * (v[1:] + v[:-1]) * KN))]
    return s, t, v, e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); a = ap.parse_args()
    K = pd.read_csv(O.V11 / "veri/gecis_katalogu.csv", dtype={"passage_id": str})
    K = K[K.egitime_uygun & ~K.veri_hatasi]
    X = pd.read_csv(O.V11 / "veri/kesilmis_gecisler.csv", dtype={"passage_id": str})
    X = X[(X.lat.abs() <= 90) & (X.lon.abs() <= 180)]
    C = pd.read_csv(ROOT / "data/processed/transits_catalog.csv")
    ref = ReferenceModel.load()
    rows, cache, extra = [], [], []
    for i, r in enumerate(K.itertuples()):
        if a.limit and i >= a.limit:
            break
        P = X[X.passage_id == r.passage_id].sort_values("ts")
        G = P[P.phase == "gecis"].copy()
        G["sog"] = G.sog.where(G.sog < 102.2)
        G = G.dropna(subset=["sog"])
        if len(G) < 50 or not np.isfinite(r.length_m):
            continue
        real = gercek_profil(G)
        b = {"lat": G.lat.iloc[0], "lon": G.lon.iloc[0], "sog": G.sog.iloc[0],
             "cog": G.cog.iloc[0] if G.cog.iloc[0] < 360 else 0.0}
        s0, e0 = real[0][0], real[3][0]
        # geçmiş (son 300 sn) ortalama hız: anlık AIS gürültüsüne karşı
        H = P[(P.phase == "on_gozlem") & (P.sog < 102.2)]
        v0 = float(np.nanmean(np.r_[H.sog.values[-6:], b["sog"]]))
        c = C[(C.track_id == r.track_id) & (C.direction == "S2N") & ((C.t_in - r.giris_ts).abs() < 3600)]
        excl = list(c.transit_id) or None
        sk, ek, vk = knn_profil(ref, r.length_m, r.beam_m, r.draft_m, excl)
        from kaptan.geo import to_xy
        bx, by = to_xy(b["lat"], b["lon"]); so, do = ref.centerline.project([bx], [by])
        cache.append((r.passage_id, r.length_m, real, b, sk, ek, vk, s0, e0, v0))
        extra.append((r.length_m, r.beam_m, r.draft_m, excl, float(so[0]), float(do[0])))
        out = {"passage_id": r.passage_id, "L": r.length_m}
        out["baseline"] = hatalar(baseline(b), real)
        out["knn"] = hatalar(zamanla(sk, ek, vk, s0), real)
        rows.append(out)
        if i % 50 == 0:
            print(i, len(rows), flush=True)
    # hiperparametre ızgarası (knn_bas)
    grid = [(le, lv, vk_) for le in (500, 1500, 3000, 6000) for lv in (1000, 3000, 8000, 20000) for vk_ in (0.0, 0.3, 0.6)]
    hp = []
    for le, lv, vk_ in grid:
        H = []
        for (pid, L, real, b, sk, ek, vk, s0, e0, v0) in cache:
            e2, v2 = kosullu(sk, ek, vk, s0, e0, v0, le, lv, vk_)
            H.append(hatalar(zamanla(sk, e2, v2, s0), real))
        H = np.array(H)
        Bh = np.array([r_["baseline"] for r_ in rows])
        sc = [np.mean(5 * np.maximum(0, 1 - H[:, k] / np.maximum(Bh[:, k], lo))) for k, lo in enumerate((25, 30, 0.2))]
        hp.append({"lambda_e": le, "lambda_v": lv, "v_kalici": vk_, "rota_m": H[:, 0].mean(), "zaman_sn": H[:, 1].mean(),
                   "hiz_kn": H[:, 2].mean(), "puan_rota": sc[0], "puan_zaman": sc[1], "puan_hiz": sc[2],
                   "puan_top": sum(sc)})
    HP = pd.DataFrame(hp).sort_values("puan_top", ascending=False)
    HP.round(3).to_csv(ROOT / "reports/model_eval_hiperparametre.csv", index=False)
    print(HP.head(8).round(2).to_string(index=False))
    best = HP.iloc[0]
    for j, (pid, L, real, b, sk, ek, vk, s0, e0, v0) in enumerate(cache):
        e2, v2 = kosullu(sk, ek, vk, s0, e0, v0, best.lambda_e, best.lambda_v, best.v_kalici)
        rows[j]["knn_bas"] = hatalar(zamanla(sk, e2, v2, s0), real)
    # durum-farkında kNN (komşu seçimi başlangıç durumuna göre) + koşullama
    g2 = []
    for k_ in (15, 25, 40):
        for w_s in (0.25, 1.0, 4.0):
            H = []
            for c_, x_ in zip(cache, extra):
                pid, L, real, b, sk, ek, vk, s0, e0, v0 = c_
                s2, e2_, v2_ = knn_durum(ref, x_[0], x_[1], x_[2], x_[3], x_[4], x_[5], v0, k_, w_s)
                e3, v3 = kosullu(s2, e2_, v2_, s0, e0, v0, best.lambda_e, best.lambda_v, best.v_kalici)
                H.append(hatalar(zamanla(s2, e3, v3, s0), real))
            H = np.array(H); Bh = np.array([r_["baseline"] for r_ in rows])
            sc = [np.mean(5 * np.maximum(0, 1 - H[:, q] / np.maximum(Bh[:, q], lo))) for q, lo in enumerate((25, 30, 0.2))]
            g2.append({"k": k_, "w_durum": w_s, "puan_rota": sc[0], "puan_zaman": sc[1], "puan_hiz": sc[2], "puan_top": sum(sc), "H": H})
            print("knn_durum", k_, w_s, [round(x, 2) for x in sc], round(sum(sc), 2), flush=True)
    G2 = pd.DataFrame(g2).sort_values("puan_top", ascending=False)
    G2.drop(columns="H").round(3).to_csv(ROOT / "reports/model_eval_knn_durum.csv", index=False)
    bestH = G2.iloc[0]["H"]
    for j in range(len(rows)):
        rows[j]["knn_durum"] = tuple(bestH[j])
    R = []
    for r_ in rows:
        for m in ("baseline", "knn", "knn_bas", "knn_durum"):
            R.append({"passage_id": r_["passage_id"], "L": r_["L"], "model": m, "rota_m": r_[m][0],
                      "zaman_sn": r_[m][1], "hiz_kn": r_[m][2]})
    R = pd.DataFrame(R)
    Bm = R[R.model == "baseline"].set_index("passage_id")
    for c_, lo in (("rota_m", 25), ("zaman_sn", 30), ("hiz_kn", 0.2)):
        R["puan_" + c_] = 5 * np.maximum(0, 1 - R[c_] / np.maximum(R.passage_id.map(Bm[c_]), lo))
    R.to_csv(ROOT / "reports/model_eval.csv", index=False)
    S = R.groupby("model")[[c for c in R.columns if c.startswith(("rota", "zaman", "hiz", "puan"))]].mean()
    S.round(3).to_csv(ROOT / "reports/model_eval_ozet.csv"); print(S.round(2).to_string())


if __name__ == "__main__":
    main()
