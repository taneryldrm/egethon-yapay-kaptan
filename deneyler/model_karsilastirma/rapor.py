"""Metrik tablosu, model seçimi ve acik_03 s/e grafiği.

  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/rapor.py

Tahmini puan (kriter 1-3, her biri 0-5): 5 * max(0, 1 - hata / örnek_kaptan_hatası) — scripts/model_eval.py ile
aynı formül, alt sınırlar 25 m / 30 sn / 0,2 kn; geçersiz koşu (çıkış yok, karaya oturma, <50 m, fizik ihlali) 0 puan.
Seçim ölçüsü: 'dogrulama' grubunda ortalama tahmini puan (eşitlikte geçerli koşu oranı).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import ortak as O

ANA = ["mlp", "gru", "cnn", "catboost"]
EK = ["ridge", "rf"]


def tek_adim_tablosu():
    M = pd.read_parquet(O.VERI / "ornek_meta.parquet")
    Y = np.load(O.VERI / "ornekler.npz")["Y"]
    sat = []
    p = M[["grup"]].copy()
    p["rota_hata_der"] = np.abs(O.wrap(O.wrap(M.rota_simdi - M.eksen_yon) - Y[:, 0]))
    p["hiz_hata_kn"] = np.abs(M.hiz_simdi - Y[:, 1])
    for g, d in p.groupby("grup"):
        sat.append({"model": "sabit_tut (rota/hız aynen)", "grup": g, **d[["rota_hata_der", "hiz_hata_kn"]].mean().to_dict()})
    for f in sorted(p_ for p_ in O.SONUC.glob("tek_adim_*.csv") if p_.stem != "tek_adim_ozet"):
        d = pd.read_csv(f)
        for g, x in d.groupby("grup"):
            sat.append({"model": f.stem[9:], "grup": g, **x[["rota_hata_der", "hiz_hata_kn"]].mean().to_dict()})
    T = pd.DataFrame(sat)
    T = T.pivot(index="model", columns="grup", values=["rota_hata_der", "hiz_hata_kn"]).round(3)
    T.columns = [f"{a}_{b}" for a, b in T.columns]
    return T


def puanla(R):
    B = R[R.kaptan == "ornek"].set_index("senaryo")
    for c, lo in (("yol_hatasi_m", 25), ("zaman_hatasi_sn", 30), ("hiz_hatasi_kn", 0.2)):
        R["puan_" + c.split("_")[0]] = 5 * np.maximum(0, 1 - R[c] / np.maximum(R.senaryo.map(B[c]), lo))
    R["puan_top"] = R[["puan_yol", "puan_zaman", "puan_hiz"]].sum(axis=1) * R.gecerli.astype(float)
    return R


def ozet(R):
    return R.groupby(["kaptan", "grup"]).agg(
        senaryo=("senaryo", "size"), gecerli=("gecerli", "sum"), cikis=("cikis", "sum"),
        karaya_oturma=("karaya_oturma_adim", "sum"), fizik_ihlal=("fizik_ihlal_adim", "sum"),
        carpisma_50m=("carpisma_adim_50m", "sum"), min_mesafe_m=("min_mesafe_m", "min"),
        yanal_sapma_m=("yol_hatasi_m", "mean"), zaman_hatasi_sn=("zaman_hatasi_sn", "mean"),
        varis_farki_abs_sn=("varis_farki_sn", lambda x: np.nanmean(np.abs(x))), hiz_hatasi_kn=("hiz_hatasi_kn", "mean"),
        koruma_mudahale=("koruma_mudahale", "sum"), karar_adim=("karar_adim", "sum"),
        puan_top=("puan_top", "mean")).assign(koruma_orani=lambda d: d.koruma_mudahale / d.karar_adim).round(3)


def grafik(kaptanlar, cikti):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = O.senaryo_oku(O.TESLIM / "acik" / "acik_03.json")
    g = pd.DataFrame(s["gercek_iz"]); g = g[g.lat.abs() <= 90]
    fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    S, E, _ = O.EKSEN.s_e(g.lat.values, g.lon.values)
    ax[0].plot(S / 1000, E, color="black", lw=2.2, label="gerçek iz")
    ax[1].plot(S / 1000, g.sog, color="black", lw=2.2, label="gerçek iz")
    renk = {"knn": "#1f77b4", "ornek": "#7f7f7f", "mlp": "#ff7f0e", "gru": "#2ca02c", "cnn": "#d62728",
            "catboost": "#9467bd", "ridge": "#8c564b", "rf": "#e377c2"}
    ad = {"knn": "kNN profil + güvenlik", "ornek": "örnek kaptan"}
    for k in kaptanlar:
        f = O.SONUC / "kosular" / k / "acik_03" / "iz_acik_03.csv"
        if not f.exists():
            continue
        iz = pd.read_csv(f)
        s_, e_, _ = O.EKSEN.s_e(iz.lat.values, iz.lon.values)
        st = dict(color=renk.get(k, None), lw=1.3, ls="--" if k in ("knn", "ornek") else "-")
        ax[0].plot(s_ / 1000, e_, label=ad.get(k, k), **st); ax[1].plot(s_ / 1000, iz.sog, label=ad.get(k, k), **st)
    ax[0].set_ylabel("e: eksene yanal uzaklık (m, + sancak)"); ax[1].set_ylabel("hız (kn)")
    ax[1].set_xlabel("s: eksen boyunca ilerleme (km)")
    ax[0].axhline(0, color="#bbb", lw=0.8); ax[0].legend(ncol=4, fontsize=9); ax[0].grid(alpha=0.3); ax[1].grid(alpha=0.3)
    ax[0].set_title("acik_03 (275 m tanker) — gerçek iz, kNN, örnek kaptan ve yeni modeller (kapalı döngü, 30 sn)")
    fig.tight_layout(); fig.savefig(cikti, dpi=130); plt.close(fig)


def main():
    T1 = tek_adim_tablosu()
    T1.to_csv(O.SONUC / "tek_adim_ozet.csv")
    R = puanla(pd.read_csv(O.SONUC / "kapali_dongu.csv"))
    R.to_csv(O.SONUC / "kapali_dongu_puanli.csv", index=False)
    Z = ozet(R)
    Z.to_csv(O.SONUC / "kapali_dongu_ozet.csv")
    dg = Z.xs("dogrulama", level="grup")
    aday = dg.loc[[k for k in dg.index if k in ANA + EK]]
    sec = aday.sort_values(["puan_top", "gecerli"], ascending=False).index[0]
    secim = {"secilen_model": sec, "olcu": "dogrulama grubunda ortalama tahmini puan (kriter 1-3, /15)",
             "dogrulama_puanlari": aday.puan_top.to_dict(), "dogrulama_gecerli": aday.gecerli.to_dict()}
    (O.SONUC / "secim.json").write_text(json.dumps(secim, ensure_ascii=False, indent=1))
    grafik(["ornek", "knn"] + [k for k in ANA + EK if (O.SONUC / "kosular" / k).exists()], O.SONUC / "acik_03_se.png")
    pd.set_option("display.width", 250)
    print(T1.to_string()); print(Z.to_string()); print(secim)


if __name__ == "__main__":
    main()
