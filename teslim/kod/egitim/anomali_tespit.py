"""Anomali tespiti (kriter 20): 53 günlük AIS verisinin tamamı + 377 resmi tanker geçişi.

  .venv/bin/python -I scripts/anomali_tespit.py

1) Akış alanı: ≥ 100 m gemilerin 200 m hücrelerdeki baskın rotası öğrenilir (data/model/akis_alani.npz).
2) Kayıt düzeyi: kaptan/anomali.py'deki 8 nedensel dedektör her günün her gemisine uygulanır, olaylara çevrilir.
3) Geçiş düzeyi: resmi kesilmiş geçişlerde 10 özellikle Isolation Forest; en sıra dışı geçişler.

Çıktılar reports/anomali/: olaylar.csv, ozet.csv, esikler.csv, gecis_skorlari.csv ve PNG grafikler.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from kaptan import anomali as A

TR = ROOT / "data/processed/traffic"
HARITA = ROOT / "data/raw/v1_1/veri/statik_harita.geojson"
OUT = ROOT / "reports/anomali"; OUT.mkdir(parents=True, exist_ok=True)
AKIS = ROOT / "data/model/akis_alani.npz"
STATIK = pd.read_parquet(ROOT / "data/processed/vessels_static.parquet")


def boy_haritasi(tarih):
    s = STATIK[STATIK.date == tarih]
    return s.groupby("track_id").length_m.max()


def tip_haritasi(tarih):
    s = STATIK[STATIK.date == tarih]
    return s.groupby("track_id").ship_type.max()


def gun_isle(f):
    tarih = f.stem.replace("ais_", "")
    P, O = A.seritler(HARITA)
    akis = A.AkisAlani.yukle(AKIS)
    d = pd.read_parquet(f)
    x = A.isaretle(d, boy_haritasi(tarih), P, O, akis, tip_haritasi(tarih))
    o = A.olaylar(x)
    if len(o):
        o.insert(0, "tarih", tarih)
    say = {"tarih": tarih, "kayit": len(x), "gemi": x.track_id.nunique(),
           **{k: int(x[k].sum()) for k in A.TURLER}}
    # eşik tablosu için dağılımlar (büyük gemiler, seyir)
    b = x[(x.boy >= 100) & (x.dt >= 5) & (x.dt <= 60)]
    dv = (b.sog - b.groupby("track_id").sog.shift()).abs() / b.dt
    dc = A._aci(b.cog, b.groupby("track_id").cog.shift()) / b.dt
    dag = {"hiz_orani": dv.dropna().values.astype("float32"),
           "donus_orani": dc[(b.sog > 8)].dropna().values.astype("float32"),
           "tur_hiz": x.tur_hiz_kn[(x.dt > 0)].dropna().values.astype("float32")}
    return o, say, dag


def akis_ogren(dosyalar):
    L = []
    for f in dosyalar:
        tarih = f.stem.replace("ais_", "")
        d = pd.read_parquet(f, columns=["track_id", "lat", "lon", "sog", "cog"])
        d = d[(d.track_id.map(boy_haritasi(tarih)) >= 100) & (d.sog > 3) & d.cog.notna()]
        d["tid"] = tarih + "_" + d.track_id.astype(str)
        L.append(d)
    d = pd.concat(L)
    a = A.AkisAlani().ogren(d.lat.values, d.lon.values, d.cog.values, d.tid.values)
    a.kaydet(AKIS)
    print(f"akış alanı: {len(d):,} kayıt, {np.isfinite(a.Y).sum()} tek yönlü hücre")
    return a


# ---------------------------------------------------------------- geçiş düzeyi (Isolation Forest)
OZELLIKLER = ["sure_dk", "ort_hiz", "hiz_std", "min_hiz", "durma_dk", "e_ort", "e_max", "e_std",
              "donus_max", "bosluk_max"]


def gecis_ozellikleri():
    sys.path.insert(0, str(ROOT / "data/raw/v1_1/kod"))
    from bogaz import Eksen
    ek = Eksen(ROOT / "data/raw/v1_1/veri/eksen.csv")
    G = pd.read_csv(ROOT / "data/raw/v1_1/veri/kesilmis_gecisler.csv")
    G = G[G.phase == "gecis"].copy()
    G.loc[G.sog >= 102.2, "sog"] = np.nan          # 102,3 = hız yok
    G.loc[G.cog >= 360, "cog"] = np.nan            # 360 = rota yok
    kat = pd.read_csv(ROOT / "data/raw/v1_1/veri/gecis_katalogu.csv").set_index("passage_id")
    rows = []
    for pid, p in G.groupby("passage_id"):
        p = p.sort_values("ts")
        if len(p) < 20:
            continue
        s, e, _ = ek.s_e(p.lat.values, p.lon.values)
        t = p.ts.values.astype(float); v = p.sog.values
        dt = np.diff(t); dc = A._aci(p.cog.values[1:], p.cog.values[:-1])
        ok = (dt >= 5) & (dt <= 60) & (v[1:] > 4)
        rows.append({"passage_id": pid, "track_id": p.track_id.iloc[0], "sure_dk": (t[-1] - t[0]) / 60,
                     "ort_hiz": np.nanmean(v), "hiz_std": np.nanstd(v), "min_hiz": np.nanmin(v),
                     "durma_dk": float(np.sum(dt[v[1:] < 1])) / 60, "e_ort": np.mean(e),
                     "e_max": np.max(np.abs(e)), "e_std": np.std(e),
                     "donus_max": float(np.nanmax(dc[ok] / dt[ok])) if ok.any() else 0.0,
                     "bosluk_max": float(dt.max()),
                     "boy": kat.length_m.get(pid, np.nan), "su_cekimi": kat.draft_m.get(pid, np.nan),
                     "s": s, "e": e, "v": v})
    return pd.DataFrame(rows)


def isolation_forest(F):
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import RobustScaler
    X = RobustScaler().fit_transform(F[OZELLIKLER].fillna(0).values)
    m = IsolationForest(n_estimators=500, contamination=0.05, random_state=0).fit(X)
    F = F.copy()
    F["skor"] = -m.score_samples(X)          # büyük = daha sıra dışı
    F["anomali"] = m.predict(X) == -1
    # her anomali için en çok sapan özellik (medyandan robust z)
    med = F[OZELLIKLER].median(); iqr = (F[OZELLIKLER].quantile(.75) - F[OZELLIKLER].quantile(.25)).replace(0, 1)
    Z = ((F[OZELLIKLER] - med) / iqr)
    F["neden"] = Z.abs().idxmax(axis=1) + " (" + Z.abs().max(axis=1).round(1).astype(str) + " IQR)"
    return F


# ---------------------------------------------------------------- grafikler
RENK = {  # sabit kategorik sıra (dataviz varsayılan paleti, açık zemin)
    "ters_yon": "#257de0", "kanalda_durma": "#f47230", "ais_karartma": "#00b894",
    "konum_sicramasi": "#f2a600", "hiz_tutarsizligi": "#ee7fac", "ani_donus": "#008a17",
    "ani_hiz_degisimi": "#6a4ce2", "pruva_rota_farki": "#ec4647"}
METIN, METIN2, IZGARA = "#191919", "#666666", "#e6e6e6"


def _stil(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#bbbbbb")
    ax.tick_params(colors=METIN2, labelsize=9)
    ax.grid(color=IZGARA, lw=0.6); ax.set_axisbelow(True)


def kara_ciz(ax):
    import json
    import shapely
    g = json.loads(HARITA.read_text())
    for f in g["features"]:
        p = f["properties"]
        if p["nesne"] in ("LNDARE", "TSSLPT") and f["geometry"]["type"] == "Polygon":
            geo = shapely.geometry.shape(f["geometry"])
            x, y = geo.exterior.xy
            if p["nesne"] == "LNDARE":
                ax.fill(x, y, color="#ece9e2", lw=0)
            else:
                ax.fill(x, y, color="#dfeaf7", lw=0)


def grafikler(O, S, F):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": METIN})

    # 1) harita: olaylar türe göre
    fig, ax = plt.subplots(figsize=(8.5, 10), dpi=150)
    ax.set_facecolor("#ffffff"); kara_ciz(ax)
    sira = O.tur.value_counts().index.tolist()
    for tur in sira:
        x = O[O.tur == tur]
        ax.scatter(x.lon, x.lat, s=9, color=RENK[tur], alpha=.75, lw=0.4, edgecolor="white",
                   label=f"{A.TURLER[tur][0]} ({len(x):,})".replace(",", "."), zorder=3)
    ax.set_xlim(28.96, 29.20); ax.set_ylim(40.98, 41.26); ax.set_aspect(1 / np.cos(np.radians(41.1)))
    ax.set_title("53 günde tespit edilen AIS anomalileri (olay başına bir nokta)", fontsize=12, loc="left")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=.95, edgecolor="#dddddd")
    _stil(ax); ax.grid(False)
    fig.tight_layout(); fig.savefig(OUT / "anomali_harita.png"); plt.close(fig)

    # 2) tür sayıları (yatay çubuk) — veri / davranış
    c = O.groupby("tur").size().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    y = np.arange(len(c))
    ax.barh(y, c.values, color=[RENK[t] for t in c.index], height=.6)
    for i, (t, n) in enumerate(c.items()):
        ax.text(n, i, f"  {n:,}".replace(",", "."), va="center", fontsize=9, color=METIN)
    ax.set_yticks(y, [f"{A.TURLER[t][0]}  ·  {'veri' if A.TURLER[t][1]=='veri' else 'davranış'}" for t in c.index])
    ax.set_xlabel("olay sayısı (53 gün)", color=METIN2)
    ax.set_title("Anomali türleri", loc="left", fontsize=12)
    _stil(ax); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "anomali_turler.png"); plt.close(fig)

    # 3) günlük seyir (toplam olay / gün) — küçük çoklu yerine tek seri
    g = O.groupby("tarih").size().reindex(S.tarih, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    ax.plot(pd.to_datetime(g.index), g.values, color="#257de0", lw=2)
    ax.set_ylabel("olay / gün", color=METIN2)
    ax.set_title("Günlük anomali sayısı", loc="left", fontsize=12)
    _stil(ax); fig.tight_layout(); fig.savefig(OUT / "anomali_gunluk.png"); plt.close(fig)

    # 4) Isolation Forest: geçişler e(s), anomali olanlar vurgulu
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    top = F.sort_values("skor", ascending=False).head(5)
    for _, r in F[~F.passage_id.isin(top.passage_id)].iterrows():
        axs[0].plot(r.s / 1000, r.e, color="#cfcfcf", lw=.5, zorder=1)
        axs[1].plot(r.s / 1000, r.v, color="#cfcfcf", lw=.5, zorder=1)
    kat = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for (_, r), col in zip(top.iterrows(), kat):
        lab = f"{r.passage_id}  skor {r.skor:.2f}"
        axs[0].plot(r.s / 1000, r.e, color=col, lw=2, label=lab, zorder=3)
        axs[1].plot(r.s / 1000, r.v, color=col, lw=2, zorder=3)
    axs[0].set_ylabel("yanal sapma e (m, sağ +)", color=METIN2); axs[1].set_ylabel("hız (kn)", color=METIN2)
    vmax = np.nanmax(np.concatenate(top.v.values))
    if vmax > 25:
        axs[1].set_ylim(0, 25)
        axs[1].annotate(f"↑ AIS {vmax:.0f} kn'ye kadar hız bildirdi (sensör hatası)", xy=(0.02, 0.96),
                        xycoords="axes fraction", fontsize=8.5, color=METIN2, va="top")
    for a in axs:
        a.set_xlabel("eksen boyunca s (km)", color=METIN2); _stil(a)
    axs[0].legend(fontsize=8, frameon=False, loc="upper left")
    axs[0].set_title("Isolation Forest: en sıra dışı 5 tanker geçişi (gri: diğer 372)", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "gecis_anomalileri.png"); plt.close(fig)


def main():
    dosyalar = sorted(TR.glob("ais_*.parquet"))
    akis_ogren(dosyalar)
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(gun_isle, dosyalar))
    O = pd.concat([r[0] for r in res if len(r[0])], ignore_index=True)
    S = pd.DataFrame([r[1] for r in res])
    st = STATIK.drop_duplicates(["date", "track_id"]).set_index(["date", "track_id"])
    key = list(zip(O.tarih, O.track_id))
    O["ship_type"] = st.ship_type.reindex(key).values
    O["ais_class"] = st.ais_class.reindex(key).values
    O["bas_utc"] = pd.to_datetime(O.bas_ts, unit="s")
    O["ad"] = O.tur.map(lambda t: A.TURLER[t][0]); O["grup"] = O.tur.map(lambda t: A.TURLER[t][1])
    O.to_csv(OUT / "olaylar.csv", index=False)
    S.to_csv(OUT / "gunluk.csv", index=False)

    oz = (O.groupby(["grup", "tur", "ad"])
            .agg(olay=("tur", "size"), gemi=("track_id", "nunique"), medyan_boy_m=("boy", "median"),
                 medyan_sure_sn=("sure_sn", "median"))
            .reset_index().sort_values("olay", ascending=False))
    toplam_kayit = int(S.kayit.sum())
    oz["isaretli_kayit"] = oz.tur.map(S[list(A.TURLER)].sum())
    oz["kayit_orani_binde"] = (1000 * oz.isaretli_kayit / toplam_kayit).round(3)
    oz.to_csv(OUT / "ozet.csv", index=False)
    print(f"toplam {toplam_kayit:,} kayıt, {len(O):,} olay"); print(oz.to_string(index=False))

    dag = {k: np.concatenate([r[2][k] for r in res]) for k in res[0][2]}
    E = A.ESIK
    esik = pd.DataFrame([
        ("hız değişim oranı (kn/sn), ≥100 m", E["hiz_orani"], *np.percentile(dag["hiz_orani"], [99, 99.9]),
         float((dag["hiz_orani"] > E["hiz_orani"]).mean())),
        ("rota değişim oranı (°/sn), ≥100 m, >8 kn", E["donus_orani"],
         *np.percentile(dag["donus_orani"], [99, 99.9]), float((dag["donus_orani"] > E["donus_orani"]).mean())),
        ("konumdan hız (kn), tüm kayıtlar", E["sicrama_kn"], *np.percentile(dag["tur_hiz"], [99, 99.9]),
         float((dag["tur_hiz"] > E["sicrama_kn"]).mean())),
    ], columns=["ölçü", "eşik", "p99", "p99.9", "eşik_üstü_oran"])
    esik.to_csv(OUT / "esikler.csv", index=False); print(esik.to_string(index=False))

    F = isolation_forest(gecis_ozellikleri())
    F.drop(columns=["s", "e", "v"]).sort_values("skor", ascending=False).to_csv(OUT / "gecis_skorlari.csv",
                                                                                index=False)
    print(F.sort_values("skor", ascending=False)[["passage_id", "boy", "skor", "neden"] + OZELLIKLER]
          .head(8).round(1).to_string(index=False))
    grafikler(O, S, F)


if __name__ == "__main__":
    main()
