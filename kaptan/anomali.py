"""AIS anomali tespiti (kural tabanlı, nedensel).

Her kayıt yalnızca aynı geminin KENDİSİNDEN ÖNCEKİ kayıtlarıyla değerlendirilir; bu yüzden aynı kod
hem 53 günlük toplu analizde hem de simülasyonda canlı (T anına kadar gelen kayıtlarla) çalışır.

İki grup, sekiz tür:
  Veri / sensör hataları
    konum_sicramasi   iki kayıt arasındaki mesafe > 50 kn hız gerektiriyor (ışınlanma)
    hiz_tutarsizligi  konumdan çıkan hız ile bildirilen SOG arasında > 8 kn ve > 150 m fark
    ais_karartma      ≥ 50 m gemi boğaz içinde seyirdeyken (SOG > 3 kn) 10 dakikadan uzun sessizlik
    pruva_rota_farki  seyirde (SOG > 6 kn) pruva ile COG arasında > 45° fark, art arda 2 kayıt
  Davranış
    ters_yon          trafik şeridinde, büyük gemilerden öğrenilen akış yönüne > 135° ters seyir
                      (≥ 50 m, SOG > 3 kn, en az 60 sn kesintisiz). Yön, 53 günde ≥ 100 m gemilerin 200 m'lik
                      hücrelerdeki baskın rotasıdır (akış alanı); yalnızca akışı tek yönlü hücrelerde aranır.
    kanalda_durma     ≥ 50 m gemi trafik şeridinde 10 dakikadan uzun süre SOG < 0,5 kn
  (Görevli gemiler — tip 30–35 ve 50–59 — ters yön ve durmadan muaftır.)
    ani_hiz_degisimi  ≥ 100 m gemide > 0,1 kn/sn hız değişimi (büyük gemi fiziksel olarak yapamaz)
    ani_donus         ≥ 100 m gemide 8 kn üstünde > 1,5 °/sn rota değişimi

Eşikler fiziksel sınırlara göre seçildi; veri dağılımındaki karşılıkları reports/anomali/esikler.csv'de.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

KN = 1852.0 / 3600.0
R = 6371008.8
BOGAZ = (41.00, 41.23)  # güney ve kuzey kapı enlemleri (karartma için "boğaz içi")

TURLER = {
    "konum_sicramasi": ("Konum sıçraması", "veri"),
    "hiz_tutarsizligi": ("Hız tutarsızlığı", "veri"),
    "ais_karartma": ("AIS karartma", "veri"),
    "pruva_rota_farki": ("Pruva–rota farkı", "veri"),
    "ters_yon": ("Ters yön (TSS)", "davranis"),
    "kanalda_durma": ("Şeritte durma", "davranis"),
    "ani_hiz_degisimi": ("Ani hız değişimi", "davranis"),
    "ani_donus": ("Ani dönüş", "davranis"),
}

ESIK = dict(sicrama_kn=50.0, sicrama_m=500.0, tutarsiz_kn=8.0, karartma_sn=600.0, karartma_sog=3.0,
            pruva_sog=6.0, pruva_derece=45.0, ters_derece=135.0, ters_sn=60.0, ters_sog=3.0, durma_sog=0.5,
            durma_sn=600.0, durma_boy=50.0, buyuk_boy=100.0, hiz_orani=0.1, hiz_fark=3.0,
            donus_orani=1.5, donus_fark=20.0, donus_sog=8.0)


def seritler(geojson_yolu):
    """Trafik ayırım şeritleri (TSSLPT) ve yönleri."""
    g = json.loads(Path(geojson_yolu).read_text())
    P, O = [], []
    for f in g["features"]:
        p = f["properties"]
        if p.get("nesne") == "TSSLPT" and p.get("ORIENT") is not None:
            P.append(shapely.geometry.shape(f["geometry"])); O.append(float(p["ORIENT"]))
    for p in P:
        shapely.prepare(p)
    return P, np.array(O)


def _aci(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def serit_farki(lat, lon, P, O):
    """Her nokta x her şerit: nokta şeritteyse şeridin resmi yönü (ORIENT), değilse NaN."""
    n = len(lat); D = np.full((len(P), n), np.nan)
    for i, (p, o) in enumerate(zip(P, O)):
        b = p.bounds
        m = (lon >= b[0]) & (lon <= b[2]) & (lat >= b[1]) & (lat <= b[3])
        if m.any():
            idx = np.flatnonzero(m)
            ic = shapely.contains_xy(p, lon[idx], lat[idx])
            D[i, idx[ic]] = o
    return D


def _surekli(kosul, ts, yeni):
    """Koşulun kesintisiz sağlandığı ardışık kayıt bloğunun başından bu kayda kadar geçen süre (sn)."""
    blok = np.cumsum(~kosul | yeni)
    bas = pd.Series(np.where(kosul, ts, np.nan)).groupby(blok).transform("min").values
    return np.where(kosul, ts - bas, -1.0)


def isaretle(df, statik, P, O, akis=None, tip=None):
    """df: tek ya da çok gemi kayıtları (track_id, ts, lat, lon, sog, cog, heading), statik: track_id -> boy.
    Sonuç: aynı satırlar + her tür için bool sütun ve türetilen alanlar. Yalnızca geçmiş kayıtlar kullanılır."""
    E = ESIK
    d = df.sort_values(["track_id", "ts"], kind="stable").reset_index(drop=True)
    boy = d.track_id.map(statik).astype(float).values
    # görevli gemiler (balıkçı/römorkör/tarama/dalış/askerî 30–35, kılavuz/SAR/römorkör/kolluk 50–59)
    # şerit kurallarından muaf çalışır: ters yön ve durma onlarda anomali sayılmaz
    st = d.track_id.map(tip).astype(float).values if tip is not None else np.full(len(d), np.nan)
    gorevli = ((st >= 30) & (st <= 35)) | ((st >= 50) & (st <= 59))
    yeni = np.r_[True, d.track_id.values[1:] != d.track_id.values[:-1]]
    lat, lon, ts = d.lat.values, d.lon.values, d.ts.values.astype(float)
    sog, cog, hdg = d.sog.values, d.cog.values, d.heading.values

    def onceki(x):
        y = np.r_[np.nan, x[:-1]]; y[yeni] = np.nan; return y

    plat, plon, pts, psog, pcog = onceki(lat), onceki(lon), onceki(ts), onceki(sog), onceki(cog)
    dt = ts - pts
    dx = np.radians(lon - plon) * R * np.cos(np.radians(lat)); dy = np.radians(lat - plat) * R
    mesafe = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        tur_hiz = mesafe / dt / KN
        ort_sog = np.nanmean(np.c_[sog, psog], axis=1) if len(sog) else sog

    out = {}
    out["konum_sicramasi"] = (dt > 0) & (tur_hiz > E["sicrama_kn"]) & (mesafe > E["sicrama_m"])
    # zaman damgası titreşimini elemek için konum hatası da en az 150 m olmalı
    out["hiz_tutarsizligi"] = ((dt >= 5) & (dt <= 120) & ~out["konum_sicramasi"]
                               & (np.abs(tur_hiz - ort_sog) > E["tutarsiz_kn"])
                               & (np.abs(mesafe - ort_sog * KN * dt) > 150.0))
    ic = (lat >= BOGAZ[0]) & (lat <= BOGAZ[1]) & (plat >= BOGAZ[0]) & (plat <= BOGAZ[1])
    out["ais_karartma"] = ic & (dt > E["karartma_sn"]) & (psog > E["karartma_sog"]) & (boy >= E["durma_boy"])

    seritte = np.zeros(len(d), bool)
    if len(P):
        seritte = np.isfinite(serit_farki(lat, lon, P, O)).any(axis=0)
    pr = (sog > E["pruva_sog"]) & (_aci(hdg, cog) > E["pruva_derece"])
    out["pruva_rota_farki"] = pr & onceki(pr.astype(float)).astype(bool) & (dt <= 120)

    fark = np.full(len(d), np.nan)
    if akis is not None:
        yon, ok = akis.yon(lat, lon)
        fark = np.where(ok & seritte, _aci(yon, cog), np.nan)
    with np.errstate(invalid="ignore"):
        ters = (fark > E["ters_derece"]) & (sog > E["ters_sog"]) & (boy >= E["durma_boy"]) & ~gorevli
    out["ters_yon"] = ters & (_surekli(ters, ts, yeni) >= E["ters_sn"])

    # durma: SOG < 0,5 kn olan ardışık kayıt bloğunun başından beri geçen süre
    dur = seritte & (sog < E["durma_sog"]) & (boy >= E["durma_boy"]) & ~gorevli
    out["kanalda_durma"] = dur & (_surekli(dur, ts, yeni) >= E["durma_sn"])

    buyuk = boy >= E["buyuk_boy"]
    kisa = (dt >= 5) & (dt <= 60)
    with np.errstate(invalid="ignore", divide="ignore"):
        dv = np.abs(sog - psog); dc = _aci(cog, pcog)
        out["ani_hiz_degisimi"] = buyuk & kisa & (dv > E["hiz_fark"]) & (dv / dt > E["hiz_orani"])
        out["ani_donus"] = (buyuk & kisa & (sog > E["donus_sog"]) & (psog > E["donus_sog"])
                            & (dc > E["donus_fark"]) & (dc / dt > E["donus_orani"]))
    for k, v in out.items():
        d[k] = np.asarray(v, bool)
    d["dt"] = dt; d["tur_hiz_kn"] = tur_hiz; d["serit_fark"] = fark; d["boy"] = boy
    return d


def olaylar(d, birlestir_sn=300.0):
    """İşaretli kayıtları olaylara çevirir: aynı gemi ve türde 5 dakikadan yakın kayıtlar tek olay."""
    rows = []
    for tur in TURLER:
        x = d[d[tur]]
        if x.empty:
            continue
        x = x.sort_values(["track_id", "ts"])
        yeni = (x.track_id.diff() != 0) | (x.ts.diff() > birlestir_sn)
        x = x.assign(olay=np.cumsum(yeni.values))
        g = x.groupby("olay")
        r = g.agg(track_id=("track_id", "first"), bas_ts=("ts", "first"), bit_ts=("ts", "last"),
                  kayit=("ts", "size"), lat=("lat", "first"), lon=("lon", "first"),
                  sog=("sog", "median"), boy=("boy", "first"), tur_hiz_kn=("tur_hiz_kn", "max"),
                  dt_max=("dt", "max"), serit_fark=("serit_fark", "median"))
        r["tur"] = tur
        rows.append(r)
    if not rows:
        return pd.DataFrame()
    o = pd.concat(rows, ignore_index=True)
    o["sure_sn"] = o.bit_ts - o.bas_ts
    return o


class AkisAlani:
    """Öğrenilmiş trafik akış alanı: 200 m'lik hücrelerde büyük gemilerin baskın rotası."""
    LAT0, LON0 = 41.10, 29.05

    def __init__(self, hucre=200.0, yon=None, R_=None, n=None, ix0=0, iy0=0):
        self.h = hucre; self.Y = yon; self.Rb = R_; self.N = n; self.ix0 = ix0; self.iy0 = iy0

    def _xy(self, lat, lon):
        x = np.radians(np.asarray(lon) - self.LON0) * R * np.cos(np.radians(self.LAT0))
        y = np.radians(np.asarray(lat) - self.LAT0) * R
        return np.floor(x / self.h).astype(int), np.floor(y / self.h).astype(int)

    def ogren(self, lat, lon, cog, tid, min_kayit=40, min_gemi=8, min_R=0.9):
        ix, iy = self._xy(lat, lon)
        self.ix0, self.iy0 = ix.min(), iy.min()
        W, H = ix.max() - self.ix0 + 1, iy.max() - self.iy0 + 1
        k = (iy - self.iy0) * W + (ix - self.ix0)
        c, s_ = np.cos(np.radians(cog)), np.sin(np.radians(cog))
        C = np.bincount(k, c, W * H); S = np.bincount(k, s_, W * H); N = np.bincount(k, minlength=W * H)
        gem = pd.DataFrame({"k": k, "t": tid}).drop_duplicates().k.value_counts()
        G = np.zeros(W * H); G[gem.index.values] = gem.values
        with np.errstate(invalid="ignore", divide="ignore"):
            Rb = np.hypot(C, S) / N
        Y = np.degrees(np.arctan2(S, C)) % 360
        self.Y = np.where((N >= min_kayit) & (G >= min_gemi) & (Rb >= min_R), Y, np.nan).reshape(H, W)
        self.Rb = Rb.reshape(H, W); self.N = N.reshape(H, W)
        return self

    def yon(self, lat, lon):
        ix, iy = self._xy(lat, lon); ix = ix - self.ix0; iy = iy - self.iy0
        H, W = self.Y.shape
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        y = np.full(len(ix), np.nan); y[ok] = self.Y[iy[ok], ix[ok]]
        return y, np.isfinite(y)

    def kaydet(self, yol):
        np.savez_compressed(yol, Y=self.Y, R=self.Rb, N=self.N, meta=np.array([self.h, self.ix0, self.iy0]))

    @classmethod
    def yukle(cls, yol):
        z = np.load(yol); h, ix0, iy0 = z["meta"]
        return cls(float(h), z["Y"], z["R"], z["N"], int(ix0), int(iy0))
