"""Model karşılaştırma deneyi — ortak kod (eğitim verisi ve koşu AYNI özellik fonksiyonlarını kullanır).

Teslim kodunu (teslim/kod) yalnızca içe aktarır, değiştirmez.

Zaman ızgarası: karar anı T, geçmiş noktaları T-300, T-270, ..., T (11 nokta, 30 sn).
Her geçmiş noktası t_i için:
  - kendi gemi: ts <= t_i olan son kendi kaydı, kendi rota/hızıyla t_i'ye taşınır (ileri bakış yok)
  - trafik   : ts <= t_i ve ts >= t_i-180 olan her geminin son kaydı (resmi tanım), t_i'ye taşınır
Hedef (yalnızca eğitimde): gerçek iz T ve T+30'da (ara değer) -> o 30 sn'nin rotası ve hızı.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
PROJE = KOK.parents[1]
TESLIM = PROJE / "teslim"
sys.path[:0] = [str(TESLIM / "kod")]
import calistir as TK  # noqa: E402  (teslim koşucusu: sinirla, cpa_satirlari, son_kayitlar, Kaptan)
import koruma  # noqa: E402
from bogaz import _GEOD, ilerlet  # noqa: E402

EKSEN, HARITA = TK.EKSEN, TK.HARITA
V11 = PROJE / "data" / "raw" / "v1_1"
VERI, MODELLER, SONUC, SENARYO = KOK / "veri", KOK / "modeller", KOK / "sonuclar", KOK / "senaryolar"
KNOT, NM, R_DUNYA = 1852.0 / 3600.0, 1852.0, 6371008.8
DT, N_GECMIS, YAS_MAX = 30.0, 11, 180.0
GECERSIZ_SOG, GECERSIZ_COG = 102.2, 360.0
ACIK = {"acik_01": 12781, "acik_02": 16192, "acik_03": 3832}

KENDI_KOLON = ["s_10km", "e_100m", "rota_eksen_farki_10der", "hiz_10kn", "kendi_kayit_eksik"]
_K = []
for i in range(3):
    _K += [f"yakin{i+1}_{a}" for a in ("ileri_km", "sancak_km", "goreli_vileri_10kn", "goreli_vsancak_10kn",
                                        "cpa_km", "tcpa_10dk", "boy_100m", "var")]
TRAFIK_KOLON = (["n_1nm_log", "n_2nm_log"] + _K +
                ["risk_min_cpa_km", "risk_tcpa_10dk", "risk_n_cpa300", "risk_var",
                 "onde_mesafe_km", "onde_goreli_v_10kn", "onde_var"])
SABIT_KOLON = ["boy_100m", "en_10m", "su_cekimi_10m"]
PROFIL_KOLON = ["knn_e_fark_0m", "knn_e_fark_500m", "knn_e_fark_1000m", "knn_e_fark_2000m",
                "knn_hiz_0m_10kn", "knn_hiz_1000m_10kn"]
HEDEF_KOLON = ["rota_eksen_farki_der", "hiz_kn"]


def wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def kolonlar(trafik=True):
    adim = KENDI_KOLON + (TRAFIK_KOLON if trafik else [])
    return adim, SABIT_KOLON + PROFIL_KOLON


def duz_kolonlar(trafik=True):
    adim, sabit = kolonlar(trafik)
    return [f"{c}@T-{30 * (N_GECMIS - 1 - i)}s" for i in range(N_GECMIS) for c in adim] + sabit


# ------------------------------------------------------------------ kendi gemi
def kendi_noktalar(rec, zamanlar):
    """rec: ts'ye göre sıralı kendi kayıtları (ts, lat, lon, cog, sog). Her zaman için ts <= t olan son kayıt
    kendi rota/hızıyla t'ye taşınır. Dönüş: lat, lon, kayit_cog, kayit_sog, eksik(bool)."""
    ts = rec["ts"]; z = np.asarray(zamanlar, float)
    i = np.searchsorted(ts, z, side="right") - 1
    eksik = i < 0
    j = np.clip(i, 0, None)
    yas = np.where(eksik, 0.0, z - ts[j])
    cog, sog = rec["cog"][j], rec["sog"][j]
    ok = np.isfinite(cog) & np.isfinite(sog) & (sog < GECERSIZ_SOG) & (cog < GECERSIZ_COG)
    lat, lon = ilerlet(rec["lat"][j], rec["lon"][j], np.where(ok, cog, 0.0), np.where(ok, sog, 0.0), yas)
    return (np.asarray(lat, float), np.asarray(lon, float), np.where(ok, cog, np.nan), np.where(ok, sog, np.nan),
            eksik | (yas > 120.0))


def kendi_hareket(lat, lon, cog0, sog0):
    """Izgara noktaları arası rota/hız: ilk nokta kayıt değeri, sonrakiler bir önceki noktadan türetilir
    (simülasyonda iz adımları tam bu tanımla üretilir)."""
    az, _, d = _GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    az, d = np.asarray(az) % 360, np.asarray(d)
    rota = np.r_[cog0, az]; hiz = np.r_[sog0, d / DT / KNOT]
    for k in range(1, len(rota)):           # duran gemide yön anlamsız: öncekini koru
        if d[k - 1] < 1.0 and np.isfinite(rota[k - 1]):
            rota[k] = rota[k - 1]
    if not np.isfinite(rota[0]) and len(rota) > 1:
        rota[0] = rota[1]
    if not np.isfinite(hiz[0]) and len(hiz) > 1:
        hiz[0] = hiz[1]
    return rota, hiz


def kendi_ozellik(s, e, yon, rota, hiz, eksik):
    f = np.c_[s / 10000.0, e / 100.0, wrap(rota - yon) / 10.0, hiz / 10.0, eksik.astype(float)]
    f[eksik, :4] = 0.0
    return np.nan_to_num(f)


# ------------------------------------------------------------------ trafik
class TrafikDizi:
    """ts'ye göre (kararlı) sıralı trafik kayıtları; yalnızca numpy dizileri."""

    def __init__(self, df):
        df = df.sort_values("ts", kind="mergesort")
        self.ts = df["ts"].to_numpy(float); self.id = df["track_id"].to_numpy(np.int64)
        self.lat = df["lat"].to_numpy(float); self.lon = df["lon"].to_numpy(float)
        self.sog = pd.to_numeric(df["sog"], errors="coerce").to_numpy(float)
        self.cog = pd.to_numeric(df["cog"], errors="coerce").to_numpy(float)
        L = pd.to_numeric(df["length_m"], errors="coerce").to_numpy(float)
        st = pd.to_numeric(df["ship_type"], errors="coerce").to_numpy(float)
        tuccar = (st >= 60) & (st < 90)
        self.L = np.where(L > 0, L, np.where(tuccar, 100.0, 30.0))

    def kes(self, T):
        """Yalnızca ts <= T kayıtları (yeni nesne, dizi görünümü)."""
        b = int(np.searchsorted(self.ts, T, side="right"))
        o = object.__new__(TrafikDizi)
        for k in ("ts", "id", "lat", "lon", "sog", "cog", "L"):
            setattr(o, k, getattr(self, k)[:b])
        return o


def trafik_ozellik(tr, t, olat, olon, orota, ohiz):
    """t anındaki trafik özeti (33 sayı). Yalnızca tr.ts <= t kayıtları kullanılır."""
    out = np.zeros(len(TRAFIK_KOLON))
    out[TRAFIK_KOLON.index("risk_min_cpa_km")] = 2 * NM / 1000
    out[TRAFIK_KOLON.index("onde_mesafe_km")] = 2 * NM / 1000
    if not (np.isfinite(olat) and np.isfinite(orota) and np.isfinite(ohiz)):
        return out
    a = int(np.searchsorted(tr.ts, t - YAS_MAX, side="left")); b = int(np.searchsorted(tr.ts, t, side="right"))
    if b <= a:
        return out
    ids = tr.id[a:b][::-1]
    _, ilk = np.unique(ids, return_index=True)
    k = a + (b - a - 1 - ilk)                                # her geminin son kaydı (aynı ts'de sonraki)
    k = k[np.isfinite(tr.sog[k]) & np.isfinite(tr.cog[k]) & (tr.sog[k] < GECERSIZ_SOG) & (tr.cog[k] < GECERSIZ_COG)]
    if not len(k):
        return out
    la, lo = ilerlet(tr.lat[k], tr.lon[k], tr.cog[k], tr.sog[k], t - tr.ts[k])
    dx = np.radians(np.asarray(lo, float) - olon) * R_DUNYA * np.cos(np.radians(olat))
    dy = np.radians(np.asarray(la, float) - olat) * R_DUNYA
    r = np.hypot(dx, dy)
    c, tc = math.radians(orota), np.radians(tr.cog[k])
    vx = tr.sog[k] * KNOT * np.sin(tc) - ohiz * KNOT * math.sin(c)
    vy = tr.sog[k] * KNOT * np.cos(tc) - ohiz * KNOT * math.cos(c)
    v2 = vx * vx + vy * vy
    tcpa = np.where(v2 > 1e-9, -(dx * vx + dy * vy) / np.maximum(v2, 1e-9), 0.0)
    tp = np.maximum(tcpa, 0.0)
    cpa = np.hypot(dx + vx * tp, dy + vy * tp)
    ileri = dx * math.sin(c) + dy * math.cos(c); sancak = dx * math.cos(c) - dy * math.sin(c)
    vi = (vx * math.sin(c) + vy * math.cos(c)) / KNOT; vs = (vx * math.cos(c) - vy * math.sin(c)) / KNOT
    in2 = r <= 2 * NM
    out[0] = math.log1p(int((r <= NM).sum())); out[1] = math.log1p(int(in2.sum()))
    sira = np.flatnonzero(in2)[np.argsort(r[in2], kind="mergesort")][:3]
    for n, j in enumerate(sira):
        out[2 + 8 * n: 10 + 8 * n] = [ileri[j] / 1000, sancak[j] / 1000, vi[j] / 10, vs[j] / 10,
                                      min(cpa[j], 2 * NM) / 1000, np.clip(tcpa[j], -600, 1800) / 600,
                                      tr.L[k][j] / 100, 1.0]
    m = in2 & (tcpa >= 0) & (tcpa <= 900)
    if m.any():
        j = np.flatnonzero(m)[np.argmin(cpa[m])]
        out[26:30] = [min(cpa[j], 2 * NM) / 1000, tcpa[j] / 600, float((cpa[m] < 300).sum()), 1.0]
    m = (ileri > 0) & (np.abs(sancak) < 250) & in2
    if m.any():
        j = np.flatnonzero(m)[np.argmin(r[m])]
        out[30:33] = [ileri[j] / 1000, vi[j] / 10, 1.0]
    return out


# ------------------------------------------------------------------ kNN profili (yalnız eğitim grubundan)
class KnnProfil:
    """Teslimdeki profil modelinin verisi (profiles.npz) yalnızca izin verilen (eğitim) gemileriyle kullanılır."""

    def __init__(self, izinli_track):
        from kaptan.reference import ReferenceModel
        self.ref = ReferenceModel.load()
        tr = np.array([int(str(t).split("_")[1]) for t in self.ref.transit_id])
        self.track = tr
        self.izinli = np.isin(tr, list(izinli_track))

    def profil(self, L, D, B, haric_track=None, k=25):
        from kaptan.reference import _wquantile, smooth_profile
        from kaptan.geo import to_latlon
        ref = self.ref
        d2 = ((ref.length - L) / 50.0) ** 2
        if D is not None and np.isfinite(D): d2 = d2 + ((ref.draft - D) / 2.5) ** 2
        if B is not None and np.isfinite(B): d2 = d2 + ((ref.beam - B) / 10.0) ** 2
        ok = self.izinli.copy()
        if haric_track is not None:
            ok &= self.track != haric_track
        d2 = np.where(ok, d2, np.inf)
        idx = np.argsort(d2, kind="mergesort")[:k]
        w = np.exp(-0.5 * d2[idx]); w = w / w.sum()
        d, v = smooth_profile({"d": _wquantile(ref.D[idx], w, 0.5), "v": _wquantile(ref.V[idx], w, 0.5)})
        x, y = ref.centerline.to_xy(ref.s_grid, d)
        la, lo = to_latlon(x, y)
        s, e, _ = EKSEN.s_e(la, lo)
        o = np.argsort(s, kind="mergesort")
        return {"s": s[o], "e": e[o], "v": np.asarray(v)[o], "komsu_track": self.track[idx].tolist()}


def profil_ozellik(p, s_now, e_now):
    if p is None:
        return np.zeros(len(PROFIL_KOLON))
    e = [(np.interp(s_now + dd, p["s"], p["e"]) - e_now) / 100 for dd in (0, 500, 1000, 2000)]
    return np.array(e + [np.interp(s_now, p["s"], p["v"]) / 10, np.interp(s_now + 1000, p["s"], p["v"]) / 10])


def sabit_ozellik(g):
    return np.array([g["length_m"] / 100, (g.get("beam_m") or 0) / 10, (g.get("draft_m") or 0) / 10], float)


# ------------------------------------------------------------------ senaryo
def senaryo_oku(yol):
    yol = Path(yol)
    s = json.loads(yol.read_text(encoding="utf-8"))
    pq = yol.with_name(yol.stem + "_trafik.parquet")
    s["trafik"] = pd.read_parquet(pq) if pq.exists() else pd.DataFrame(s["trafik"])
    return s


def trafik_tablosu(s):
    """calistir.py ile aynı hazırlık (sayısal, geçerli konum, ts'ye göre kararlı sıralama)."""
    tum = pd.DataFrame(s["trafik"]).copy()
    for k in ("ts", "track_id", "lat", "lon", "sog", "cog", "heading", "length_m", "beam_m", "ship_type"):
        if k not in tum:
            tum[k] = np.nan
        tum[k] = pd.to_numeric(tum[k], errors="coerce")
    tum = tum.dropna(subset=["ts", "track_id", "lat", "lon"])
    tum = tum[(tum["lat"].abs() <= 90) & (tum["lon"].abs() <= 180)]
    return tum.sort_values("ts", kind="mergesort").reset_index(drop=True)


def kos(s, kaptan, koruma_acik=True, adim_sinir=None):
    """calistir.py döngüsünün aynısı; kaptan.karar(durum, trafik_kesik, w) -> (rota, hiz) model önerisi.
    Her adımda önerilen, fizik sınırına kırpılmış ve korumadan sonra uygulanan komut ayrı kaydedilir."""
    dt, f, b = s["adim_sn"], s["fizik"], s["baslangic"]
    son_ts = s["t0_ts"] + s["bitis"]["max_sure_sn"]
    yas_max, yaricap = s["cpa_kontrol"]["kayit_yasi_max_sn"], s["cpa_kontrol"]["yaricap_nm"]
    tum = trafik_tablosu(s); tum_ts = tum["ts"].values
    kaptan.baslat(s, tum)
    durum = {"t": 0, "ts": b["ts"], "lat": b["lat"], "lon": b["lon"], "cog": b["cog"], "sog": b["sog"]}
    iz, cpa, log = [durum], [], []
    while True:
        trafik = tum.iloc[: np.searchsorted(tum_ts, durum["ts"], side="right")]   # ileriye bakmak yasak
        w = TK.son_kayitlar(trafik, durum["ts"], yas_max)
        cpa += TK.cpa_satirlari(durum, w, yaricap)
        if durum["lat"] >= s["bitis"]["cikis_enlemi"] or durum["ts"] + dt > son_ts:
            break
        if adim_sinir is not None and durum["t"] >= adim_sinir:
            break
        r0, v0 = kaptan.karar(durum, trafik, w)
        r1, v1 = TK.sinirla(durum, r0, v0, f)
        if koruma_acik:
            r2, v2 = koruma.guvenli(durum, r1, v1, w, f, dt, HARITA, EKSEN)
        else:
            r2, v2 = r1, v1
        mud = bool(abs(wrap(r2 - r1)) > 1e-6 or abs(v2 - v1) > 1e-6)
        r3, v3 = TK.sinirla(durum, r2, v2, f)
        r3, v3 = round(float(r3), 6), round(float(v3), 6)
        log.append({"t": durum["t"], "ts": durum["ts"], "kaynak": kaptan.ad, "onerilen_rota": float(r0),
                    "onerilen_hiz": float(v0), "fizik_sonrasi_rota": float(r1), "fizik_sonrasi_hiz": float(v1),
                    "uygulanan_rota": r3, "uygulanan_hiz": v3, "koruma_mudahale": mud})
        lat, lon = ilerlet(durum["lat"], durum["lon"], r3, v3, dt)
        durum = {"t": durum["t"] + 1, "ts": durum["ts"] + dt, "lat": float(lat), "lon": float(lon),
                 "cog": r3, "sog": v3}
        iz.append(durum)
    return (pd.DataFrame(iz)[["t", "ts", "lat", "lon", "cog", "sog"]],
            pd.DataFrame(cpa, columns=["ts", "track_id", "cpa_nm", "tcpa_sn"]), pd.DataFrame(log))


# ------------------------------------------------------------------ kaptanlar
class OrnekKaptan:
    """Organizatörün örnek kaptanı (ornek/calistir.py karar()): eksen + 9,1 kn, trafiğe bakmaz."""
    ad = "ornek_kaptan"

    def baslat(self, s, tum):
        pass

    def karar(self, durum, trafik, w):
        _, e, yon = EKSEN.s_e(durum["lat"], durum["lon"])
        return (float(yon[0]) - math.degrees(math.atan(float(e[0]) / 300.0))) % 360, 9.1


class KnnKaptan:
    """Teslimdeki kNN profil + güvenlik katmanı kaptanı; profil komşuları yalnızca eğitim gemilerinden."""
    ad = "knn_profil_guvenlik"

    def __init__(self, izinli_track):
        self.izinli = set(int(x) for x in izinli_track)

    def baslat(self, s, tum):
        import types
        from kaptan.reference import ReferenceModel
        ref = ReferenceModel.load()
        haric = [t for t in ref.transit_id if int(str(t).split("_")[1]) not in self.izinli]
        orj = ReferenceModel.profile_state
        ReferenceModel.profile_state = lambda self_, *a, **k: orj(self_, *a, **{**k, "exclude": haric})
        try:
            self.k = TK.Kaptan(s)
        finally:
            ReferenceModel.profile_state = orj
        self.dt = s["adim_sn"]

    def karar(self, durum, trafik, w):
        return self.k.karar(durum, w, TK.statik_bilgi(trafik), self.dt)


class OgrenilmisKaptan:
    """Yeni modeller: her 30 sn'de 11 noktalık geçmişten (rota, hız) önerisi. Yalnızca ts <= T trafik kaydı."""

    def __init__(self, model, knn: KnnProfil, ad):
        self.model, self.knn, self.ad = model, knn, ad
        self.trafik = model.meta.get("trafik", True)
        self.son_girdi = None

    def baslat(self, s, tum):
        b = s["baslangic"]
        g = [r for r in s.get("gecmis", []) if r.get("lat") is not None and abs(r["lat"]) <= 90]
        g = [r for r in g if r["ts"] < b["ts"]] + [b]
        self.rec = {k: [float(r.get(k)) if r.get(k) is not None else np.nan for r in g]
                    for k in ("ts", "lat", "lon", "cog", "sog")}
        self.t0 = float(b["ts"])
        self.izgara0 = self.t0 - DT * (N_GECMIS - 1)
        self.sabit = sabit_ozellik(s["gemi"])
        g_ = s["gemi"]
        self.prof = self.knn.profil(g_["length_m"], g_.get("draft_m"), g_.get("beam_m"))
        self.satir = {}      # ızgara indeksi -> (lat, lon, rota, hiz, eksik, s, e, yon, trafik_ozellik)

    def _rec_ekle(self, durum):
        if durum["ts"] > self.rec["ts"][-1]:
            for k in ("ts", "lat", "lon", "cog", "sog"):
                self.rec[k].append(float(durum[k]))

    def girdi(self, durum, trafik_kesik):
        """Karar anı T'deki model girdisi (11 x F dizi, düz vektör) — yalnızca ts <= T kayıtlarıyla."""
        T = float(durum["ts"])
        self._rec_ekle(durum)
        rec = {k: np.asarray(v, float) for k, v in self.rec.items()}
        tr = TrafikDizi(trafik_kesik)          # koşucu yalnızca ts <= T kayıtlarını verir
        assert len(tr.ts) == 0 or tr.ts[-1] <= T
        jT = int(round((T - self.izgara0) / DT))
        js = list(range(jT - N_GECMIS + 1, jT + 1))
        eksikler = [j for j in js if j not in self.satir]
        if eksikler:
            j_all = list(range(min(js[0], min(eksikler) - 1), jT + 1))
            j_all = [j for j in j_all if j >= 0]
            z = self.izgara0 + DT * np.array(j_all, float)
            lat, lon, c0, v0, eks = kendi_noktalar(rec, z)
            rota, hiz = kendi_hareket(lat, lon, c0[0], v0[0])
            for n, j in enumerate(j_all):
                if j in self.satir or j not in eksikler:
                    continue
                s_, e_, y_ = EKSEN.s_e(lat[n], lon[n])
                tf = trafik_ozellik(tr, z[n], lat[n], lon[n], rota[n], hiz[n]) if not eks[n] else trafik_ozellik(
                    tr, z[n], np.nan, np.nan, np.nan, np.nan)
                self.satir[j] = (lat[n], lon[n], rota[n], hiz[n], bool(eks[n]), float(s_[0]), float(e_[0]),
                                 float(y_[0]), tf)
        R = [self.satir[j] for j in js]
        s_ = np.array([r[5] for r in R]); e_ = np.array([r[6] for r in R]); y_ = np.array([r[7] for r in R])
        ko = kendi_ozellik(s_, e_, y_, np.array([r[2] for r in R]), np.array([r[3] for r in R]),
                           np.array([r[4] for r in R]))
        adim = np.c_[ko, np.array([r[8] for r in R])] if self.trafik else ko
        sabit = np.r_[self.sabit, profil_ozellik(self.prof, s_[-1], e_[-1])]
        return adim, sabit, y_[-1]

    def karar(self, durum, trafik, w):
        adim, sabit, yon = self.girdi(durum, trafik)
        rel, hiz = self.model.tahmin(adim[None], sabit[None])
        rel, hiz = float(rel[0]), float(hiz[0])
        self.son_girdi = (adim, sabit, yon, rel, hiz)
        return (yon + rel) % 360, hiz
