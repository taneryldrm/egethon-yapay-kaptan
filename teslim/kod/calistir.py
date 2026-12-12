"""
Yapay kaptan - teslim koşucusu (örnek iskelet: ornek/calistir.py ile aynı arayüz).

    python calistir.py <senaryo.json> <cikti_klasoru> [--kaptan eski|politika]

cikti_klasoru içine iz_<senaryo_id>.csv ve cpa_<senaryo_id>.csv yazar.

Kaptan seçimi (--kaptan; verilmezse VARSAYILAN_KAPTAN = politika, teslim çıktıları bununla üretildi):
  politika : öğrenilmiş 30 sn karar modeli (kaptan/politika.py, HistGradientBoosting x2; eğitim:
             egitim/politika_veri.py + egitim/politika_egit.py). Rota ve hız kararını her adımda doğrudan model
             verir; girdi: kendi gemi durumu + ölçüler + kNN profili (öncül) + çevre trafiği (ts <= T).
  eski     : kNN profil + dümen kuralı + güvenlik katmanı kaptanı (önceki teslim; karşılaştırma için).

Karar zinciri, politika (her 30 sn'lik adımda, yalnızca ts <= T trafik kayıtlarıyla):
  1. Model kararı: Δrota, Δhız -> rota, hız.
  2. Güvenlik denetçisi (kaptan/safety.py: SafetyFilter, 8 dk öngörü): modelin gidişi önümüzdeki dakikalarda bir
     gemiyle güvenlik elipsine giriyorsa yolu yavaşça bir yana kaydırır ve/veya hızı ayarlar; yoksa kararı
     değiştirmez. Finallerde adımların ~%12'sinde müdahale eder.
  3. Adım koruması (koruma.py): resmi çarpışma tanımıyla (son 180 sn'deki son kayıt, kendi rota/hızıyla
     ileri taşınmış) önümüzdeki 4 adımda trafiğe 50 m + pay'dan fazla yaklaşma, ya da 8 adımda (4 dk) eksene
     dönüş yolunun kara/sığ suya değmesi varsa, karara en yakın güvenli rota/hız seçilir (~%2 adım).
     Ayarlar tekrar senaryolarında seçildi: deneyler/koruma_politika/deney.py.
  4. Fizik sınırlarına kırpma (sinirla) ve resmi `ilerlet` ile ilerletme.
Deterministiktir (rastgelelik yok), internet gerektirmez.
"""
import json
import os
import sys
from pathlib import Path

# Tek iş parçacığı: politika modelinin (scikit-learn) iş parçacıkları birbiriyle yarışınca bir final ~2,5 dk sürüyordu,
# tek iş parçacığıyla ~10 sn. Sonuç değişmez (çıktı bayt bayt aynı). numpy/sklearn yüklenmeden önce ayarlanmalı.
for _d in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_d, "1")

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
sys.path[:0] = [str(KOK)]
from bogaz import Eksen, ilerlet, _GEOD  # noqa: E402
from harita_kontrol import HaritaKontrol  # noqa: E402
from kaptan.captain import LearnedCaptain  # noqa: E402
from kaptan.dynamics import DriftProfile, ShipModel, ShipParams, ShipState  # noqa: E402
from kaptan.geo import to_latlon, to_xy  # noqa: E402
from kaptan.reference import ReferenceModel  # noqa: E402
import koruma  # noqa: E402
from kaptan.politika import PolitikaKaptan  # noqa: E402

VARSAYILAN_KAPTAN = "politika"

# Koruma (koruma.guvenli) ayarları, kaptana göre. "eski" önceki teslimle bayt bayt aynı kalsın diye varsayılanlarda.
# bellek=True: her senaryoda yeni bir kaçış-tarafı belleği kullanılır.
POLITIKA_DENETCI = True   # politika kaptanında önceden önlem alan güvenlik denetçisi (kaptan/politika.py)
KORUMA_AYAR = {
    "eski": {},
    # deneyler/koruma_politika/deney.py ile tekrar senaryolarında seçildi (D8): yasak alan ufku 8 adım (4 dk),
    # hiçbir seçenek kurtarılabilir değilse yasak alana en uzak seçenek. Diğer seçenekler (dönüş tahmini, devam
    # manevraları, taraf belleği) denetçiyle birlikte sonucu kötüleştirdi.
    "politika": {"n_kara": 8, "kara_mesafe": True},
    "catboost": {"n_kara": 8, "kara_mesafe": True},   # politikayla aynı zincir; yalnızca model farklı
}

GECERSIZ_SOG, GECERSIZ_COG = 102.2, 360.0
NM = 1852.0
R_DUNYA = 6371008.8
ALT_ADIM_SN = 2.0


def eksen_bul():
    for yol in (KOK / "eksen.csv", KOK.parent / "veri" / "eksen.csv", KOK / "veri" / "eksen.csv"):
        if yol.exists():
            return Eksen(yol)
    raise FileNotFoundError("eksen.csv bulunamadı")


def harita_bul():
    for yol in (KOK / "veri", KOK.parent / "veri"):
        if (yol / "statik_harita.geojson").exists():
            return HaritaKontrol(yol)
    raise FileNotFoundError("statik_harita.geojson bulunamadı")


EKSEN = eksen_bul()
HARITA = harita_bul()


# ------------------------------------------------------------------ trafik görünümü (yalnız ts <= T)
def son_kayitlar(trafik, T, yas_max):
    """Kurallar 8.4: T-yas_max <= ts <= T arasındaki son kayıt (aynı ts'de dosyada sonraki), geçerli hız/rota."""
    w = trafik[(trafik["ts"] >= T - yas_max) & (trafik["ts"] <= T)]
    w = w.drop_duplicates("track_id", keep="last")
    return w[w["sog"].notna() & w["cog"].notna() & (w["sog"] < GECERSIZ_SOG) & (w["cog"] < GECERSIZ_COG)]


def statik_bilgi(trafik):
    """Gemi ölçüleri: o ana kadar görülen kayıtlardaki son geçerli değer."""
    g = trafik.groupby("track_id", sort=False)
    return g[["length_m", "beam_m", "ship_type"]].last()


def goruntu(w, st, t_hedef):
    """Kaptanın beklediği trafik sözlüğü: kayıtlar t_hedef anına kendi rota/hızlarıyla taşınır."""
    if not len(w):
        z = np.zeros(0)
        return {"id": z.astype(int), "x": z, "y": z, "cog": z, "sog": z, "heading": z, "L": z, "B": z,
                "ship_type": z, "large": z.astype(bool)}
    lat, lon = ilerlet(w["lat"].values, w["lon"].values, w["cog"].values, w["sog"].values,
                       t_hedef - w["ts"].values.astype(float))
    x, y = to_xy(np.asarray(lat), np.asarray(lon))
    s = st.reindex(w["track_id"].values)
    L = s["length_m"].values.astype(float); B = s["beam_m"].values.astype(float)
    stp = s["ship_type"].values.astype(float)
    tuccar = (stp >= 60) & (stp < 90)
    L_ok = np.where(L > 0, L, np.nan)
    Lf = np.where(np.isnan(L_ok), np.where(tuccar, 100.0, 30.0), L_ok)
    Bf = np.where(B > 0, B, np.where(tuccar, 16.0, np.maximum(Lf / 6.5, 8.0)))
    hd = w["heading"].values.astype(float)
    hd = np.where(np.isfinite(hd) & (hd < 360), hd, w["cog"].values)
    return {"id": w["track_id"].values.astype(int), "x": x, "y": y, "cog": w["cog"].values.astype(float),
            "sog": w["sog"].values.astype(float), "heading": hd, "L": Lf, "B": Bf, "ship_type": stp,
            "large": (Lf >= 50) | (np.isnan(L_ok) & tuccar)}


# ------------------------------------------------------------------ model
class Kaptan:
    """Öğrenilmiş kaptan, 30 sn karar adımında.

    - Yol ve hız: benzer gerçek geçişlerden öğrenilen profil (ReferenceModel, kNN; kaptan/reference.py)
    - Trafik: güvenlik katmanı (SafetyFilter) yol üzerinde yanal ofset ve hız seçer (yalnızca ts <= T kayıtları)
    - Dümen: profil yolunun (ofsetli) ileri bakış noktasına rota; hız profil/güvenlik hızı
    """
    BAKIS_ADIM = 2.5        # ileri bakış: kaç adımlık yol (hızla ölçeklenir)
    BAKIS_MIN_M = 350.0

    ad = "eski (kNN profil + güvenlik katmanı)"

    def __init__(self, s, exclude=None):
        g, b = s["gemi"], s["baslangic"]
        self.prm = ShipParams.from_dims(g["length_m"], g["beam_m"], g["draft_m"])
        self.model = ShipModel(self.prm, DriftProfile(self.prm.cls))
        self.ref = ReferenceModel.load()
        self.cap = LearnedCaptain(self.ref, use_bc=False, use_safety=True)
        x, y = to_xy(b["lat"], b["lon"])
        own = ShipState(0.0, float(x), float(y), float(b["cog"]), float(b["sog"]))
        # başlangıç durumu: konum (bizim orta hatta s0, d0) ve hız (geçmişin son ~1 dk'sı + başlangıç)
        s0, d0 = self.ref.centerline.project([x], [y])
        gs = [r["sog"] for r in s.get("gecmis", []) if r.get("sog") is not None and r["sog"] < 102.2][-6:]
        v0 = float(np.mean(gs + [b["sog"]]))
        S, d, v, self.komsular = self.ref.profile_state(g["length_m"], g["draft_m"], g["beam_m"],
                                                        float(s0[0]), float(d0[0]), v0, exclude=exclude)
        self.cap.reset(self.prm, own, {"model": self.model, "exclude_transits": None, "profile": (S, d, v)})
        self.ofset = 0.0

    def karar(self, durum, w, st, adim_sn):
        T = float(durum["ts"])
        x, y = to_xy(durum["lat"], durum["lon"])
        own = ShipState(T, float(x), float(y), float(durum["cog"]), float(durum["sog"]))
        cap = self.cap
        cap._decide(own, goruntu(w, st, T))                 # güvenlik katmanı: hız + yanal ofset önerisi
        # ofseti yumuşak değiştir (yaklaşık 6°'lik yan kayma hızı)
        rate = max(own.sog, 2.0) * 0.514444 * np.sin(np.radians(6.0)) * adim_sn
        self.ofset += float(np.clip(cap.off_cmd - self.ofset, -rate, rate))
        sp, _ = cap.path.project([own.x], [own.y])
        bakis = max(self.BAKIS_MIN_M, self.BAKIS_ADIM * max(own.sog, 3.0) * (NM / 3600.0) * adim_sn)
        if float(sp[0]) + bakis < cap.path.length:
            hx, hy = cap.path.to_xy(float(sp[0]) + bakis, self.ofset)
            hla, hlo = to_latlon(float(hx), float(hy))
            az, _, _ = _GEOD.inv(durum["lon"], durum["lat"], float(hlo), float(hla))
            rota = float(az) % 360
        else:                                                # profil yolu bitti: eksen yönünde çıkışa
            _, e, yon = EKSEN.s_e(durum["lat"], durum["lon"])
            rota = (float(yon[0]) - np.degrees(np.arctan(float(e[0]) / 300.0))) % 360
        return rota, float(cap.v_cmd)


# ------------------------------------------------------------------ CPA (kurallar 8.4)
def cpa_satirlari(durum, w, yaricap_nm):
    if not len(w):
        return []
    T = float(durum["ts"])
    hlat, hlon = ilerlet(w["lat"].values, w["lon"].values, w["cog"].values, w["sog"].values,
                         T - w["ts"].values.astype(float))
    lat0, lon0 = durum["lat"], durum["lon"]
    rx = np.radians(np.asarray(hlon, float) - lon0) * R_DUNYA * np.cos(np.radians(lat0))
    ry = np.radians(np.asarray(hlat, float) - lat0) * R_DUNYA
    k = NM / 3600.0
    tc, ts_ = np.radians(w["cog"].values.astype(float)), w["sog"].values.astype(float)
    oc, os_ = np.radians(durum["cog"]), durum["sog"]
    vx = ts_ * k * np.sin(tc) - os_ * k * np.sin(oc)
    vy = ts_ * k * np.cos(tc) - os_ * k * np.cos(oc)
    r = np.hypot(rx, ry); v2 = vx * vx + vy * vy
    with np.errstate(divide="ignore", invalid="ignore"):
        tcpa = np.where(v2 > 0, -(rx * vx + ry * vy) / v2, 0.0)
    tp = np.maximum(tcpa, 0.0)
    cpa = np.where(v2 > 0, np.hypot(rx + vx * tp, ry + vy * tp), r)
    m = r <= yaricap_nm * NM
    return [(int(round(T)), int(i), round(float(c) / NM, 5), round(float(t), 2))
            for i, c, t in zip(w["track_id"].values[m], cpa[m], tcpa[m])]


# ------------------------------------------------------------------ iskelet
def sinirla(durum, rota, hiz, f):
    fark = (rota - durum["cog"] + 180) % 360 - 180
    fark = max(-f["rota_degisim_max_derece"], min(f["rota_degisim_max_derece"], fark))
    alt = max(f["sog_min_kn"], durum["sog"] - f["hiz_degisim_max_kn"])
    ust = min(f["sog_max_kn"], durum["sog"] + f["hiz_degisim_max_kn"])
    return (durum["cog"] + fark) % 360, max(alt, min(ust, hiz))


def _gecerli(v, ust):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return False
    return np.isfinite(v) and 0.0 <= v < ust


def baslangici_tamamla(s):
    """Başlangıç cog/sog eksik ya da AIS 'geçersiz' kodundaysa (NaN, 360, 102,2) yalnızca ts <= T0 geçmişinden
    tamamlar: son geçerli değer, yoksa son iki konumdan kerteriz/hız. Geçerli başlangıçta hiçbir şey değişmez."""
    b = s["baslangic"]
    if _gecerli(b.get("cog"), GECERSIZ_COG) and _gecerli(b.get("sog"), GECERSIZ_SOG):
        return
    g = [r for r in s.get("gecmis", []) if r.get("ts") is not None and float(r["ts"]) <= float(b["ts"])]
    g = sorted(g, key=lambda r: float(r["ts"]))
    konum = [(float(r["ts"]), float(r["lat"]), float(r["lon"])) for r in g
             if r.get("lat") is not None and r.get("lon") is not None] + [(float(b["ts"]), float(b["lat"]), float(b["lon"]))]
    az = hiz = None
    for (t1, la1, lo1) in reversed(konum[:-1]):        # T0 konumuna en az 60 m uzak son geçmiş konum
        a12, _, m = _GEOD.inv(lo1, la1, float(b["lon"]), float(b["lat"]))
        if m >= 60.0 and float(b["ts"]) > t1:
            az, hiz = float(a12) % 360, m / (float(b["ts"]) - t1) * 3600.0 / NM
            break
    if not _gecerli(b.get("cog"), GECERSIZ_COG):
        son = [float(r["cog"]) for r in g if _gecerli(r.get("cog"), GECERSIZ_COG)]
        b["cog"] = az if az is not None else (son[-1] if son else 0.0)
    if not _gecerli(b.get("sog"), GECERSIZ_SOG):
        son = [float(r["sog"]) for r in g if _gecerli(r.get("sog"), GECERSIZ_SOG)]
        b["sog"] = son[-1] if son else (hiz if hiz is not None else 8.0)
        b["sog"] = float(min(max(b["sog"], s["fizik"]["sog_min_kn"]), s["fizik"]["sog_max_kn"]))


def kaptan_kur(s, tur, kat=None, exclude=None):
    """tur: 'politika' | 'eski'. kat/exclude yalnızca değerlendirme içindir (o gemiyi görmemiş model)."""
    if tur == "politika":
        return PolitikaKaptan(s, goruntu, kat=kat, exclude=exclude, denetci=POLITIKA_DENETCI)
    if tur == "catboost":
        k = PolitikaKaptan(s, goruntu, kat=kat, exclude=exclude, denetci=POLITIKA_DENETCI,
                           model_dir=KOK / "data" / "model" / "catboost")
        k.ad = "catboost (öğrenilmiş 30 sn karar modeli, CatBoost)"
        return k
    if tur == "eski":
        return Kaptan(s, exclude=exclude)
    raise ValueError(f"bilinmeyen kaptan: {tur}")


def calistir(senaryo_yolu, cikti, kaptan_turu=None, kat=None, exclude=None):
    s = json.loads(Path(senaryo_yolu).read_text(encoding="utf-8"))
    sid, dt, f, b = s["senaryo_id"], s["adim_sn"], s["fizik"], s["baslangic"]
    son_ts = s["t0_ts"] + s["bitis"]["max_sure_sn"]
    yas_max, yaricap = s["cpa_kontrol"]["kayit_yasi_max_sn"], s["cpa_kontrol"]["yaricap_nm"]
    tum = pd.DataFrame(s["trafik"])
    for k in ("ts", "track_id", "lat", "lon", "sog", "cog", "heading", "length_m", "beam_m", "ship_type"):
        if k not in tum:
            tum[k] = np.nan
        tum[k] = pd.to_numeric(tum[k], errors="coerce")
    tum = tum.dropna(subset=["ts", "track_id", "lat", "lon"])
    tum = tum[(tum["lat"].abs() <= 90) & (tum["lon"].abs() <= 180)]
    tum = tum.sort_values("ts", kind="mergesort").reset_index(drop=True)
    tum_ts = tum["ts"].values

    baslangici_tamamla(s)
    tur = kaptan_turu or VARSAYILAN_KAPTAN
    kaptan = kaptan_kur(s, tur, kat, exclude)
    ayar = dict(KORUMA_AYAR[tur])
    if ayar.pop("bellek", False):
        ayar["bellek"] = {}
    durum = {"t": 0, "ts": b["ts"], "lat": b["lat"], "lon": b["lon"], "cog": b["cog"], "sog": b["sog"]}
    iz, cpa, mudahale = [durum], [], 0
    while True:
        trafik = tum.iloc[: np.searchsorted(tum_ts, durum["ts"], side="right")]   # ileriye bakmak yasak
        w = son_kayitlar(trafik, durum["ts"], yas_max)
        cpa += cpa_satirlari(durum, w, yaricap)
        if durum["lat"] >= s["bitis"]["cikis_enlemi"] or durum["ts"] + dt > son_ts:
            break
        st = statik_bilgi(trafik)
        rota, hiz = kaptan.karar(durum, w, st, dt)
        if not (np.isfinite(rota) and np.isfinite(hiz)):   # güvenlik: tanımsız karar -> rota/hızı koru
            rota, hiz = float(durum["cog"]), float(durum["sog"])
        rota, hiz = sinirla(durum, rota, hiz, f)
        rota2, hiz2 = koruma.guvenli(durum, rota, hiz, w, f, dt, HARITA, EKSEN, gecmis=trafik, **ayar)
        mudahale += int(abs(((rota2 - rota + 180) % 360) - 180) > 1e-6 or abs(hiz2 - hiz) > 1e-6)
        rota, hiz = sinirla(durum, rota2, hiz2, f)
        rota, hiz = round(float(rota), 6), round(float(hiz), 6)
        lat, lon = ilerlet(durum["lat"], durum["lon"], rota, hiz, dt)
        durum = {"t": durum["t"] + 1, "ts": durum["ts"] + dt, "lat": float(lat), "lon": float(lon),
                 "cog": rota, "sog": hiz}
        iz.append(durum)

    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(iz)[["t", "ts", "lat", "lon", "cog", "sog"]].to_csv(
        cikti / f"iz_{sid}.csv", index=False, float_format="%.8f")
    pd.DataFrame(cpa, columns=["ts", "track_id", "cpa_nm", "tcpa_sn"]).to_csv(cikti / f"cpa_{sid}.csv", index=False)
    print(f"{sid}: {len(iz)} adım, çıkış {'var' if durum['lat'] >= s['bitis']['cikis_enlemi'] else 'yok'}, "
          f"koruma müdahalesi {mudahale} adım, denetçi müdahalesi {getattr(kaptan, 'denetci_adim', 0)} adım, kaptan: {kaptan.ad}")
    return {"adim": len(iz), "mudahale": mudahale, "denetci": int(getattr(kaptan, "denetci_adim", 0))}


if __name__ == "__main__":
    for akim in (sys.stdout, sys.stderr):
        try:
            akim.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    arg = sys.argv[1:]
    tur = None
    if "--kaptan" in arg:
        i = arg.index("--kaptan")
        tur = arg[i + 1] if i + 1 < len(arg) else None
        arg = arg[:i] + arg[i + 2:]
    if len(arg) != 2 or tur not in (None, "eski", "politika", "catboost"):
        sys.exit("kullanım: python calistir.py <senaryo.json> <cikti_klasoru> [--kaptan eski|politika|catboost]")
    calistir(arg[0], arg[1], tur)
