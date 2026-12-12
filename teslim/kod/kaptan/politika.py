"""Politika kaptanı (öğrenilmiş 30 sn karar modeli).

Yarışmanın istediği biçim: her 30 sn'lik adımda gemiye uygulanacak ROTA ve HIZ kararını doğrudan
model verir. Model, paketteki 53 günlük AIS verisindeki gerçek kaptanların 30 sn'lik kararlarından
(davranış klonlama) öğrenilmiştir: scripts/politika_veri.py + scripts/politika_egit.py.

  girdi  : kendi gemi durumu (orta hat çerçevesinde konum, rota, hız, bir önceki karar),
           gemi ölçüleri (boy, en, su çekimi),
           benzer gemilerin profili (kNN; yalnızca girdi/öncül olarak),
           çevre trafiği (yalnızca ts <= T kayıtları; calistir.son_kayitlar + goruntu ile, eğitimde de AYNI fonksiyonlar)
  çıktı  : Δrota (°) ve Δhız (kn) -> rota = cog + Δrota, hız = sog + Δhız   (bir sonraki 30 sn için)

Özellikler tek yerde (ozellikler) hesaplanır; eğitim verisi de bu fonksiyonla üretilir (eğitim/çalışma tutarlılığı).
Güvenlik: calistir.py'de modelin kararı fizik sınırlarına kırpılır ve koruma.py son emniyet filtresi olarak denetler.
"""
import json
from pathlib import Path

import numpy as np

from .features import FEATURES, FeatureBuilder
from .geo import Centerline, default_paths, resample_polyline, to_latlon, to_xy, wrap180
from .reference import ReferenceModel, lane_bounds

NM = 1852.0
BAKIS_ADIM, BAKIS_MIN_M = 2.5, 350.0

EK_OZELLIKLER = ["B", "cog_hat_fark", "takip_fark", "yol_yon_500", "yol_yon_1000", "yol_yon_2000",
                 "d_ref_500", "d_ref_1000", "v_ref_500", "onceki_drota", "onceki_dhiz"]
OZELLIKLER = [k for k in FEATURES if k != "hrel"] + EK_OZELLIKLER
HEDEFLER = ("y_drota", "y_dhiz")

_REF = {}


def _ref():
    if "ref" not in _REF:
        ref = ReferenceModel.load()
        _REF["ref"], _REF["lane"] = ref, lane_bounds(ref)
    return _REF["ref"], _REF["lane"]


class Profil:
    """Benzer gemilerin (kNN) yol/hız profili: modelin girdisi (öncül). Senaryo başında bir kez kurulur."""

    def __init__(self, L, B, T, lat0, lon0, v0, exclude=None):
        ref, (lo, hi) = _ref()
        x, y = to_xy(lat0, lon0)
        s0, d0 = ref.centerline.project([x], [y])
        S, d, v, self.komsular = ref.profile_state(L, T, B, float(s0[0]), float(d0[0]), float(v0), exclude=exclude)
        self.cl, self.S, self.d, self.v = ref.centerline, S, d, v
        gx, gy = ref.centerline.to_xy(S, d)
        self.yol = Centerline(*resample_polyline(gx, gy, 5.0))
        self.fb = FeatureBuilder(ref.centerline, S, d, v, lo, hi, L, T)
        self.L, self.B = float(L), float(B)


def baslangic_hizi(gecmis_sog, sog0):
    """Başlangıç hız durumu: geçmişin son ~1 dk'sı + başlangıç (mevcut kaptanla aynı tanım)."""
    gs = [v for v in gecmis_sog if v is not None and np.isfinite(v) and v < 102.2][-6:]
    return float(np.mean(gs + [sog0]))


def _yol_ileri(yol, x, y, u, ofset=0.0):
    """Profil yolunda yay uzunluğu u'daki nokta. Profil yolu çıkış çizgisinden (~41,22° K) önce (~41,208° K) bitiyor:
    yolun sonu geçildiyse nokta, yolun son doğrultusunda düz uzatılır (eskiden bitiş noktasına sabitleniyordu ve
    gemi bitişi geçince ileri bakış noktası GERİDE kalıyordu -> özellik ve denetçi çıkışa yakın geri döndürüyordu).
    ofset: yola dik kaydırma (denetçinin hedef yanal konumu)."""
    L = yol.length
    if u <= L:
        return yol.to_xy(u, ofset)
    ex, ey = yol.to_xy(L, ofset)
    ex, ey = float(np.ravel(ex)[0]), float(np.ravel(ey)[0])
    h = np.radians(float(yol.heading_at(L)))
    tx, ty = np.sin(h), np.cos(h)
    asim = max(0.0, (x - ex) * tx + (y - ey) * ty)     # bitişin ne kadar ilerisindeyiz (yol doğrultusunda)
    return ex + (asim + u - L) * tx, ey + (asim + u - L) * ty


def ozellikler(p: Profil, lat, lon, cog, sog, snap, onceki_drota, onceki_dhiz, adim_sn=30.0):
    """Tek karar anının özellik sözlüğü. Eğitimde ve çalışırken aynı fonksiyon."""
    x, y = to_xy(lat, lon)
    x, y = float(x), float(y)
    f = p.fb.build(x, y, cog, cog, sog, snap)
    s = f["s"]
    f["B"] = p.B
    f["cog_hat_fark"] = f.pop("hrel")
    # profil yolunun ileri bakış noktasına yön (mevcut kaptanın dümen kuralının girdisi; burada yalnızca özellik)
    sp, _ = p.yol.project([x], [y])
    bakis = max(BAKIS_MIN_M, BAKIS_ADIM * max(sog, 3.0) * (NM / 3600.0) * adim_sn)
    hx, hy = _yol_ileri(p.yol, x, y, float(sp[0]) + bakis)
    f["takip_fark"] = float(wrap180(np.degrees(np.arctan2(hx - x, hy - y)) - cog))
    for m in (500, 1000, 2000):
        f[f"yol_yon_{m}"] = float(wrap180(p.yol.heading_at(min(float(sp[0]) + m, p.yol.length)) - cog))
    f["d_ref_500"] = float(np.interp(s + 500, p.S, p.d)) - f["d"]
    f["d_ref_1000"] = float(np.interp(s + 1000, p.S, p.d)) - f["d"]
    f["v_ref_500"] = float(np.interp(s + 500, p.S, p.v)) - sog
    f["onceki_drota"], f["onceki_dhiz"] = float(onceki_drota), float(onceki_dhiz)
    return f


def model_yukle(model_dir=None, kat=None):
    import joblib
    md = Path(model_dir or default_paths()["model"] / "politika")
    ad = "tam" if kat is None else f"kat{kat}"
    bilgi = json.loads((md / "model_bilgi.json").read_text(encoding="utf-8"))
    if bilgi["ozellikler"] != OZELLIKLER:
        raise ValueError("model_bilgi.json özellik listesi koddakiyle aynı değil")
    if (md / f"{ad}_y_drota.npz").exists():           # CatBoost: catboost paketi olmadan (kaptan/agac.py)
        from .agac import SimetrikAgac
        return SimetrikAgac(md / f"{ad}_y_drota.npz"), SimetrikAgac(md / f"{ad}_y_dhiz.npz"), bilgi
    return joblib.load(md / f"{ad}_y_drota.joblib"), joblib.load(md / f"{ad}_y_dhiz.joblib"), bilgi


class PolitikaKaptan:
    """calistir.py arayüzü: karar(durum, w, st, adim_sn) -> (rota, hız). Kararı model verir.

    denetci=True ise modelin kararı, önceden önlem alan güvenlik denetçisinden (kaptan/safety.py: SafetyFilter,
    8 dk'lık öngörü) geçer: denetçi modelin gidişini (şu anki yanal konumu ve modelin hızı) öngörür; yalnızca
    önümüzdeki dakikalarda bir gemiyle güvenlik elipsine girilecekse müdahale eder ve yolu yavaşça bir yana
    kaydırır ve/veya hızı ayarlar. Müdahale yoksa karar modelin kararının aynısıdır. Kurallar 3: "çarpışmayı
    önlemek için kural eklenebilir, kararın asıl kaynağı model olmalı" -> müdahale oranı raporlanır (self.denetci_adim).
    """
    ad = "politika (öğrenilmiş 30 sn karar modeli)"

    def __init__(self, s, goruntu, kat=None, exclude=None, model_dir=None, denetci=False):
        g, b = s["gemi"], s["baslangic"]
        v0 = baslangic_hizi([r.get("sog") for r in s.get("gecmis", [])], b["sog"])
        self.p = Profil(g["length_m"], g["beam_m"], g["draft_m"], b["lat"], b["lon"], v0, exclude=exclude)
        self.m_rota, self.m_hiz, self.bilgi = model_yukle(model_dir, kat)
        self.goruntu = goruntu
        self.onceki = None
        self.denetci, self.denetci_adim, self.ofset, self.off_cmd = None, 0, None, 0.0
        if denetci:
            from .dynamics import ShipParams
            from .safety import SafetyFilter
            prm = ShipParams.from_dims(g["length_m"], g["beam_m"], g["draft_m"])
            _, (lo, hi) = _ref()
            self.denetci = SafetyFilter(self.p.cl, self.p.S, self.p.d, lo, hi, prm.length, prm.beam,
                                        prm.acc_max, prm.dec_max)

    def karar(self, durum, w, st, adim_sn):
        T = float(durum["ts"])
        if self.onceki is None:
            od, ov = 0.0, 0.0
        else:
            od = float(wrap180(durum["cog"] - self.onceki[0])); ov = float(durum["sog"] - self.onceki[1])
        self.onceki = (float(durum["cog"]), float(durum["sog"]))
        self._snap = self.goruntu(w, st, T)
        f = ozellikler(self.p, durum["lat"], durum["lon"], float(durum["cog"]), float(durum["sog"]),
                       self._snap, od, ov, adim_sn)
        X = np.array([[f[k] for k in OZELLIKLER]], dtype=float)
        drota = float(self.m_rota.predict(X)[0])
        dhiz = float(self.m_hiz.predict(X)[0])
        rota, hiz = (float(durum["cog"]) + drota) % 360, float(durum["sog"]) + dhiz
        if self.denetci is None:
            return rota, hiz
        return self._denetle(durum, f, self._snap, rota, hiz, adim_sn)

    def _denetle(self, durum, f, snap, rota, hiz, adim_sn):
        """Önceden önlem alan güvenlik denetçisi (bkz. sınıf açıklaması)."""
        x, y = to_xy(durum["lat"], durum["lon"])
        x, y = float(x), float(y)
        s, d = f["s"], f["d"]
        off_simdi = d - float(np.interp(s, self.p.S, self.p.d))      # modelin şu anki yanal konumu (profile göre)
        v_c, off_c, info = self.denetci.choose(s, d, float(durum["sog"]), self.off_cmd, hiz, off_simdi, snap, x, y)
        if not info.get("intervened"):
            self.off_cmd, self.ofset = off_simdi, None
            return rota, hiz
        self.denetci_adim += 1
        self.off_cmd = off_c
        if self.ofset is None:
            self.ofset = off_simdi
        # ofseti yumuşak değiştir (~6°'lik yan kayma), eski kaptanın dümen kuralıyla aynı
        oran = max(float(durum["sog"]), 2.0) * (NM / 3600.0) * np.sin(np.radians(6.0)) * adim_sn
        self.ofset += float(np.clip(off_c - self.ofset, -oran, oran))
        sp, _ = self.p.yol.project([x], [y])
        bakis = max(BAKIS_MIN_M, BAKIS_ADIM * max(float(durum["sog"]), 3.0) * (NM / 3600.0) * adim_sn)
        hx, hy = _yol_ileri(self.p.yol, x, y, float(sp[0]) + bakis, self.ofset)   # yol sonu geçildiyse düz uzat
        from pyproj import Geod
        hla, hlo = to_latlon(float(hx), float(hy))
        az, _, _ = Geod(ellps="WGS84").inv(durum["lon"], durum["lat"], float(hlo), float(hla))
        rota_d = float(az) % 360
        return rota_d, v_c
