"""Adım koruması: modelin önerdiği rota/hız, resmi tanımlara göre güvenli değilse en yakın güvenli seçeneğe çekilir.

Çarpışma: trafik gemisinin konumu = son 180 sn'deki son kaydı, kendi rota/hızıyla ileri taşınmış (kurallar 8.4).
Bir sonraki kayıtları bilmediğimiz için ileriki adımlarda artan bir pay bırakılır.
Karaya oturma: aday adımın ardından gemi fizik sınırları içinde eksene dönmeye çalışırsa (kurtarma manevrası)
önümüzdeki n adımda kara ya da <= 10 m derinlik alanına değmemeli. Böylece "dönülemeyecek" bir yöne girilmez.
Yalnızca ts <= T kayıtları kullanılır (w = son_kayitlar(...) çıktısı).
"""
import math

import numpy as np
import shapely

from bogaz import ilerlet

PAY_M = (75.0, 90.0, 105.0, 120.0)   # 1..4 adım (30-120 sn) sonrası için en küçük mesafe
import os
BELIRSIZLIK = 0.0   # denendi: 0,1 ve 0,15 daha fazla müdahale -> daha kötü (bkz. README)
TAMPON_DERECE = 40.0 / 111000.0      # kurtarma yolunun yasak alana en yakın mesafesi (~40 m)


def _yerel(lat, lon, lat0, lon0):
    R = 6371008.8
    return (np.radians(np.asarray(lon) - lon0) * R * np.cos(np.radians(lat0)),
            np.radians(np.asarray(lat) - lat0) * R)


def _trafik_konumlari(w, T, dt, n):
    if not len(w):
        return None
    out = []
    for j in range(1, n + 1):
        la, lo = ilerlet(w["lat"].values, w["lon"].values, w["cog"].values, w["sog"].values,
                         T + j * dt - w["ts"].values.astype(float))
        out.append((np.asarray(la, float), np.asarray(lo, float), w["sog"].values.astype(float) * 1852.0 / 3600.0))
    return out


def _aday_degerlendir(durum, rota, hiz, trf, dt, n, harita, eksen, rmax):
    """(en kötü pay fazlası, ilk adım yasak alana değiyor mu, kurtarma yolu yasak alana yakın mı)."""
    lat, lon, cog = durum["lat"], durum["lon"], rota
    pts, worst = [(lon, lat)], np.inf
    for j in range(1, n + 1):
        if j > 1:   # kurtarma: eksene doğru (örnek kaptanın kuralı), fizik sınırıyla
            _, e, yon = eksen.s_e(lat, lon)
            hedef = (float(yon[0]) - math.degrees(math.atan(float(e[0]) / 300.0))) % 360
            cog = (cog + max(-rmax, min(rmax, (hedef - cog + 180) % 360 - 180))) % 360
        lat, lon = ilerlet(lat, lon, cog, hiz, dt)
        lat, lon = float(lat), float(lon)
        pts.append((lon, lat))
        if trf is not None:
            x, y = _yerel(trf[j - 1][0], trf[j - 1][1], lat, lon)
            # rota değiştirebilecek gemiler için belirsizlik payı: kendi hızıyla gideceği yolun %25'i
            belirsiz = BELIRSIZLIK * trf[j - 1][2] * (j * dt)
            worst = min(worst, float(np.min(np.hypot(x, y) - PAY_M[j - 1] - belirsiz)) if len(x) else np.inf)
    s1 = shapely.linestrings([pts[0], pts[1]])
    k1 = bool(shapely.intersects(harita.kara, s1) or shapely.intersects(harita.sig_su, s1))
    rest = shapely.linestrings(pts[1:])
    k2 = bool(shapely.dwithin(harita.kara, rest, TAMPON_DERECE) or shapely.dwithin(harita.sig_su, rest, TAMPON_DERECE))
    return worst, k1, k2


def guvenli(durum, rota, hiz, w, f, dt, harita, eksen, n=4):
    """Önerilen (rota, hiz) güvenliyse aynen döner; değilse fizik sınırları içindeki en yakın güvenli seçenek.
    Öncelik: karaya oturmamak > kurtarılabilir kalmak > trafik payı > modele yakınlık."""
    rmax, vmax = f["rota_degisim_max_derece"], f["hiz_degisim_max_kn"]
    trf = _trafik_konumlari(w, float(durum["ts"]), dt, n)
    worst, k1, k2 = _aday_degerlendir(durum, rota, hiz, trf, dt, n, harita, eksen, rmax)
    if worst >= 0 and not k1 and not k2:
        return rota, hiz
    c0, v0 = float(durum["cog"]), float(durum["sog"])
    best, best_key = (rota, hiz), None
    for kc in np.linspace(-1, 1, 13):
        c = (c0 + kc * rmax) % 360
        for kv in np.linspace(-1, 1, 5):
            v = float(np.clip(v0 + kv * vmax, f["sog_min_kn"], f["sog_max_kn"]))
            wv, a1, a2 = _aday_degerlendir(durum, c, v, trf, dt, n, harita, eksen, rmax)
            maliyet = 2.0 * abs(((c - rota + 180) % 360) - 180) / rmax + abs(v - hiz) / max(vmax, 1e-6)
            key = (int(a1), int(a2), 0 if wv >= 0 else 1, 0 if wv >= 0 else -min(wv, 1e6), maliyet)
            if best_key is None or key < best_key:
                best, best_key = (c, v), key
    return best
