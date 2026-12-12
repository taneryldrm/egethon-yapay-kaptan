"""Adım koruması: modelin önerdiği rota/hız, resmi tanımlara göre güvenli değilse en yakın güvenli seçeneğe çekilir.

Çarpışma: trafik gemisinin konumu = son 180 sn'deki son kaydı, kendi rota/hızıyla ileri taşınmış (kurallar 8.4).
Bir sonraki kayıtları bilmediğimiz için ileriki adımlarda artan bir pay bırakılır.
Karaya oturma: aday adımın ardından gemi fizik sınırları içinde eksene dönmeye çalışırsa (kurtarma manevrası)
önümüzdeki n adımda kara ya da <= 10 m derinlik alanına değmemeli. Böylece "dönülemeyecek" bir yöne girilmez.
Yalnızca ts <= T kayıtları kullanılır (w = son_kayitlar(...) çıktısı).

Dönüş tahmini (DONUS_TAHMINI): dönmekte olan bir gemi düz çizgi varsayımıyla yanlış tahmin edilir (kafa kafaya
karşılaşmada rotasını sürekli değiştiren gemi). Açıkken her geminin dönüş hızı, kendi son iki kaydından (yalnızca
ts <= T, en çok 120 sn önce) bulunur ve gemi düz yola EK olarak bu dönüşle de ileri taşınır; iki tahminin
hangisi daha yakınsa o denetlenir. Yani koruma yalnızca daha temkinli olabilir, kapalıyken davranış değişmez.
"""
import math

import numpy as np
import shapely

from bogaz import ilerlet

PAY_M = (75.0, 90.0, 105.0, 120.0)   # 1..4 adım (30-120 sn) sonrası için en küçük mesafe
BELIRSIZLIK = 0.0   # denendi: 0,1 ve 0,15 daha fazla müdahale -> daha kötü (bkz. README)
TAMPON_DERECE = 40.0 / 111000.0      # kurtarma yolunun yasak alana en yakın mesafesi (~40 m)

DONUS_TAHMINI = False   # kaptan seçimine göre calistir.py ayarlar (guvenli(..., donus=...))
DONUS_MIN = 0.05        # °/sn: bundan yavaş dönen gemi düz gidiyor sayılır (30 sn'de 1,5°)
DONUS_MAX = 0.5         # °/sn: AIS rota gürültüsüne karşı üst sınır (30 sn'de 15°)
DONUS_TOPLAM_MAX = 90.0  # ° : tahmin edilen dönüş en çok bu kadar sürdürülür, sonra düz devam
DONUS_SOG_MIN = 3.0     # kn: yavaş gemilerin AIS rotası güvenilmez, dönüş hesaplanmaz


def _yerel(lat, lon, lat0, lon0):
    R = 6371008.8
    return (np.radians(np.asarray(lon) - lon0) * R * np.cos(np.radians(lat0)),
            np.radians(np.asarray(lat) - lat0) * R)


def donus_hizlari(w, gecmis):
    """Her gemi için dönüş hızı (°/sn): son kaydı ile 15-120 sn önceki son geçerli kaydı arasındaki rota farkı.
    gecmis yalnızca ts <= T kayıtlarıdır (calistir.py'de searchsorted ile kesilmiş trafik)."""
    om = np.zeros(len(w))
    if gecmis is None or not len(w):
        return om
    g = gecmis[(gecmis["ts"] >= float(w["ts"].min()) - 120.0) & gecmis["track_id"].isin(w["track_id"].values)
               & (gecmis["sog"] >= DONUS_SOG_MIN) & (gecmis["sog"] < 102.2) & (gecmis["cog"] < 360.0)]
    if not len(g):
        return om
    son = w[["track_id", "ts", "cog", "sog"]].reset_index(drop=True).reset_index().rename(columns={"index": "i"})
    m = son.merge(g[["track_id", "ts", "cog"]], on="track_id", suffixes=("", "_o"))
    m = m[(m["ts_o"] <= m["ts"] - 15.0) & (m["ts_o"] >= m["ts"] - 120.0) & (m["sog"] >= DONUS_SOG_MIN)]
    if not len(m):
        return om
    m = m.sort_values(["i", "ts_o"], kind="mergesort").drop_duplicates("i", keep="last")
    hiz = ((m["cog"].values - m["cog_o"].values + 180.0) % 360.0 - 180.0) / (m["ts"].values - m["ts_o"].values)
    om[m["i"].values] = np.clip(hiz, -DONUS_MAX, DONUS_MAX)
    return om


def _donerek(lat, lon, cog, v, om, tau):
    """Sabit hız v (m/s), başlangıç rotası cog (°), dönüş hızı om (°/sn) ile tau sn sonraki konum (yerel düzlem)."""
    R = 6371008.8
    tt = np.minimum(tau, DONUS_TOPLAM_MAX / np.abs(om))          # dönüşün süreceği süre
    a0, w_ = np.radians(cog), np.radians(om)
    a1 = a0 + w_ * tt
    dx = v / w_ * (np.cos(a0) - np.cos(a1)) + v * (tau - tt) * np.sin(a1)   # doğu
    dy = v / w_ * (np.sin(a1) - np.sin(a0)) + v * (tau - tt) * np.cos(a1)   # kuzey
    return lat + np.degrees(dy / R), lon + np.degrees(dx / (R * np.cos(np.radians(lat))))


def _trafik_konumlari(w, T, dt, n, om=None):
    if not len(w):
        return None
    out = []
    don = None if om is None else np.abs(om) >= DONUS_MIN
    for j in range(1, n + 1):
        la, lo = ilerlet(w["lat"].values, w["lon"].values, w["cog"].values, w["sog"].values,
                         T + j * dt - w["ts"].values.astype(float))
        la, lo, v = np.asarray(la, float), np.asarray(lo, float), w["sog"].values.astype(float) * 1852.0 / 3600.0
        if don is not None and don.any():   # dönen gemiler için ikinci (dönerek) tahmin eklenir
            tau = T + j * dt - w["ts"].values[don].astype(float)
            la2, lo2 = _donerek(w["lat"].values[don].astype(float), w["lon"].values[don].astype(float),
                                w["cog"].values[don].astype(float), v[don], om[don], tau)
            la, lo, v = np.concatenate([la, la2]), np.concatenate([lo, lo2]), np.concatenate([v, v[don]])
        out.append((la, lo, v))
    return out


def _pay(j):
    """j. adım (j*30 sn) sonrası için en küçük mesafe; 4. adımdan sonra adım başına 15 m artar."""
    return PAY_M[j - 1] if j <= len(PAY_M) else PAY_M[-1] + 15.0 * (j - len(PAY_M))


def _aday_degerlendir(durum, rota, hiz, trf, dt, n, harita, eksen, rmax, devam="eksen", n_kara=None):
    """(en kötü pay fazlası, ilk adım yasak alana değiyor mu, sonraki yol yasak alana yakın mı, yolun yasak alana
    uzaklığı (derece; yalnızca yakınsa hesaplanır, değilse inf)).
    devam: ilk adımdan sonra varsayılan manevra. 'eksen': eksene dön (örnek kaptanın kuralı); 'tut': rotayı koru;
    'don': ilk adımdaki dönüşü bir adım daha sürdür, sonra rotayı koru. Hepsi fizik sınırı içinde.
    n_kara: yasak alan denetiminin ufku (adım); verilmezse n. Trafik yalnızca ilk n adımda denetlenir."""
    lat, lon, cog = durum["lat"], durum["lon"], rota
    d1 = max(-rmax, min(rmax, (rota - float(durum["cog"]) + 180) % 360 - 180))
    pts, worst = [(lon, lat)], np.inf
    for j in range(1, max(n, n_kara or n) + 1):
        if j > 1:
            if devam == "eksen":
                _, e, yon = eksen.s_e(lat, lon)
                hedef = (float(yon[0]) - math.degrees(math.atan(float(e[0]) / 300.0))) % 360
                cog = (cog + max(-rmax, min(rmax, (hedef - cog + 180) % 360 - 180))) % 360
            elif devam == "don" and j == 2:
                cog = (cog + d1) % 360
        lat, lon = ilerlet(lat, lon, cog, hiz, dt)
        lat, lon = float(lat), float(lon)
        pts.append((lon, lat))
        if trf is not None and j <= n:
            x, y = _yerel(trf[j - 1][0], trf[j - 1][1], lat, lon)
            # rota değiştirebilecek gemiler için belirsizlik payı: kendi hızıyla gideceği yolun %25'i
            belirsiz = BELIRSIZLIK * trf[j - 1][2] * (j * dt)
            worst = min(worst, float(np.min(np.hypot(x, y) - _pay(j) - belirsiz)) if len(x) else np.inf)
    s1 = shapely.linestrings([pts[0], pts[1]])
    k1 = bool(shapely.intersects(harita.kara, s1) or shapely.intersects(harita.sig_su, s1))
    rest = shapely.linestrings(pts[1:])
    k2 = bool(shapely.dwithin(harita.kara, rest, TAMPON_DERECE) or shapely.dwithin(harita.sig_su, rest, TAMPON_DERECE))
    uzak = min(float(shapely.distance(harita.kara, rest)), float(shapely.distance(harita.sig_su, rest))) if k2 else np.inf
    return worst, k1, k2, uzak


def _en_iyi_devam(durum, rota, hiz, trf, dt, n, harita, eksen, rmax, devamlar, n_kara=None, kara_mesafe=False):
    """Adayın değeri: (k1, k2, -kara uzaklığı, ihlal var mı, ihlal miktarı, worst). Küçük olan iyidir.
    Kurtarılabilirlik (k2) her zaman 'eksen' devamıyla ölçülür: rotayı korumak 2 dk karaya değmese bile sonrasında
    dönecek yer bırakmayabilir. Trafik payı ise yasak alana yaklaşmayan devamların en iyisiyle ölçülür.
    kara_mesafe: hiçbir seçenek kurtarılabilir değilse yasak alana en uzak kalan seçenek yeğlenir."""
    w, a1, a2, uzak = _aday_degerlendir(durum, rota, hiz, trf, dt, n, harita, eksen, rmax, "eksen", n_kara)
    for dv in devamlar:
        if dv == "eksen" or w >= 0:
            continue
        w2, _, b2, _ = _aday_degerlendir(durum, rota, hiz, trf, dt, n, harita, eksen, rmax, dv, n_kara)
        if not b2:
            w = max(w, w2)
    kara = -uzak if (kara_mesafe and a2) else 0.0
    return (int(a1), int(a2), kara, 0 if w >= 0 else 1, 0.0 if w >= 0 else -min(w, 1e6), w)


def guvenli(durum, rota, hiz, w, f, dt, harita, eksen, n=4, gecmis=None, donus=None, devamlar=("eksen",),
            bellek=None, n_kara=None, kara_mesafe=False, sancak=0.0):
    """Önerilen (rota, hiz) güvenliyse aynen döner; değilse fizik sınırları içindeki en yakın güvenli seçenek.
    Öncelik: karaya oturmamak > kurtarılabilir kalmak > trafik payı > modele yakınlık.
    gecmis: ts <= T trafik kayıtları (dönüş tahmini için); donus: None ise DONUS_TAHMINI kullanılır.
    devamlar: adayın ardından denenecek manevralar (biri güvenliyse aday güvenli sayılır).
    bellek: verilirse kaçış tarafı birkaç adım hatırlanır, ters tarafa geçiş pahalı olur (kararsız gidip gelmeyi önler).
    n_kara: yasak alan denetiminin ufku (adım, >= n). kara_mesafe: bkz. _en_iyi_devam.
    sancak: iskeleye (sola) kaçışın ek maliyeti (COLREG: karşılaşmada sancağa dönülür; kuzeye giden gemi için
    iskele, karşı şerit ve Avrupa kıyısı demektir).
    Varsayılan değerlerle eski davranışın aynısıdır."""
    rmax, vmax = f["rota_degisim_max_derece"], f["hiz_degisim_max_kn"]
    donus = DONUS_TAHMINI if donus is None else donus
    om = donus_hizlari(w, gecmis) if donus and gecmis is not None else None
    trf = _trafik_konumlari(w, float(durum["ts"]), dt, n, om)
    ek = dict(n_kara=n_kara, kara_mesafe=kara_mesafe)
    k = _en_iyi_devam(durum, rota, hiz, trf, dt, n, harita, eksen, rmax, devamlar, **ek)
    taraf = 0
    if bellek is not None and bellek.get("sure", 0) > 0:
        taraf = bellek["taraf"]
    if (k[0], k[1], k[3]) == (0, 0, 0):
        if bellek is not None:
            bellek["sure"] = max(0, bellek.get("sure", 0) - 1)
        return rota, hiz
    c0, v0 = float(durum["cog"]), float(durum["sog"])
    best, best_key = (rota, hiz), None
    for kc in np.linspace(-1, 1, 13):
        c = (c0 + kc * rmax) % 360
        for kv in np.linspace(-1, 1, 5):
            v = float(np.clip(v0 + kv * vmax, f["sog_min_kn"], f["sog_max_kn"]))
            a1, a2, kara, ihlal, miktar, _ = _en_iyi_devam(durum, c, v, trf, dt, n, harita, eksen, rmax, devamlar, **ek)
            sapma = ((c - rota + 180) % 360) - 180
            maliyet = 2.0 * abs(sapma) / rmax + abs(v - hiz) / max(vmax, 1e-6)
            if taraf and sapma * taraf < -1.0:
                maliyet += 3.0
            if sancak and sapma < -1.0:
                maliyet += sancak * abs(sapma) / rmax
            key = (a1, a2, kara, ihlal, miktar, maliyet)
            if best_key is None or key < best_key:
                best, best_key = (c, v), key
    if bellek is not None:
        sapma = ((best[0] - rota + 180) % 360) - 180
        if abs(sapma) > 1.0:
            bellek["taraf"], bellek["sure"] = (1 if sapma > 0 else -1), 4
        else:
            bellek["sure"] = max(0, bellek.get("sure", 0) - 1)
    return best
