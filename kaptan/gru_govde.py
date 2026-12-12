"""GRU + gövde koruması: gru_bridge'in kararına gemi boyutlarını gören ek bir denetçi.

Neden: gru_bridge'in güvenlik katmanı gemileri nokta (merkez) kabul eder ve merkezler arası
~115 m'yi korur. 254 m'lik tanker yanındaki gemiyle paralel giderken merkezler 110-150 m
uzaktayken gövdeler üst üste binebiliyor (ör. final_11 #2681).

Akış her adımda aynıdır; yalnızca 3. adım eklenir:
  1. GRU (gru_bridge.model.Captain, ağırlık/normalizasyon/özellikler değişmeden) öneri verir
  2. gru_bridge.engine.command: fizik sınırları + kendi güvenlik katmanı (değişmeden)
  3. gövde denetçisi: komutla 4 dk boyunca sabit gidilirse herhangi bir gövdeyle boşluk
     PAY_M'nin altına iniyor mu? İniyorsa aynı fizik sınırları içindeki rota/hız adayları
     arasından, gövde boşluğunu koruyup 2. adımdaki komuttan en az sapanı seçer.
  4. durum gru_bridge.bogaz.ilerlet ile ilerletilir (ayrı bir hareket hesabı yok).
Trafik yalnızca ts <= T kayıtlarından (gru_bridge.engine.contacts) gelir.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAY_M = 50.0                   # hedeflenen en küçük gövde-gövde boşluğu (m)
UFUK_SN = 240                  # ileri bakış
W_SOG = 20.0                   # hız sapmasının maliyeti (açık senaryolarda seçildi; finallere bakılmadı)
ADIM_SN = 5                    # ileri bakış örnekleme aralığı (sn)
ON_ELEME_M = 3000.0            # bu mesafeden uzak gemiler hesaba girmez
KARA_PAY_M = 80.0              # merkez izinin kara / 10 m'den sığ suya yaklaşabileceği en küçük mesafe
KARA_UFUK_SN = 120
_R = 6371008.8
_HARITA = {}


def _yasak(lat0):
    """Resmi kontroldeki yasak alan (kara ∪ 10 m'den sığ) yerel metrik düzlemde: x = doğu, y = kuzey (m)."""
    if "g" not in _HARITA:
        import shapely, sys
        kok = Path(__file__).resolve().parent.parent / "teslim"
        sys.path.insert(0, str(kok / "kod"))
        from harita_kontrol import HaritaKontrol
        h = HaritaKontrol(kok / "veri")
        k = np.radians(1) * _R
        c = np.cos(np.radians(41.1))
        g = shapely.union(h.kara, h.sig_su)
        _HARITA["g"] = shapely.transform(g, lambda xy: xy * np.array([k * c, k]))
        _HARITA["k"], _HARITA["c"] = k, c
    return _HARITA["g"], _HARITA["k"], _HARITA["c"]


def land_cost(state, turns, knots):
    """Aday rota/hızlar için kara cezası: 30 sn'lik adım yasak alana değerse çok büyük,
    sonraki 2 dakikada KARA_PAY_M'den yakına girerse karesel ceza."""
    import shapely
    from gru_bridge.model import velocity
    g, k, c = _yasak(state["lat"])
    ox, oy = state["lon"] * k * c, state["lat"] * k
    yakin = shapely.clip_by_rect(g, ox - 3000, oy - 3000, ox + 3000, oy + 3000)
    if yakin.is_empty:
        return np.zeros(len(turns))
    shapely.prepare(yakin)
    v = velocity(state["cog"] + turns, knots)                                  # (C,2)
    seg = shapely.linestrings(np.stack([np.tile([ox, oy], (len(turns), 1)), [ox, oy] + v * 30.0], 1))
    cost = np.where(shapely.intersects(yakin, seg), 1e9, 0.0)
    times = np.arange(10, KARA_UFUK_SN + 1, 10, dtype=float)
    pts = np.array([ox, oy]) + v[:, None, :] * times[None, :, None]
    d = shapely.distance(yakin, shapely.points(pts.reshape(-1, 2))).reshape(len(turns), len(times))
    return cost + 1e3 * (np.maximum(0, KARA_PAY_M - d) ** 2).sum(1)


def _dims(ships):
    """AIS boyutu eksikse görüntüleyicideki varsayılanlar (yük/yolcu/tanker 100x16, diğer 30x8)."""
    st = pd.to_numeric(ships["ship_type"], errors="coerce").to_numpy(float) if "ship_type" in ships else np.full(len(ships), np.nan)
    L = pd.to_numeric(ships["length_m"], errors="coerce").to_numpy(float) if "length_m" in ships else np.full(len(ships), np.nan)
    B = pd.to_numeric(ships["beam_m"], errors="coerce").to_numpy(float) if "beam_m" in ships else np.full(len(ships), np.nan)
    merchant = (st >= 60) & (st < 90)
    L = np.where(L > 0, L, np.where(merchant, 100.0, 30.0))
    B = np.where(B > 0, B, np.where(merchant, 16.0, np.maximum(L / 6.5, 8.0)))
    hd = pd.to_numeric(ships["heading"], errors="coerce").to_numpy(float) if "heading" in ships else np.full(len(ships), np.nan)
    cog = ships["cog"].to_numpy(float)
    hd = np.where(np.isfinite(hd) & (hd >= 0) & (hd < 360), hd, cog)
    return L, B, hd


def _corners(cx, cy, L, B, hdg):
    """(...,) dizilerinden (..., 4, 2) dikdörtgen köşeleri; x doğu, y kuzey, hdg kuzeyden saat yönü."""
    a = np.radians(hdg)
    f = np.stack([np.sin(a), np.cos(a)], -1)
    r = np.stack([np.cos(a), -np.sin(a)], -1)
    c = np.stack([cx, cy], -1)
    l, b = (L / 2)[..., None], (B / 2)[..., None]
    return np.stack([c + f * l + r * b, c + f * l - r * b, c - f * l - r * b, c - f * l + r * b], -2)


def _gap(P, Q):
    """İki dışbükey dörtgen (...,4,2) arası en kısa mesafe; çakışıyorsa 0."""
    sep = np.zeros(P.shape[:-2], bool)
    for R in (P, Q):
        e = np.roll(R, -1, axis=-2) - R
        n = np.stack([e[..., 1], -e[..., 0]], -1)                   # (...,4,2)
        pp = np.einsum("...kd,...jd->...kj", n, P)                   # (...,4 eksen,4 köşe)
        qq = np.einsum("...kd,...jd->...kj", n, Q)
        sep |= ((pp.max(-1) < qq.min(-1)) | (qq.max(-1) < pp.min(-1))).any(-1)

    def pt_seg(V, S):
        a, b = S, np.roll(S, -1, axis=-2)
        ab = b - a
        v = V[..., :, None, :]
        t = np.clip(((v - a[..., None, :, :]) * ab[..., None, :, :]).sum(-1) / np.maximum((ab * ab).sum(-1)[..., None, :], 1e-9), 0, 1)
        proj = a[..., None, :, :] + t[..., None] * ab[..., None, :, :]
        return np.linalg.norm(v - proj, axis=-1).min((-1, -2))

    d = np.minimum(pt_seg(P, Q), pt_seg(Q, P))
    return np.where(sep, d, 0.0)


def hull_clearance(turns, knots, state_cog, own_L, own_B, pos, speed, L, B, hd, times):
    """Adaylar (C,) için gelecekteki en küçük gövde boşluğu ve zaman profili (C, T)."""
    from gru_bridge.model import velocity
    own_v = velocity(state_cog + turns, knots)                               # (C,2) m/s
    T = times[None, None, :, None]
    own_p = own_v[:, None, None, :] * T                                      # (C,1,T,2)
    tgt_p = pos[None, :, None, :] + speed[None, :, None, :] * T              # (1,N,T,2)
    C, N, K = len(turns), len(pos), len(times)
    oc = _corners(np.broadcast_to(own_p[..., 0], (C, N, K)), np.broadcast_to(own_p[..., 1], (C, N, K)),
                  np.full((C, N, K), own_L), np.full((C, N, K), own_B),
                  np.broadcast_to((state_cog + turns)[:, None, None], (C, N, K)))
    tc = _corners(np.broadcast_to(tgt_p[..., 0], (C, N, K)), np.broadcast_to(tgt_p[..., 1], (C, N, K)),
                  np.broadcast_to(L[None, :, None], (C, N, K)), np.broadcast_to(B[None, :, None], (C, N, K)),
                  np.broadcast_to(hd[None, :, None], (C, N, K)))
    return _gap(oc, tc).min(1)                                               # (C,T)


def guard(state, cog, sog, ship, ships, pos, speed, fizik, pay=PAY_M, ufuk=UFUK_SN, w_sog=W_SOG):
    """gru_bridge komutunu (cog, sog) gövde boşluğuna göre denetle. (cog, sog, müdahale_mi, öngörülen_boşluk)"""
    if not len(pos):
        return cog, sog, False, None
    keep = np.linalg.norm(pos, axis=1) < ON_ELEME_M
    if not keep.any():
        return cog, sog, False, None
    L, B, hd = (a[keep] for a in _dims(ships))
    pos, speed = pos[keep], speed[keep]
    times = np.arange(ADIM_SN, ufuk + 1, ADIM_SN, dtype=float)
    delta = (cog - state["cog"] + 180) % 360 - 180
    base = hull_clearance(np.array([delta]), np.array([sog]), state["cog"], ship["length_m"], ship["beam_m"],
                          pos, speed, L, B, hd, times)[0]
    if base.min() >= pay:
        return cog, sog, False, float(base.min())
    turn, change = fizik["rota_degisim_max_derece"], fizik["hiz_degisim_max_kn"]
    lo = max(fizik["sog_min_kn"], state["sog"] - change)
    hi = min(fizik["sog_max_kn"], state["sog"] + change)
    turns, knots = np.meshgrid(np.r_[delta, np.linspace(-turn, turn, 31)], np.r_[sog, np.linspace(lo, hi, 5)])
    turns, knots = turns.ravel(), knots.ravel()
    prof = hull_clearance(turns, knots, state["cog"], ship["length_m"], ship["beam_m"], pos, speed, L, B, hd, times)
    w = np.exp(-times / 120.0)                                                # yakın gelecek daha önemli
    cost = 1e3 * (np.maximum(0, pay - prof) ** 2 @ w)
    cost += land_cost(state, turns, knots)
    cost += (turns - delta) ** 2 + w_sog * (knots - sog) ** 2 + 3 * np.maximum(0, np.abs(turns - delta) - 7) ** 2
    i = int(cost.argmin())
    new_cog = round(float((state["cog"] + turns[i]) % 360), 6) % 360
    new_sog = round(float(knots[i]), 6)
    changed = abs((new_cog - cog + 180) % 360 - 180) > 1e-6 or abs(new_sog - sog) > 1e-6
    return new_cog, new_sog, changed, float(prof[i].min())


def frames(path, version="v2", **ayar):
    """gru_bridge.engine.frames ile aynı kare biçimi; karara 'bridge_cog/bridge_sog' (gövde denetçisinden
    önceki komut), kareye 'hull' bilgisi eklenir."""
    from gru_bridge.bogaz import ilerlet
    from gru_bridge.engine import command, contacts
    from gru_bridge.model import Captain
    if version not in ("v1", "v2"):
        raise ValueError("Choose v1 or v2")
    scenario = json.loads(Path(path).read_text(encoding="utf-8"))
    dt = scenario["adim_sn"]
    state = dict(scenario["baslangic"], t=0)
    captain = Captain(scenario["gemi"], state["sog"], version)
    tr = pd.DataFrame(scenario["trafik"])
    tr = tr[(tr.lat.abs() <= 90) & (tr.lon.abs() <= 180)].sort_values("ts", kind="stable")
    end = scenario["t0_ts"] + scenario["bitis"]["max_sure_sn"]
    gemi, fizik = scenario["gemi"], scenario["fizik"]
    scenario.pop("gercek_iz", None)                 # gerçek iz hiçbir hesaba girmez
    cpa_ayar = scenario["cpa_kontrol"]
    while True:
        rows, pos, speed, ships, lat, lon = contacts(state, tr, cpa_ayar)
        traffic = []
        for i, ship in enumerate(ships.itertuples(index=False)):
            item = dict(track_id=rows[i][1], lat=float(lat[i]), lon=float(lon[i]), cog=float(ship.cog),
                        sog=float(ship.sog), cpa_nm=float(rows[i][2]), tcpa_sn=float(rows[i][3]), source_ts=int(ship.ts))
            for key in ("heading", "length_m", "beam_m", "draft_m", "ship_type"):
                value = getattr(ship, key, None)
                item[key] = None if pd.isna(value) else float(value)
            traffic.append(item)
        arrived = state["lat"] >= scenario["bitis"]["cikis_enlemi"]
        done = arrived or state["ts"] + dt > end
        decision, hull = None, None
        if not done:
            bcog, bsog = command(state, captain, fizik, pos, speed, dt)
            cog, sog, hit, gap = guard(state, bcog, bsog, gemi, ships, pos, speed, fizik, **ayar)
            decision = dict(captain.last, bridge_cog=bcog, bridge_sog=bsog, final_cog=cog, final_sog=sog)
            hull = dict(intervened=bool(hit), predicted_gap_m=gap)
        yield dict(scenario=scenario["senaryo_id"], model=version, elapsed_s=state["ts"] - scenario["t0_ts"], dt=dt,
                   ship=gemi, state=state.copy(), traffic=traffic, decision=decision, done=done, arrived=arrived, hull=hull)
        if done:
            break
        next_lat, next_lon = ilerlet(state["lat"], state["lon"], cog, sog, dt)
        state = dict(t=state["t"] + 1, ts=state["ts"] + dt, lat=next_lat, lon=next_lon, cog=cog, sog=sog)

