"""CPA / TCPA (en yakın geçiş mesafesi ve zamanı), sabit hız varsayımıyla, vektörel."""
import numpy as np

from .geo import KN


def velocity(sog_kn, cog_deg):
    c = np.radians(cog_deg)
    v = np.asarray(sog_kn) * KN
    return v * np.sin(c), v * np.cos(c)


def cpa_tcpa(x0, y0, vx0, vy0, x, y, vx, vy):
    """Bizim gemi (x0,y0,vx0,vy0) ile hedefler (diziler). Döner: cpa (m), tcpa (s; geçmişse negatif)."""
    rx, ry = np.asarray(x) - x0, np.asarray(y) - y0
    wx, wy = np.asarray(vx) - vx0, np.asarray(vy) - vy0
    w2 = wx * wx + wy * wy
    with np.errstate(invalid="ignore", divide="ignore"):
        tcpa = np.where(w2 > 1e-6, -(rx * wx + ry * wy) / w2, 0.0)
    cx, cy = rx + wx * tcpa, ry + wy * tcpa
    return np.hypot(cx, cy), tcpa


class RiskAssessor:
    """Anlık risk puanı (0-100) ve bileşenleri.

    collision : max_i  w_i · exp(-max(DCPA_i - D0_i, 0) / D_SCALE) · exp(-max(TCPA_i, 0) / T_SCALE)
                (TCPA<0 ise -uzaklaşıyor- DCPA yerine şimdiki gövde mesafesi, TCPA=0)
                D0_i = gövdeler için pay ((L+Lo)/2),  w: büyük gemi 1.0, küçük tekne 0.4
    grounding : gerçek kaptanların %0.5-99.5 şerit zarfı + 50 m kenarına yanal pay (harita gelince derinlik/UKC)
    speed     : o noktadaki gerçek kaptan hızlarının %90'ını aşma, ya da 4 kn altı (dümen tutmaz)
    maneuver  : |ROT| / dönüş sınırı > 0.7
    toplam    = 100 · (1 - Π(1 - w_k · r_k))   ağırlıklar: çarpışma 1, karaya 1, hız 0.5, manevra 0.5
    """
    D_SCALE, T_SCALE = 150.0, 360.0   # gerçek kaptanların %90'ı çarpışma bileşeninde <30 kalacak şekilde
    W = {"collision": 1.0, "grounding": 1.0, "speed": 0.5, "maneuver": 0.5}
    LANE_BUFFER = 50.0   # şerit zarfı: gerçek kaptanların %0.5-%99.5'i + 50 m (harita gelene kadar vekil)

    def __init__(self, centerline, prof_s, v_hi, lane_lo, lane_hi, ship, model):
        self.cl, self.ps, self.v_hi = centerline, np.asarray(prof_s), np.asarray(v_hi)
        self.lo, self.hi = np.asarray(lane_lo), np.asarray(lane_hi)
        self.ship, self.model = ship, model

    def targets(self, own, snap, max_range=6000):
        if len(snap["x"]) == 0:
            return {}
        dist = np.hypot(snap["x"] - own.x, snap["y"] - own.y)
        m = dist < max_range
        if not m.any():
            return {}
        vx0, vy0 = velocity(own.sog, own.cog)
        vx, vy = velocity(snap["sog"][m], snap["cog"][m])
        cpa, tcpa = cpa_tcpa(own.x, own.y, vx0, vy0, snap["x"][m], snap["y"][m], vx, vy)
        brg = (np.degrees(np.arctan2(snap["x"][m] - own.x, snap["y"][m] - own.y)) - own.heading) % 360
        pad = (self.ship.length + snap["L"][m]) / 2
        eff = np.where(tcpa > 0, cpa, dist[m])
        r = np.exp(-np.maximum(eff - pad, 0) / self.D_SCALE) * np.exp(-np.maximum(tcpa, 0) / self.T_SCALE)
        r = r * np.where(snap["large"][m].astype(bool), 1.0, 0.4)
        return {"id": snap["id"][m], "range": dist[m], "bearing": brg, "cpa": cpa, "tcpa": tcpa, "risk": r,
                "large": snap["large"][m]}

    def assess(self, own, snap, s, d):
        tg = self.targets(own, snap)
        col = float(tg["risk"].max()) if len(tg) and len(tg["risk"]) else 0.0
        lo = float(np.interp(s, self.ps, self.lo)); hi = float(np.interp(s, self.ps, self.hi))
        margin = min(d - lo, hi - d) - self.ship.beam / 2 + self.LANE_BUFFER
        gnd = float(np.clip(1 - margin / 60.0, 0, 1))
        vhi = float(np.interp(s, self.ps, self.v_hi))
        spd = float(np.clip(max((own.sog - vhi) / 2.0, (4.0 - own.sog) / 2.0), 0, 1))
        man = float(np.clip((abs(own.rot) / self.model.rot_limit(own.sog) - 0.7) / 0.3, 0, 1))
        comp = {"collision": col, "grounding": gnd, "speed": spd, "maneuver": man}
        total = 100 * (1 - np.prod([1 - self.W[k] * v for k, v in comp.items()]))
        out = {"risk": float(total), **{f"risk_{k}": 100 * v for k, v in comp.items()}}
        if len(tg) and len(tg["risk"]):
            j = int(np.argmax(tg["risk"]))
            out.update(risk_target=int(tg["id"][j]), risk_target_cpa=float(tg["cpa"][j]),
                       risk_target_tcpa=float(tg["tcpa"][j]), risk_target_range=float(tg["range"][j]))
        return out


def risk_level(r):
    return "yüksek" if r >= 60 else ("orta" if r >= 30 else "düşük")
