"""Güvenlik katmanı: örneklemeli model öngörülü kontrol (sampling MPC).

Her karar anında (hız, yanal ofset) aday çiftleri için kendi gemimizin ve diğer gemilerin
önümüzdeki 8 dakikası orta hat çerçevesinde (s, d) öngörülür:
  - kendi gemi: hız ivme sınırıyla adaya yaklaşır; yanal konum ~6°'lik açıyla ofsete kayar
  - şeride paralel giden gemiler: s boyunca kendi hızıyla, d sabit
  - kesişen gemiler: x-y'de sabit hız, sonra orta hatta izdüşüm
Maliyet = öneriden (davranış klonlama) sapma + güvenlik ihlali (gemi etrafında elips) + şerit dışı.
En düşük maliyetli aday seçilir. Böylece "kaptan önerir, güvenlik katmanı denetler".
"""
import numpy as np

from .geo import KN, wrap180

H_S, STEP_S = 480.0, 10.0
SPEED_DELTAS = np.array([-4, -3, -2, -1, -0.5, 0, 0.5, 1.0])
OFFSET_DELTAS = np.array([-150, -100, -60, -30, 0, 30, 60, 100, 150.0])


class SafetyFilter:
    def __init__(self, centerline, prof_s, d_ref, lane_lo, lane_hi, length, beam, acc_kn_min, dec_kn_min,
                 v_min=4.0, v_max=14.0, w_safety=300.0):
        self.cl = centerline
        self.ps, self.d_ref = np.asarray(prof_s), np.asarray(d_ref)
        self.lo, self.hi = np.asarray(lane_lo), np.asarray(lane_hi)
        self.L, self.B = length, beam
        self.acc, self.dec = acc_kn_min / 60.0, dec_kn_min / 60.0
        self.v_min, self.v_max, self.W = v_min, v_max, w_safety
        self.tk = np.arange(STEP_S, H_S + 1, STEP_S)
        self.tw = np.exp(-self.tk / 300.0)

    def _targets(self, snap, x, y):
        dist = np.hypot(snap["x"] - x, snap["y"] - y)
        large = snap["large"].astype(bool)
        m = (large & (dist < 4000)) | (~large & (snap["sog"] > 1.0) & (dist < 1500))
        if not m.any():
            return None
        X, Y, H, V, C, Lo, Bo, lg = (snap[k][m] for k in ("x", "y", "heading", "sog", "cog", "L", "B", "large"))
        so, do = self.cl.project(X, Y)
        rel_s = wrap180(H - self.cl.heading_at(so))           # işaretli: + sancağa doğru gidiyor
        rel = np.abs(rel_s)
        aligned = (rel < 35) | (rel > 145)
        S = so[:, None] + (V * np.cos(np.radians(rel)) * KN)[:, None] * self.tk[None, :]
        # yanal kayma: v·sin(Δψ), 2 dk zaman sabitiyle sönümlenen (virajlarda yönelim gürültüsünü sınırlar)
        v_lat = V * KN * np.sin(np.radians(rel_s))
        D = do[:, None] + v_lat[:, None] * 120.0 * (1 - np.exp(-self.tk[None, :] / 120.0))
        if (~aligned).any():
            i = np.where(~aligned)[0]
            c = np.radians(C[i])
            px = X[i, None] + (V[i] * KN * np.sin(c))[:, None] * self.tk[None, :]
            py = Y[i, None] + (V[i] * KN * np.cos(c))[:, None] * self.tk[None, :]
            ss, dd = self.cl.project(px.ravel(), py.ravel())
            S[i], D[i] = ss.reshape(px.shape), dd.reshape(px.shape)
        lg = lg.astype(bool)
        # güvenlik elipsi yarıçapları (gövdeler arası açıklık, m)
        Rs = np.where(lg, np.maximum(1.5 * self.L, 250.0), 0.5 * self.L + 50.0)
        # yanal pay gemi boyuyla büyür: büyük gemiler virajda yoldan daha çok sapar (0.3 doğrulaması)
        Rd = np.where(lg, 80.0 + 0.25 * self.L, 30.0)
        w = np.where(lg, 1.0, 0.3)
        return S, D, Lo, Bo, Rs, Rd, w, aligned

    def choose(self, s, d, v, off_prev, v_bc, off_bc, snap, x, y):
        vc = np.clip(v_bc + SPEED_DELTAS, self.v_min, self.v_max)
        oc = off_bc + OFFSET_DELTAS
        VC, OC = np.meshgrid(vc, oc, indexing="ij")
        VC, OC = VC.ravel(), OC.ravel()
        # kendi gemi öngörüsü (aday x zaman)
        dv = VC[:, None] - v
        rate = np.where(dv > 0, self.acc, self.dec)
        vt = v + np.sign(dv) * np.minimum(np.abs(dv), rate * self.tk[None, :])
        St = s + np.cumsum(vt * KN * STEP_S, axis=1)
        d_tgt = np.interp(St, self.ps, self.d_ref) + OC[:, None]
        lat = np.maximum(v, 2.0) * KN * np.sin(np.radians(6.0)) * self.tk[None, :]
        Dt = d + np.clip(d_tgt - d, -lat, lat)
        # şerit (gerçek kaptanların kullandığı alan) dışı cezası
        lo = np.interp(St, self.ps, self.lo) + self.B / 2
        hi = np.interp(St, self.ps, self.hi) - self.B / 2
        lane_pen = ((np.maximum(lo - Dt, 0) + np.maximum(Dt - hi, 0)) / 30.0) ** 2
        cost = ((VC - v_bc) / 1.0) ** 2 + ((OC - off_bc) / 50.0) ** 2 + 0.3 * ((OC - off_prev) / 50.0) ** 2
        cost = cost + 5.0 * (lane_pen * self.tw).sum(1)
        info = {"n_targets": 0, "min_q": np.inf}
        tg = self._targets(snap, x, y)
        if tg is not None:
            S, D, Lo, Bo, Rs, Rd, w, aligned = tg
            cs = np.abs(St[:, None, :] - S[None]) - (self.L + Lo)[None, :, None] / 2
            cd = np.abs(Dt[:, None, :] - D[None]) - (self.B + Bo)[None, :, None] / 2
            q = np.hypot(np.maximum(cs, 0) / Rs[None, :, None], np.maximum(cd, 0) / Rd[None, :, None])
            q = np.where((cs < 0) & (cd < 0), 0.0, q)
            viol = (np.maximum(1 - q, 0) ** 2) * w[None, :, None] * self.tw[None, None, :]
            cost = cost + self.W * viol.sum((1, 2))
            info = {"n_targets": int(len(Lo))}
        k = int(np.argmin(cost))
        k0 = int(np.argmin(np.abs(VC - v_bc) + np.abs(OC - off_bc)))
        info.update(intervened=bool(abs(VC[k] - v_bc) > 0.25 or abs(OC[k] - off_bc) > 15),
                    cost=float(cost[k]), cost_bc=float(cost[k0]))
        return float(VC[k]), float(OC[k]), info
