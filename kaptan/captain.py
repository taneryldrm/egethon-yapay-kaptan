"""Kaptanlar. Her kaptan:  reset(ship, own, env)  ve  act(t, own, traffic) -> (rot_cmd, sog_cmd, info)

ProfileCaptain (v0): benzer gemilerin gerçek geçişlerinden (kNN) çıkan yolu ve hız profilini
takip eder; trafiğe tepki vermez. Trafik tepkisi 0.5'te eklenecek.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .geo import Centerline, resample_polyline
from .guidance import LOSParams, PathFollower


def _fill(a):
    return pd.Series(a).interpolate(limit_direction="both").values


class ProfileCaptain:
    name = "profile_v0"

    def __init__(self, ref, k=25, los=None):
        self.ref, self.k, self.los = ref, k, los or LOSParams()

    def reset(self, ship, own, env):
        p = self.ref.profile_for(ship.length, ship.draft, ship.beam, k=self.k,
                                 exclude=env.get("exclude_transits"))
        d = gaussian_filter1d(_fill(p["d"]), 3)
        gx, gy = self.ref.centerline.to_xy(p["s"], d)
        ps = np.r_[0, np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))]
        px, py = resample_polyline(gx, gy, 5.0)
        self.path = Centerline(px, py)
        self.v_s, self.v_v = ps, _fill(p["v"])
        self.follower = PathFollower(self.path, ps, self.v_v, ship.length, self.los)
        self.model = env["model"]
        self.profile = p

    def act(self, t, own, traffic):
        rc, vc, s, e = self.follower.command(own, self.model.nomoto_T(own.sog))
        return rc, vc, {"s_path": s, "e_path": e}

    def done(self, own):
        s, _ = self.path.project([own.x], [own.y])
        return float(s[0]) >= self.path.length - 10


class GhostCaptain:
    """Gerçek tankerin AIS izini aynen oynatır (ölçüm doğrulaması / üst sınır için)."""
    name = "ghost"

    def __init__(self, ref=None):
        pass

    def reset(self, ship, own, env):
        from .sim import load_ghost
        g = load_ghost(env["exclude_transits"][0])
        self.t = g.ts.values.astype(float)
        self.x, self.y = g.cx_m.values, g.cy_m.values
        self.h = np.degrees(np.unwrap(np.radians(g.heading_f.values)))
        self.v = g.sog_calc.values
        self.t_end = float(g[g.in_core].ts.max())

    def forced_state(self, own):
        from dataclasses import replace
        t = own.t
        return replace(own, x=float(np.interp(t, self.t, self.x)), y=float(np.interp(t, self.t, self.y)),
                       heading=float(np.interp(t, self.t, self.h) % 360), cog=float(np.interp(t, self.t, self.h) % 360),
                       sog=float(np.interp(t, self.t, self.v)))

    def act(self, t, own, traffic):
        return 0.0, own.sog, {}

    def done(self, own):
        return own.t >= self.t_end


_BC_CACHE = {}

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def _load_bc(model_dir):
    import json
    from pathlib import Path

    import joblib
    md = Path(model_dir)
    if md not in _BC_CACHE:
        meta = json.load(open(md / "folds.json"))
        hz = meta["horizon_s"]
        models = {"full": (joblib.load(md / f"full_y_d_{hz}.joblib"), joblib.load(md / f"full_y_v_{hz}.joblib"))}
        for k in range(5):
            f = md / f"fold{k}_y_d_{hz}.joblib"
            if f.exists():
                models[k] = (joblib.load(f), joblib.load(md / f"fold{k}_y_v_{hz}.joblib"))
        _BC_CACHE[md] = (meta, models)
    return _BC_CACHE[md]


class LearnedCaptain:
    """Davranış klonlama (gerçek kaptan taklidi) + güvenlik katmanı.

    Her `decide_s` saniyede: durum özellikleri -> model 5 dk sonraki yanal konum/hızı önerir ->
    güvenlik katmanı (SafetyFilter) öneriyi denetler/düzeltir -> dümenci uygular.
    Değerlendirmede, senaryonun gerçek gemisini eğitimde GÖRMEMİŞ kat modeli kullanılır.
    """

    def __init__(self, ref, use_bc=True, use_safety=True, decide_s=10.0, bc_every_s=30.0, model_dir=None,
                 bc_gain=1.0):
        from .geo import default_paths
        self.ref, self.use_bc, self.use_safety, self.decide_s = ref, use_bc, use_safety, decide_s
        self.bc_every_s = bc_every_s
        self.bc_gain = bc_gain  # <1: öneriyi referans yola doğru çeker (kapalı döngüde birikimli sapmayı sınırlar)
        self.model_dir = model_dir or (default_paths()["model"] / "bc")
        self.name = {(True, True): "bc_safe", (True, False): "bc", (False, True): "safe"}[(use_bc, use_safety)]
        if use_bc and bc_gain != 1.0:
            self.name += f"_g{bc_gain:g}"

    def reset(self, ship, own, env):
        from .features import FeatureBuilder
        from .reference import lane_bounds, smooth_profile
        from .safety import SafetyFilter
        excl = env.get("exclude_transits")
        if env.get("profile") is not None:          # dışarıdan verilen (ör. durum-farkında) profil
            ps_, self.d_ref, self.v_ref = env["profile"]
            p = {"s": ps_}
        else:
            p = self.ref.profile_for(ship.length, ship.draft, ship.beam, exclude=excl)
            self.d_ref, self.v_ref = smooth_profile(p)
        self.ps = p["s"]
        gx, gy = self.ref.centerline.to_xy(p["s"], self.d_ref)
        ps = np.r_[0, np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))]
        px, py = resample_polyline(gx, gy, 5.0)
        self.path = Centerline(px, py)
        self.follower = PathFollower(self.path, ps, self.v_ref, ship.length, LOSParams())
        self.model = env["model"]
        lo, hi = lane_bounds(self.ref)
        self.fb = FeatureBuilder(self.ref.centerline, p["s"], self.d_ref, self.v_ref, lo, hi, ship.length, ship.draft)
        self.safety = SafetyFilter(self.ref.centerline, p["s"], self.d_ref, lo, hi, ship.length, ship.beam,
                                   ship.acc_max, ship.dec_max)
        self.ship = ship
        if self.use_bc:
            meta, models = _load_bc(self.model_dir)
            fold = meta["folds"].get(excl[0]) if excl else None
            self.bc = models[fold] if fold is not None else models["full"]
            self.horizon = meta["horizon_s"]
        self.t_next, self.offset, self.off_cmd, self.v_cmd = -np.inf, 0.0, 0.0, None
        self.t_bc_next, self.bc_out = -np.inf, (0.0, 0.0)
        self.last = {}

    def _decide(self, own, snap):
        from .features import FEATURES
        f = self.fb.build(own.x, own.y, own.heading, own.cog, own.sog, snap)
        s, d, v = f["s"], f["d"], own.sog
        if self.use_bc:
            if own.t >= self.t_bc_next:
                X = np.array([[f[k] for k in FEATURES]], dtype=float)
                self.bc_out = (float(self.bc[0].predict(X)[0]), float(self.bc[1].predict(X)[0]))
                self.t_bc_next = own.t + self.bc_every_s
            y_d, y_v = self.bc_out
            s_h = s + max(v, 1) * 0.514444 * self.horizon
            off_bc = self.bc_gain * y_d
            v_bc = float(np.interp(s_h, self.ps, self.v_ref)) + self.bc_gain * y_v
        else:
            off_bc = 0.0
            v_bc = float(np.interp(s + max(v, 1) * 0.514444 * 60, self.ps, self.v_ref))
        info = {"off_bc": off_bc, "v_bc": v_bc}
        if self.use_safety:
            v_c, off_c, si = self.safety.choose(s, d, v, self.off_cmd, v_bc, off_bc, snap, own.x, own.y)
            info.update(si)
        else:
            v_c, off_c = v_bc, off_bc
        self.v_cmd, self.off_cmd = v_c, off_c
        self.last = info

    def act(self, t, own, traffic):
        if t >= self.t_next:
            self._decide(own, traffic)
            self.t_next = t + self.decide_s
        # yanal ofseti yumuşak değiştir (en fazla ~6°'lik yan kayma hızı)
        dt = 2.0  # sim adımı
        rate = max(own.sog, 2.0) * 0.514444 * np.sin(np.radians(6.0)) * dt
        self.offset += float(np.clip(self.off_cmd - self.offset, -rate, rate))
        rc, _, s, e = self.follower.command(own, self.model.nomoto_T(own.sog), offset=self.offset)
        return rc, self.v_cmd, {"s_path": s, "e_path": e, "offset": self.offset, "off_cmd": self.off_cmd,
                                "v_cmd": self.v_cmd, "intervened": bool(self.last.get("intervened", False))}

    def done(self, own):
        s, _ = self.path.project([own.x], [own.y])
        return float(s[0]) >= self.path.length - 10
