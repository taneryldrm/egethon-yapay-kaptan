"""Gemi hareket modeli (veriden kalibre edilmiş, kinematik + birinci derece Nomoto).

Durum: x, y (gemi merkezi, m), cog (°), sog (kn), rot (°/dk), heading (°)
Komut: rot_cmd (°/dk), sog_cmd (kn)

  rot' = clip((clip(rot_cmd, ±V/R_min) - rot) / T,  ±rot_acc_max)      T = T'·L/V (Nomoto)
  sog' = clip((sog_cmd - sog) / tau_v,  -dec_max, +acc_max)
  cog' = rot ;  x' = V sin(cog) ; y' = V cos(cog)
  heading = cog + drift(s)        (dönüşlerdeki drift açısı + akıntı, veriden ölçülmüş profil)

Parametreler data/model/dynamics.json ve drift_profile.csv'den gelir (scripts/fit_dynamics.py).
"""
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import KN, default_paths
from .reference import size_class


@dataclass
class ShipParams:
    length: float
    beam: float
    draft: float
    cls: str
    R_min: float           # m, izin verilen en küçük dönüş yarıçapı
    Tprime: float          # boyutsuz Nomoto T'
    rot_acc_max: float     # °/dk / s
    acc_max: float         # kn/dk
    dec_max: float         # kn/dk
    tau_v: float = 60.0    # s, hız tepki süresi
    rot_abs_max: float = 40.0

    @classmethod
    def from_dims(cls, length, beam, draft, model_dir=None, margin=1.0):
        """margin > 1 manevra kabiliyetini gözlenenin ötesine genişletir (acil durum)."""
        md = Path(model_dir or default_paths()["model"])
        dyn = json.load(open(md / "dynamics.json"))
        c = size_class(length)
        k = dyn["classes"][c]
        R = dyn["R_min"]["a_p10"] + dyn["R_min"]["b"] * length
        return cls(length=float(length), beam=float(beam), draft=float(draft), cls=c,
                   R_min=R / margin, Tprime=dyn["nomoto_Tprime"],
                   rot_acc_max=k["rot_acc_max"] * margin, acc_max=k["acc_max_kn_min"] * margin,
                   dec_max=k["dec_max_kn_min"] * margin)


@dataclass
class ShipState:
    t: float
    x: float
    y: float
    cog: float
    sog: float
    rot: float = 0.0
    heading: float = None

    def __post_init__(self):
        if self.heading is None:
            self.heading = self.cog


class DriftProfile:
    def __init__(self, cls, model_dir=None):
        md = Path(model_dir or default_paths()["model"])
        df = pd.read_csv(md / "drift_profile.csv")
        df = df[df.cls == cls].sort_values("s_m")
        self.s, self.v = df.s_m.values, df.drift.values

    def __call__(self, s):
        return float(np.interp(s, self.s, self.v, left=0.0, right=0.0))


class ShipModel:
    def __init__(self, params: ShipParams, drift: DriftProfile | None = None):
        self.p = params
        self.drift = drift

    def nomoto_T(self, sog):
        V = max(sog, 1.0) * KN
        return float(np.clip(self.p.Tprime * self.p.length / V, 5.0, 150.0))

    def rot_limit(self, sog):
        V = max(sog, 0.5) * KN
        return float(min(np.degrees(V / self.p.R_min) * 60.0, self.p.rot_abs_max))

    def step(self, st: ShipState, rot_cmd, sog_cmd, dt, s_along=None) -> ShipState:
        p = self.p
        lim = self.rot_limit(st.sog)
        rc = float(np.clip(rot_cmd, -lim, lim))
        rdot = np.clip((rc - st.rot) / self.nomoto_T(st.sog), -p.rot_acc_max, p.rot_acc_max)
        rot = st.rot + rdot * dt
        vdot = np.clip((sog_cmd - st.sog) / p.tau_v, -p.dec_max / 60.0, p.acc_max / 60.0)
        sog = max(0.0, st.sog + vdot * dt)
        cog = (st.cog + 0.5 * (st.rot + rot) / 60.0 * dt) % 360
        vm = 0.5 * (st.sog + sog) * KN
        cm = np.radians(st.cog + 0.5 * ((cog - st.cog + 180) % 360 - 180))
        x = st.x + vm * np.sin(cm) * dt
        y = st.y + vm * np.cos(cm) * dt
        hd = (cog + (self.drift(s_along) if (self.drift and s_along is not None) else 0.0)) % 360
        return replace(st, t=st.t + dt, x=x, y=y, cog=cog, sog=sog, rot=rot, heading=hd)


def hull_polygon(x, y, heading, length, beam):
    """Gemi gövdesi (5 köşeli, pruva sivri) dünya koordinatlarında, (5, 2)."""
    h = np.radians(heading)
    fx, fy = np.sin(h), np.cos(h)          # ileri
    rx, ry = np.cos(h), -np.sin(h)         # sancak
    L2, B2 = length / 2, beam / 2
    local = [(L2, 0), (L2 - B2, B2), (-L2, B2), (-L2, -B2), (L2 - B2, -B2)]
    return np.array([(x + a * fx + b * rx, y + a * fy + b * ry) for a, b in local])
