"""Dümenci: verilen yolu (path) LOS (line-of-sight) yöntemiyle takip eder.

  χ_d   = yol yönü(s + V·T_önizleme) − atan(e / Δ)         e: yoldan sapma (+ sancak)
  rot   = rot_ileri_besleme(yol eğriliği · V) + Kp · (χ_d − cog)
  hız   = v_ref(s + V·τ)                                     (profilden)

Kaptan (0.5) bu dümenciye yol ve hız profilini verir; trafik durumunda yolu/hızı değiştirir.
"""
from dataclasses import dataclass

import numpy as np

from .geo import KN, Centerline, wrap180


@dataclass
class LOSParams:
    lookahead_L: float = 1.5     # Δ = max(lookahead_L·L, min_lookahead)  (0.3 taramasıyla seçildi)
    min_lookahead: float = 350.0
    Kp: float = 1.2              # (°/dk) / °
    preview_T: float = 1.0       # önizleme süresi, Nomoto T'nin katı


class PathFollower:
    def __init__(self, path: Centerline, v_profile_s, v_profile_v, ship_length, params=LOSParams()):
        self.path = path
        self.vs, self.vv = np.asarray(v_profile_s), np.asarray(v_profile_v)
        self.L = ship_length
        self.p = params
        h = np.degrees(np.unwrap(np.radians(path.heading)))
        self._curv = np.gradient(h, path.s)  # °/m

    def command(self, st, nomoto_T, offset=0.0):
        """offset: yolun kaç m sancağından gidilecek (kaptan/güvenlik katmanı belirler)."""
        s, e = self.path.project([st.x], [st.y])
        s, e = float(s[0]), float(e[0])
        e_raw, e = e, e - offset
        V = max(st.sog, 1.0) * KN
        s_prev = s + V * nomoto_T * self.p.preview_T
        chi_p = float(self.path.heading_at(s_prev))
        delta = max(self.p.lookahead_L * self.L, self.p.min_lookahead)
        chi_d = chi_p - np.degrees(np.arctan2(e, delta))
        rot_ff = float(np.interp(s_prev, self.path.s, self._curv)) * V * 60.0
        rot_cmd = rot_ff + self.p.Kp * float(wrap180(chi_d - st.cog))
        sog_cmd = float(np.interp(s + V * 60.0, self.vs, self.vv))
        return rot_cmd, sog_cmd, s, e_raw
