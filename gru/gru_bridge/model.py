from pathlib import Path
import numpy as np
from .bogaz import Eksen, KNOT

ROOT = Path(__file__).resolve().parent
axis = Eksen(ROOT / "eksen.csv")
mid = axis.s0 + axis.L / 2
angles = np.unwrap(np.radians(axis.yon))


def direction(s):
    return np.degrees(np.interp(s, mid, angles))


def wrap(a):
    return (a + 180) % 360 - 180


def velocity(course, speed):
    a = np.radians(course)
    return (
        np.stack([np.sin(a), np.cos(a)], axis=-1) * np.asarray(speed)[..., None] * KNOT
    )


def risks(cog, sog, pos, speed):
    # Each row contains only contacts available at that observation.
    own = velocity(cog, sog)[:, None, :]
    rel = speed - own
    v2 = (rel**2).sum(-1)
    t = (-(pos * rel).sum(-1) / np.maximum(v2, 1e-9)).clip(0, 180)
    cpa = np.linalg.norm(pos + rel * t[..., None], axis=-1)
    dist = np.linalg.norm(pos, axis=-1)
    ahead = (pos * own).sum(-1) > 0
    side = pos[:, :, 0] * own[:, :, 1] - pos[:, :, 1] * own[:, :, 0]
    risk = np.exp(-cpa / 180 - t / 180) * (dist <= 3704)
    return np.column_stack(
        [
            dist.min(1).clip(0, 1500),
            np.where(ahead, dist, 1500).min(1).clip(0, 1500),
            np.where(side >= 0, risk, 0).max(1),
            np.where(side < 0, risk, 0).max(1),
            (dist < 1000).sum(1),
        ]
    )


def features(s, e, cog, sog, ship, entry, traffic):
    heading = direction(s)
    draft = ship["draft_m"]
    static = [
        ship["length_m"],
        ship["beam_m"],
        8 if draft is None or np.isnan(draft) else draft,
        entry,
    ]
    return np.column_stack(
        [
            e,
            wrap(cog - heading),
            sog,
            sog - entry,
            *[
                wrap(direction(s + d) - heading)
                for d in (-150, 75, 150, 300, 600, 1000)
            ],
            *[np.full_like(sog, v, dtype=float) for v in static],
            traffic,
        ]
    )


class Captain:
    def __init__(self, ship, entry, version):
        from .network import Network
        from collections import deque
        import torch

        torch.set_num_threads(1)
        self.ship = ship
        self.entry = entry
        self.history = deque(maxlen=6)
        self.params = torch.load(
            ROOT / (version + ".pt"), map_location="cpu", weights_only=True
        )
        self.net = Network(len(self.params["mean"]), self.params["width"])
        self.net.load_state_dict(self.params["weights"])
        self.net.eval()

    def decide(self, state, pos, speed, dt):
        import torch

        s, e, _ = axis.s_e(state["lat"], state["lon"])
        cog, sog = np.array([state["cog"]]), np.array([state["sog"]])
        if not len(pos):
            pos = np.full((1, 2), 1e6)
            speed = np.zeros((1, 2))
        traffic = risks(cog, sog, pos[None], speed[None])
        row = features(s, e, cog, sog, self.ship, self.entry, traffic)[0]
        self.history.append(row)
        while len(self.history) < 6:
            self.history.appendleft(row)
        x = torch.tensor(np.stack(self.history), dtype=torch.float32)
        p = self.params
        with torch.no_grad():
            output = self.net(((x - p["mean"]) / p["std"])[None])[0, -1] * p["scale"]
        angle, change = output.tolist()
        course = (direction(s[0] + sog[0] * KNOT * dt / 2) + angle) % 360
        self.last = dict(
            ts=state["ts"],
            s_m=s[0],
            e_m=e[0],
            cog=state["cog"],
            sog=state["sog"],
            nearest_m=traffic[0, 0],
            right_risk=traffic[0, 2],
            left_risk=traffic[0, 3],
            model_cog=course,
            model_sog=sog[0] + change,
        )
        return course, sog[0] + change
