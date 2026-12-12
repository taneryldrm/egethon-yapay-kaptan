"""Model tanımları, kaydet/yükle ve ortak tahmin arayüzü.

Her model iki hedefi birlikte öğrenir: rota_eksen_farki_der (sonraki 30 sn'nin rotası - eksen yönü, dairesel fark)
ve hiz_kn (sonraki 30 sn'nin hızı). Girdi: adim (N, 11, F) ve sabit (N, 9). trafik=False ise yalnızca kendi
gemi kolonları (ilk 5) kullanılır.
"""
import json
from pathlib import Path

import numpy as np

import ortak as O

N_KENDI = len(O.KENDI_KOLON)


def _sec(adim, meta):
    return adim if meta.get("trafik", True) else adim[..., :N_KENDI]


def duzlestir(adim, sabit):
    return np.concatenate([adim.reshape(len(adim), -1), sabit], axis=1)


class Normal:
    def __init__(self, d):
        self.d = {k: np.asarray(v, np.float32) for k, v in d.items()}

    @classmethod
    def ogren(cls, adim, sabit, y):
        f = lambda a, ax: (a.mean(axis=ax), np.maximum(a.std(axis=ax), 1e-3))
        am, as_ = f(adim.reshape(-1, adim.shape[-1]), 0); sm, ss = f(sabit, 0); ym, ys = f(y, 0)
        return cls({"am": am, "as": as_, "sm": sm, "ss": ss, "ym": ym, "ys": ys})

    def x(self, adim, sabit):
        return ((adim - self.d["am"]) / self.d["as"]).astype(np.float32), ((sabit - self.d["sm"]) / self.d["ss"]).astype(np.float32)

    def y(self, y):
        return ((y - self.d["ym"]) / self.d["ys"]).astype(np.float32)

    def y_geri(self, z):
        return z * self.d["ys"] + self.d["ym"]

    def json(self):
        return {k: v.tolist() for k, v in self.d.items()}


# ------------------------------------------------------------------ torch ağları
def ag_kur(tur, F, S, ayar):
    import torch.nn as nn
    import torch
    h = ayar["gizli"]

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(O.N_GECMIS * F + S, h), nn.ReLU(), nn.Dropout(ayar["dropout"]),
                                     nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 2))

        def forward(self, a, s):
            return self.net(torch.cat([a.flatten(1), s], 1))

    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(F + S, h, batch_first=True)
            self.bas = nn.Sequential(nn.Linear(h + S, h // 2), nn.ReLU(), nn.Linear(h // 2, 2))

        def forward(self, a, s):
            x = torch.cat([a, s[:, None, :].expand(-1, a.shape[1], -1)], 2)   # kronolojik: T-300 ... T
            _, hN = self.gru(x)
            return self.bas(torch.cat([hN[-1], s], 1))

    class Conv(nn.Module):
        """Zaman ekseninde 1B evrişim (çekirdek k, genişleme dl, 'same' dolgu). nn.Conv1d ile matematiksel olarak
        aynıdır; bu Mac'te Conv1d'nin CPU yolu ~10 kat yavaş olduğu için kaydırılmış pencere + Linear ile yazıldı."""

        def __init__(self, cin, cout, k=3, dl=1):
            super().__init__()
            self.k, self.dl = k, dl
            self.lin = nn.Linear(k * cin, cout)

        def forward(self, x):                      # x: (N, zaman, kanal)
            p = self.dl * (self.k - 1) // 2
            xp = nn.functional.pad(x, (0, 0, p, p))
            T = x.shape[1]
            return self.lin(torch.cat([xp[:, i * self.dl: i * self.dl + T] for i in range(self.k)], 2))

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = Conv(F + S, h, 3, 1)
            self.c2 = Conv(h, h, 3, 2)
            self.bas = nn.Sequential(nn.Linear(2 * h + S, h // 2), nn.ReLU(), nn.Linear(h // 2, 2))
            self.act = nn.ReLU()

        def forward(self, a, s):
            x = torch.cat([a, s[:, None, :].expand(-1, a.shape[1], -1)], 2)    # (N, zaman T-300..T, kanal)
            z = self.act(self.c2(self.act(self.c1(x))))
            return self.bas(torch.cat([z.mean(1), z[:, -1], s], 1))

    return {"mlp": MLP, "gru": GRU, "cnn": CNN}[tur]()


class Model:
    def __init__(self, meta, govde, norm):
        self.meta, self.govde, self.norm = meta, govde, norm

    def tahmin(self, adim, sabit):
        adim = _sec(np.asarray(adim, np.float32), self.meta); sabit = np.asarray(sabit, np.float32)
        a, s = self.norm.x(adim, sabit)
        tur = self.meta["tur"]
        if tur in ("mlp", "gru", "cnn"):
            import torch
            with torch.no_grad():
                z = self.govde(torch.from_numpy(a), torch.from_numpy(s)).numpy()
        elif tur == "catboost":
            X = duzlestir(a, s)
            z = np.c_[self.govde[0].predict(X), self.govde[1].predict(X)]
        else:
            z = self.govde.predict(duzlestir(a, s))
        y = self.norm.y_geri(np.asarray(z, np.float64))
        return O.wrap(y[:, 0]), np.clip(y[:, 1], 0.0, 30.0)

    def kaydet(self, klasor):
        klasor = Path(klasor); klasor.mkdir(parents=True, exist_ok=True)
        tur = self.meta["tur"]
        if tur in ("mlp", "gru", "cnn"):
            import torch
            torch.save(self.govde.state_dict(), klasor / "model.pt"); dosya = ["model.pt"]
        elif tur == "catboost":
            self.govde[0].save_model(str(klasor / "rota.cbm")); self.govde[1].save_model(str(klasor / "hiz.cbm"))
            dosya = ["rota.cbm", "hiz.cbm"]
        else:
            import joblib
            joblib.dump(self.govde, klasor / "model.joblib", compress=3); dosya = ["model.joblib"]
        self.meta["dosyalar"] = dosya
        (klasor / "meta.json").write_text(json.dumps({**self.meta, "norm": self.norm.json()}, ensure_ascii=False, indent=1))

    @classmethod
    def yukle(cls, klasor):
        klasor = Path(klasor)
        m = json.loads((klasor / "meta.json").read_text())
        norm = Normal(m.pop("norm")); tur = m["tur"]
        if tur in ("mlp", "gru", "cnn"):
            import torch
            torch.set_num_threads(1)
            g = ag_kur(tur, m["F"], m["S"], m["ayar"])
            g.load_state_dict(torch.load(klasor / "model.pt", weights_only=True)); g.eval()
        elif tur == "catboost":
            from catboost import CatBoostRegressor
            g = (CatBoostRegressor(), CatBoostRegressor())
            g[0].load_model(str(klasor / "rota.cbm")); g[1].load_model(str(klasor / "hiz.cbm"))
        else:
            import joblib
            g = joblib.load(klasor / "model.joblib")
            if hasattr(g, "n_jobs"):
                g.n_jobs = 1
        m["yuklu_dosya"] = [str(klasor / d) for d in m["dosyalar"]]
        return cls(m, g, norm)
