"""Var olan görüntüleyici kayıtlarına (runs/*/result.json) paneldeki sürekli göstergeleri ekler:
gost_kara, gost_hiz, gost_manevra, kara_m, hiz_fark_kn. Simülasyonu yeniden koşmaz; yalnızca kayıttaki konum/hız/ROT kullanılır.

  .venv/bin/python -I scripts/gosterge_ekle.py            # tüm kayıtlar
  .venv/bin/python -I scripts/gosterge_ekle.py final_12   # adında final_12 geçenler
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from kaptan.dynamics import DriftProfile, ShipModel, ShipParams
from kaptan.sim import save_result
from iz_to_viewer import gosterge_bilesenleri


def main():
    filtre = sys.argv[1] if len(sys.argv) > 1 else ""
    for f in sorted(ROOT.glob("runs/*/result.json")):
        if filtre not in f.parent.name:
            continue
        r = json.loads(f.read_text()); o, g = r["own"], r["meta"].get("own_ship")
        if not g or not all(k in o for k in ("lat", "lon", "sog", "rot", "s")):
            print("atlandı:", f.parent.name); continue
        prm = ShipParams.from_dims(g["length"], g["beam"], g["draft"]); model = ShipModel(prm, DriftProfile(prm.cls))
        a = lambda k: np.array([np.nan if v is None else v for v in o[k]], float)
        L = pd.DataFrame(index=range(len(o["t"])))
        gosterge_bilesenleri(L, a("lat"), a("lon"), np.nan_to_num(a("sog")), np.nan_to_num(a("rot")), a("s"), prm, model)
        for k in ("gost_kara", "gost_hiz", "gost_manevra", "kara_m", "hiz_fark_kn"):
            o[k] = L[k].round(1).tolist()
        save_result(r, f.parent)
        print(f.parent.name, "hız p50 %.0f  kara p50 %.0f  manevra p50 %.0f"
              % tuple(np.nanmedian(L[k]) for k in ("gost_hiz", "gost_kara", "gost_manevra")))


if __name__ == "__main__":
    main()
