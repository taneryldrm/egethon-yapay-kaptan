"""politika_degerlendir.py ile aynı tekrar senaryoları (--her 4 -> ~95), yalnızca üretir."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
GEMI = Path(__file__).resolve().parents[2]; KOD = GEMI / "teslim/kod"
sys.path[:0] = [str(KOD), str(KOD / "egitim")]
import politika_degerlendir as PD
W = Path(sys.argv[1]); her = int(sys.argv[2]); (W).mkdir(parents=True, exist_ok=True)
bilgi = json.loads((KOD / "data/model/politika/model_bilgi.json").read_text(encoding="utf-8"))
sablon = {k: v for k, v in json.loads((PD.TESLIM / "acik/acik_01.json").read_text(encoding="utf-8")).items()
          if k in ("format_surumu", "adim_sn", "fizik", "bitis", "cpa_kontrol")}
z = np.load(KOD / "data/model/profiles.npz", allow_pickle=True)
tids = [t for t in z["transit_id"] if t in bilgi["kat_gecis"]][int(sys.argv[3]) if len(sys.argv) > 3 else 0::her]
cat = pd.read_csv(PD.VERI / "transits_catalog.csv").set_index("transit_id")
pts = pd.read_parquet(PD.VERI / "transit_points.parquet", columns=["transit_id", "ts", "lat", "lon", "sog", "cog"])
st = pd.read_parquet(PD.VERI / "vessels_static.parquet").sort_values("date").groupby("track_id")[["length_m", "beam_m", "draft_m", "ship_type"]].last()
for tid in tids:
    (W / f"tekrar_{tid}.json").write_text(json.dumps(PD.senaryo_uret(tid, cat, pts, st, sablon)), encoding="utf-8")
print(len(tids))
