"""Tüm yeniden-oynatma senaryolarında bir kaptanı değerlendirir (paralel).

  .venv/bin/python -I scripts/eval_all.py --captain profile [--limit N]
Çıktı: runs/eval_<kaptan>.csv + özet
"""
import argparse, os, sys
# her işlem tek çekirdek: 8 paralel işlem x OpenMP iş parçacıkları birbirini tıkamasın
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pandas as pd

def one(args):
    path, cap = args
    sys.path.insert(0, str(ROOT))
    import run as R
    from kaptan.reference import ReferenceModel
    from kaptan.sim import load_scenario, run_scenario
    scn = load_scenario(path)
    res, _ = run_scenario(scn, R.CAPTAINS[cap](ReferenceModel.load()), verbose=False)
    return {"scenario": scn["name"], "L": scn["own_ship"]["length"], **res["metrics"]}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--captain", default="profile"); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    files = sorted((ROOT / "scenarios" / "all").glob("*.json"))[: a.limit]
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(one, [(f, a.captain) for f in files], chunksize=4))
    D = pd.DataFrame(rows); D.to_csv(ROOT / "runs" / f"eval_{a.captain}.csv", index=False)
    print(f"kaptan={a.captain}  senaryo={len(D)}")
    print(f"  büyük gemiyle çarpışma : {D.collision_large.sum()} ({D.collision_large.mean():.0%})"
          f"  | bizim sorumluluğumuzda: {D.collision_large_ours.sum()} ({D.collision_large_ours.mean():.0%})")
    print(f"  küçük tekneyle çarpışma: {D.collision_small.sum()} ({D.collision_small.mean():.0%})")
    print(f"  büyük gemiye <0.5L olayı olan senaryo: {(D.n_events_large > 0).mean():.0%}"
          f"  | bizim sorumluluğumuzda: {(D.n_events_large_ours > 0).mean():.0%}")
    print(f"  büyük gemiye en yakın gövde mesafesi medyan: {D.min_hull_large_m.median():.0f} m")
    print(f"  gerçek gemiden sapma RMS medyan: {D.ghost_xte_rms_m.median():.0f} m | |süre farkı| medyan: {D.ghost_dt_min.abs().median():.1f} dk")

if __name__ == "__main__":
    main()
