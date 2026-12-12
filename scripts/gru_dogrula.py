"""Görüntüleyicinin kullandığı canlı model akışını (GRU veya MLP) referans çıktılarla karşılaştırır.

Tarayıcının okuduğu /api/<aile>/stream uç noktası (run.py --serve) okunur; her 30 sn'lik
state (lat, lon, cog, sog), uygulanan komut zinciri, CPA/TCPA satırları ve çıkış
<aile>/referans/<model>/ altındaki iz_ ve cpa_ CSV'leriyle karşılaştırılır.
Referans CSV'ler yalnızca bu testte kullanılır; simülasyona girmez.

  .venv/bin/python -I scripts/gru_dogrula.py                       # 2 model × 10 senaryo
  .venv/bin/python -I scripts/gru_dogrula.py --model v2 --senaryo final_11
  .venv/bin/python -I scripts/gru_dogrula.py --aile mlp                # MLP kaptanları
"""
import argparse
import csv
import json
import math
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIDS = ["acik_01", "acik_02", "acik_03", "final_01", "final_03", "final_06", "final_07", "final_10", "final_11", "final_12"]


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metres(lat1, lon1, lat2, lon2):
    k = math.radians(1) * 6371008.8
    return math.hypot((lon2 - lon1) * k * math.cos(math.radians(lat1)), (lat2 - lat1) * k)


def check(base, sid, model, fam="gru"):
    REF = ROOT / fam / "referans"
    trace = read(REF / model / f"iz_{sid}.csv")
    cpa = {(int(r["ts"]), int(r["track_id"])): r for r in read(REF / model / f"cpa_{sid}.csv")}
    n_cpa = len(cpa)
    url = f"{base}/api/{fam}/stream?scenario={sid}&model={model}"
    meta, frames, end = None, [], False
    with urllib.request.urlopen(url, timeout=600) as r:
        for line in r:
            o = json.loads(line)
            if o["type"] == "error":
                raise RuntimeError(o["message"])
            if o["type"] == "meta":
                meta = o
            elif o["type"] == "frame":
                frames.append(o)
            elif o["type"] == "end":
                end = True
    assert meta and end, "akış tamamlanmadı"
    dpos = dcog = dsog = dcpa = dtcpa = 0.0
    exact = 0; chain_ok = True; ts_ok = True; prev = None; safety = 0
    for i, (fr, ref) in enumerate(zip(frames, trace)):
        s = fr["state"]
        assert fr["model"] == model and fr["elapsed_s"] == i * fr["dt"]
        if all(abs(s[k] - float(v)) < 1e-7 for k, v in ref.items()):
            exact += 1
        dpos = max(dpos, metres(s["lat"], s["lon"], float(ref["lat"]), float(ref["lon"])))
        dcog = max(dcog, abs((s["cog"] - float(ref["cog"]) + 180) % 360 - 180))
        dsog = max(dsog, abs(s["sog"] - float(ref["sog"])))
        if prev is not None and (prev["final_cog"] != s["cog"] or prev["final_sog"] != s["sog"]):
            chain_ok = False
        prev = fr["decision"]
        safety += bool(fr["ui"] and fr["ui"]["safety"])
        for g in fr["traffic"]:
            ts_ok &= g["source_ts"] <= s["ts"]
            row = cpa.pop((s["ts"], g["track_id"]), None)
            if row is None:
                dcpa = math.inf
                continue
            dcpa = max(dcpa, abs(g["cpa_nm"] - float(row["cpa_nm"])))
            dtcpa = max(dtcpa, abs(g["tcpa_sn"] - float(row["tcpa_sn"])))
    last = frames[-1]
    res = dict(model=model, sid=sid, rows=len(frames), ref_rows=len(trace), exact=exact,
               cpa_rows=n_cpa - len(cpa), ref_cpa=n_cpa, cpa_missing=len(cpa),
               dpos_m=dpos, dcog=dcog, dsog=dsog, dcpa_nm=dcpa, dtcpa_s=dtcpa,
               chain=chain_ok, ts_ok=bool(ts_ok), arrived=last["arrived"], done=last["done"],
               last_none=last["decision"] is None, safety=safety)
    res["birebir"] = (exact == len(trace) == len(frames) and not cpa and dcpa < 1e-6 and dtcpa < 1e-6
                      and chain_ok and ts_ok and last["arrived"] and res["last_none"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--model", choices=["v1", "v2"], action="append")
    ap.add_argument("--senaryo", action="append")
    ap.add_argument("--aile", choices=["gru", "mlp"], default="gru")
    a = ap.parse_args()
    bad = 0
    print(f"{'model':5} {'senaryo':9} {'satır':>9} {'birebir':>7} {'CPA satırı':>11} {'maks Δkonum':>12} {'maksΔcog':>9} "
          f"{'maksΔsog':>9} {'maksΔCPA':>9} zincir çıkış müdahale  sonuç")
    for m in a.model or ["v2", "v1"]:
        for sid in a.senaryo or SIDS:
            r = check(a.url, sid, m, a.aile)
            ok = r["rows"] == r["ref_rows"] and r["cpa_rows"] == r["ref_cpa"] and r["chain"] and r["ts_ok"] and r["arrived"]
            bad += not ok
            print(f"{m:5} {sid:9} {r['rows']:>4}/{r['ref_rows']:<4} {r['exact']:>7} {r['cpa_rows']:>5}/{r['ref_cpa']:<5} "
                  f"{r['dpos_m']:>10.4f} m {r['dcog']:>9.1e} {r['dsog']:>9.1e} {r['dcpa_nm']:>9.1e} "
                  f"{'OK' if r['chain'] else 'HATA':6} {'OK' if r['arrived'] else 'YOK':5} {r['safety']:>9}  "
                  f"{'BİREBİR' if r['birebir'] else ('UYUMLU' if ok else 'HATA')}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
