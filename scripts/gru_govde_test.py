"""Orijinal GRU ile GRU + gövde korumasını karşılaştırır (2 model × 10 senaryo).

Her koşu için: gövde teması (30 sn adımlarında ve aralarında 5 sn'de bir, gemi boyutlarıyla),
en küçük gövde boşluğu, gövde denetçisi müdahale sayısı ve resmi teslim/kontrol.py sonucu
(fizik, karaya oturma, < 50 m, çıkış). İz/CPA dosyaları --out klasörüne yazılır.

  .venv/bin/python -I scripts/gru_govde_test.py --out /tmp/gru_govde
"""
import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "gru")]
from gru_bridge import frames as frames_orj          # noqa: E402
from kaptan import gru_govde                          # noqa: E402

SIDS = ["acik_01", "acik_02", "acik_03", "final_01", "final_03", "final_06", "final_07", "final_10", "final_11", "final_12"]
R = 6371008.8


def path_of(sid):
    return ROOT / "gru" / ("finaller" if sid.startswith("final") else "senaryolar") / f"{sid}.json"


def hull_contacts(F):
    """(temas olan 30 sn adımı sayısı, adım arası 5 sn örneklerinde temas sayısı, en küçük gövde boşluğu m)."""
    lat0 = F[0]["state"]["lat"]
    xy = lambda la, lo: (math.radians(lo) * R * math.cos(math.radians(lat0)), math.radians(la) * R)
    sh = F[0]["ship"]
    tick_hit = sub_hit = 0
    gmin = math.inf
    for a, b in zip(F, F[1:]):
        nxt = {g["track_id"]: g for g in b["traffic"]}
        ax, ay = xy(a["state"]["lat"], a["state"]["lon"]); bx, by = xy(b["state"]["lat"], b["state"]["lon"])
        hdg = b["state"]["cog"]                   # adım boyunca gidilen rota
        hit_tick = False; hit_sub = 0
        for g in a["traffic"]:
            L = g["length_m"] if g["length_m"] and g["length_m"] > 0 else (100.0 if g["ship_type"] and 60 <= g["ship_type"] < 90 else 30.0)
            B = g["beam_m"] if g["beam_m"] and g["beam_m"] > 0 else (16.0 if g["ship_type"] and 60 <= g["ship_type"] < 90 else max(L / 6.5, 8.0))
            h = g["heading"] if g["heading"] is not None and 0 <= g["heading"] < 360 else g["cog"]
            gx, gy = xy(g["lat"], g["lon"])
            if math.hypot(gx - ax, gy - ay) > 1500:
                continue
            g2 = nxt.get(g["track_id"])
            hx, hy = xy(g2["lat"], g2["lon"]) if g2 else (gx, gy)
            fs = np.linspace(0, 1, 7)[:-1]                                    # 0,5,...,25 sn
            ox, oy = ax + (bx - ax) * fs, ay + (by - ay) * fs
            tx, ty = gx + (hx - gx) * fs, gy + (hy - gy) * fs
            n = len(fs)
            P = gru_govde._corners(ox, oy, np.full(n, sh["length_m"]), np.full(n, sh["beam_m"]),
                                   np.r_[a["state"]["cog"], np.full(n - 1, hdg)])
            Q = gru_govde._corners(tx, ty, np.full(n, L), np.full(n, B), np.full(n, h))
            gap = gru_govde._gap(P, Q)
            gmin = min(gmin, float(gap.min()))
            hit_tick |= gap[0] == 0
            hit_sub = max(hit_sub, int((gap == 0).sum()))
        tick_hit += hit_tick; sub_hit += hit_sub > 0
    return tick_hit, sub_hit, gmin


def write(F, out, sid):
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"iz_{sid}.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["t", "ts", "lat", "lon", "cog", "sog"])
        for fr in F:
            s = fr["state"]; w.writerow([s["t"], s["ts"], f"{s['lat']:.10f}", f"{s['lon']:.10f}", f"{s['cog']:.6f}", f"{s['sog']:.6f}"])
    with (out / f"cpa_{sid}.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["ts", "track_id", "cpa_nm", "tcpa_sn"])
        for fr in F:
            for g in fr["traffic"]:
                w.writerow([fr["state"]["ts"], g["track_id"], f"{g['cpa_nm']:.5f}", f"{g['tcpa_sn']:.2f}"])


def kontrol(sid, out):
    r = subprocess.run([sys.executable, "-I", "kontrol.py", str(path_of(sid)), str(out)], cwd=ROOT / "teslim",
                       capture_output=True, text=True)
    txt = r.stdout + r.stderr
    flags = [ad for ad, ok in (("fizik", "fizik: ihlal yok" in txt), ("karaya", "karaya oturma: 0 adım" in txt),
                               ("<50m", "UYARI çarpışma" not in txt), ("çıkış", "çıkış var" in txt),
                               ("puan", "1-3. maddeler: puanlanır" in txt)) if not ok]
    near = next((l.strip() for l in txt.splitlines() if "en yakın geçiş" in l), "")
    return ("OK" if not flags else ",".join(flags)), near, txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append")
    ap.add_argument("--senaryo", action="append")
    ap.add_argument("-v", action="store_true", help="kontrol.py çıktısını da yaz")
    ap.add_argument("--pay", type=float, default=gru_govde.PAY_M)
    ap.add_argument("--ufuk", type=int, default=gru_govde.UFUK_SN)
    ap.add_argument("--w-sog", type=float, default=gru_govde.W_SOG)
    ap.add_argument("--sadece-koruma", action="store_true")
    a = ap.parse_args()
    print(f"{'model':5} {'senaryo':9} {'sürüm':7} {'adım':>4} {'temas(30sn)':>11} {'temas(5sn)':>10} {'min gövde':>9} "
          f"{'gövde müd.':>10}  kontrol.py")
    for m in a.model or ["v2", "v1"]:
        for sid in a.senaryo or SIDS:
            ayar = dict(pay=a.pay, ufuk=a.ufuk, w_sog=a.w_sog)
            secim = (("koruma", lambda p, m: gru_govde.frames(p, m, **ayar)),) if a.sadece_koruma else \
                (("orijinal", frames_orj), ("koruma", lambda p, m: gru_govde.frames(p, m, **ayar)))
            for name, fn in secim:
                F = list(fn(path_of(sid), m))
                t30, t5, gmin = hull_contacts(F)
                mud = sum(1 for fr in F if fr.get("hull") and fr["hull"]["intervened"])
                out = Path(a.out) / f"{name}_{m}"
                write(F, out, sid)
                k, near, txt = kontrol(sid, out)
                print(f"{m:5} {sid:9} {name:8} {len(F):>4} {t30:>11} {t5:>10} {gmin:>8.0f}m {mud if name == 'koruma' else '-':>10}  "
                      f"{k} {near}", flush=True)
                if a.v:
                    print(txt)


if __name__ == "__main__":
    main()
