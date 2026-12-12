"""Tek komutla senaryo çalıştırma + görselleştirme.

  .venv/bin/python run.py scenarios/replay_orta_yogun.json --view   # çalıştır ve tarayıcıda aç
  .venv/bin/python run.py scenarios/*.json --captain safe           # sonuç: runs/<senaryo>__<kaptan>/
  .venv/bin/python run.py --serve                                    # sadece görselleştiriciyi aç
"""
import os
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from kaptan.captain import GhostCaptain, LearnedCaptain, ProfileCaptain
from kaptan.reference import ReferenceModel
from kaptan.sim import load_scenario, run_scenario, save_result

CAPTAINS = {
    "profile": lambda ref: ProfileCaptain(ref),                                   # v0: rota takibi, tepkisiz
    "ghost": lambda ref: GhostCaptain(ref),                                       # gerçek kaptan (kayıt)
    "bc": lambda ref: LearnedCaptain(ref, use_bc=True, use_safety=False),         # sadece taklit
    "safe": lambda ref: LearnedCaptain(ref, use_bc=False, use_safety=True),       # rota + güvenlik
    "bc_safe": lambda ref: LearnedCaptain(ref, use_bc=True, use_safety=True),     # taklit + güvenlik
    "bc_safe_half": lambda ref: LearnedCaptain(ref, use_bc=True, use_safety=True, bc_gain=0.5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="*")
    ap.add_argument("--captain", default="safe", choices=list(CAPTAINS))
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--dt", type=float, default=2.0)
    ap.add_argument("--view", action="store_true", help="bitince görselleştiriciyi tarayıcıda aç")
    ap.add_argument("--serve", action="store_true", help="sadece görselleştiriciyi aç")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    last = None
    if a.scenarios:
        ref = ReferenceModel.load()
        for sp in a.scenarios:
            scn = load_scenario(sp)
            res, _ = run_scenario(scn, CAPTAINS[a.captain](ref), dt=a.dt)
            last = save_result(res, Path(a.out) / f"{scn['name']}__{a.captain}")
            print("  ->", last)
    if a.view or a.serve:
        serve(a.port, last)


def serve(port, result_path=None):
    """Proje klasörünü yerel HTTP ile sun (internet gerekmez) ve tarayıcıyı aç."""
    import functools, http.server, threading, webbrowser
    from urllib.parse import quote
    from kaptan.sim import update_run_index
    update_run_index(ROOT / "runs")
    class NoCache(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):          # kod güncellenince tarayıcı eski dosyayı kullanmasın
            self.send_header("Cache-Control", "no-store")
            super().end_headers()
        def log_message(self, *a):
            pass
    handler = functools.partial(NoCache, directory=str(ROOT))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/viewer/"
    if result_path:
        url += "?run=" + quote("/" + str(Path(result_path).resolve().relative_to(ROOT)))
    print(f"Görselleştirici: {url}   (kapatmak için Ctrl+C)")
    if not os.environ.get("KAPTAN_NO_BROWSER"):
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
