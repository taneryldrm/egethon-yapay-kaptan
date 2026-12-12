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
        def do_GET(self):
            for fam in ("gru", "mlp"):
                if self.path.startswith(f"/api/{fam}/"):
                    return gru_api(self, fam)
            return super().do_GET()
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


def gru_api(h, fam="gru"):
    """Canlı model kaptanları için yerel uçlar (<fam>/<fam>_bridge.frames doğrudan bağlı; fam = gru | mlp):
      /api/gru/scenarios                         → seçilebilir senaryolar ve modeller
      /api/gru/context?scenario=final_11         → çizim bağlamı (şerit, köprü, anomali)
      /api/gru/stream?scenario=final_11&model=v2 → satır başına bir JSON (meta, kareler, end)
    Hata olursa {"type":"error"} satırı gönderilir; başka kaptana geçilmez."""
    import json, traceback
    from urllib.parse import urlparse, parse_qs
    from kaptan import gru_akis
    u = urlparse(h.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}

    def send_json(obj, code=200):
        b = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        h.send_response(code); h.send_header("Content-Type", "application/json; charset=utf-8")
        h.send_header("Content-Length", str(len(b))); h.end_headers(); h.wfile.write(b)

    try:
        if u.path == f"/api/{fam}/scenarios":
            return send_json({"scenarios": list(gru_akis.scenario_paths(fam)), "models": list(gru_akis.MODELS)})
        if u.path == f"/api/{fam}/context":
            return send_json(gru_akis.context(q.get("scenario", ""), fam))
        if u.path != f"/api/{fam}/stream":
            return send_json({"error": "bilinmeyen uç"}, 404)
    except Exception as e:
        return send_json({"type": "error", "message": f"{type(e).__name__}: {e}"}, 500)

    h.send_response(200)
    h.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
    h.end_headers()                      # HTTP/1.0: gövde bağlantı kapanınca biter (akış)
    gen = gru_akis.stream(q.get("scenario", ""), q.get("model", "v2"), fam)
    try:
        for obj in gen:
            h.wfile.write((json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n").encode())
            h.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        pass                             # tarayıcı akışı kesti (yeniden başlat / model değişimi)
    except Exception as e:
        traceback.print_exc()
        try:
            h.wfile.write((json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}) + "\n").encode())
        except Exception:
            pass
    finally:
        gen.close()


if __name__ == "__main__":
    main()
