"""Canlı model kaptanlarını (GRU: gru/gru_bridge, MLP: mlp/mlp_bridge) görüntüleyiciye bağlayan ince katman.

Tanker hareketini model + paketin kendi güvenlik katmanı üretir; bu modül yalnızca
`<aile>_bridge.frames()` üreticisini çağırır ve her kareyi satır başına bir JSON olarak verir.
Fizik, normalizasyon, özellik sırası, ağırlıklar ve karar periyodu paketin içindedir,
burada değiştirilmez ve tekrarlanmaz. Çıkarım yerel, çevrim dışıdır.

Her kareye yalnızca gösterim için `ui` eklenir: ham model önerisi (model_cog/model_sog)
ile uygulanan komutun (final_cog/final_sog) farkının nedeni:
  - limit:  ham öneri fizik sınırlarının (dönüş/hız değişimi/hız aralığı) dışındaydı
  - safety: uygulanan komut, sınırlanmış ham öneriden farklı → güvenlik katmanı başka bir manevra seçti
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMILIES = {"gru": ROOT / "gru", "mlp": ROOT / "mlp"}    # aile -> ZIP'in açıldığı klasör (<aile>_bridge içerir)
GRU_DIR = FAMILIES["gru"]
MODELS = ("v1", "v2")
GUARD_MODELS = ("v1g", "v2g")    # GRU + gövde koruması (kaptan/gru_govde); orijinal v1/v2 değişmez


def _dir(family):
    if family not in FAMILIES:
        raise ValueError(f"bilinmeyen model ailesi: {family}")
    return FAMILIES[family]
_TOL = 1e-5


def scenario_paths(family="gru"):
    """senaryo_id -> json yolu (3 açık + 7 final, ZIP'teki dosyalar)."""
    out = {}
    for sub in ("senaryolar", "finaller"):
        for p in sorted((_dir(family) / sub).glob("*.json")):
            out[p.stem] = p
    return out


def _frames(family):
    import importlib
    d = str(_dir(family))
    if d not in sys.path:
        sys.path.insert(0, d)
    # torch burada yüklenir; hata görünür biçimde yukarı çıkar (başka kaptana geçilmez)
    return importlib.import_module(f"{family}_bridge").frames


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def classify(decision, fizik):
    """Ham öneri → uygulanan komut farkını sınıflandır (yalnızca gösterim; gemiyi hareket ettirmez)."""
    if not decision:
        return None
    cog, sog = decision["cog"], decision["sog"]
    turn, change = fizik["rota_degisim_max_derece"], fizik["hiz_degisim_max_kn"]
    lo, hi = max(fizik["sog_min_kn"], sog - change), min(fizik["sog_max_kn"], sog + change)
    raw_d = _wrap(decision["model_cog"] - cog)
    clip_d = min(max(raw_d, -turn), turn)
    clip_s = min(max(decision["model_sog"], lo), hi)
    limit = abs(clip_d - raw_d) > _TOL or abs(clip_s - decision["model_sog"]) > _TOL
    safety = (abs(_wrap(decision["final_cog"] - (cog + clip_d))) > _TOL
              or abs(decision["final_sog"] - clip_s) > _TOL)
    return {"limit": bool(limit), "safety": bool(safety)}


def stream(scenario_id, model, family="gru"):
    """İlk satır meta, sonra her 30 sn'lik simülasyon adımı için bir kare, en sonda 'end'."""
    paths = scenario_paths(family)
    if scenario_id not in paths:
        raise ValueError(f"bilinmeyen senaryo: {scenario_id}")
    guard = family == "gru" and model in GUARD_MODELS
    if model not in MODELS and not guard:
        raise ValueError(f"bilinmeyen model: {model}")
    path = paths[scenario_id]
    scn = json.loads(path.read_text(encoding="utf-8"))
    yield {"type": "meta", "scenario": scenario_id, "model": model, "family": family, "dt": scn["adim_sn"],
           "t0_ts": scn["t0_ts"], "max_sure_sn": scn["bitis"]["max_sure_sn"],
           "cikis_enlemi": scn["bitis"]["cikis_enlemi"], "ship": scn["gemi"], "fizik": scn["fizik"]}
    fizik = scn["fizik"]
    del scn                                   # gercek_iz / trafik modele buradan hiç gitmez
    frames = _frames(family)
    if guard:                                 # aynı GRU + gru_bridge güvenlik katmanı, üstüne gövde denetçisi
        from kaptan import gru_govde
        frames = lambda p, m: gru_govde.frames(p, m[:2])
    for fr in frames(path, model):            # her yeni koşu = yeni üretici (model bir kez yüklenir)
        fr["type"] = "frame"
        d = fr["decision"]
        if guard and d:                       # güvenlik etiketi gru_bridge komutuna göre; gövde müdahalesi ayrı
            fr["ui"] = classify(dict(d, final_cog=d["bridge_cog"], final_sog=d["bridge_sog"]), fizik)
            fr["ui"]["hull"] = bool(fr["hull"]["intervened"])
        else:
            fr["ui"] = classify(d, fizik)
        fr["model"] = model
        yield fr
    yield {"type": "end"}


_CTX = {}


def context(scenario_id, family="gru"):
    """Yalnızca çizim için sahne bağlamı: şerit/köprü (mevcut kayıttan), AIS anomalileri ve
    açık senaryolarda gerçek kaptanın izi (gösterim katmanı; modele verilmez)."""
    if (family, scenario_id) in _CTX:
        return _CTX[(family, scenario_id)]
    paths = scenario_paths(family)
    if scenario_id not in paths:
        raise ValueError(f"bilinmeyen senaryo: {scenario_id}")
    scn = json.loads(paths[scenario_id].read_text(encoding="utf-8"))
    t0 = scn["t0_ts"]
    out = {"scenario": scenario_id, "t0_ts": t0, "chart": {}, "anomalies": [], "ghost": None}
    for k in ("teslim", "eski", "catboost", "profile"):
        rp = ROOT / "runs" / f"{scenario_id}__{k}" / "result.json"
        if rp.exists():
            D = json.loads(rp.read_text())
            out["chart"] = D.get("chart") or {}
            out["anomalies"] = [dict(a, t=a["t"] - t0, t_end=a["t_end"] - t0) for a in D.get("anomalies") or []]
            break
    g = scn.get("gercek_iz") or []
    if g:
        out["ghost"] = {"t": [p["ts"] - t0 for p in g], "lat": [p["lat"] for p in g], "lon": [p["lon"] for p in g],
                        "heading": [p["heading"] if p.get("heading") is not None and p["heading"] < 360 else p["cog"]
                                    for p in g]}
    _CTX[(family, scenario_id)] = out
    return out
