"""final_12 karaya oturma incelemesi: calistir.py döngüsünün aynısı, her adımda model önerisi, koruma çıktısı,
koruma değerlendirmesi (ilk adım yasak alana değiyor mu, kurtarılabilir mi, trafik payı) ve karaya uzaklık loglanır.

  deneyler/.venv/bin/python -I deneyler/catboost_politika/final12_incele.py [politika|catboost]
"""
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent
KOD = KOK.parents[1] / "teslim" / "kod"
sys.path[:0] = [str(KOD)]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402

import calistir as C  # noqa: E402
import koruma  # noqa: E402
from bogaz import ilerlet  # noqa: E402
from kaptan.politika import PolitikaKaptan  # noqa: E402

sys.argv = [a for a in sys.argv if a != "--ayrinti"] + (["--ayrinti"] if "--ayrinti" in sys.argv else [])
tur = sys.argv[1] if len(sys.argv) > 1 else "catboost"
s = json.loads((KOD.parent / "finaller" / "final_12.json").read_text(encoding="utf-8"))
dt, f, b = s["adim_sn"], s["fizik"], s["baslangic"]
tum = pd.DataFrame(s["trafik"])
for k in ("ts", "track_id", "lat", "lon", "sog", "cog", "heading", "length_m", "beam_m", "ship_type"):
    if k not in tum:
        tum[k] = np.nan
    tum[k] = pd.to_numeric(tum[k], errors="coerce")
tum = tum.dropna(subset=["ts", "track_id", "lat", "lon"])
tum = tum[(tum["lat"].abs() <= 90) & (tum["lon"].abs() <= 180)].sort_values("ts", kind="mergesort").reset_index(drop=True)
ts_ = tum["ts"].values
kap = PolitikaKaptan(s, C.goruntu, model_dir=(KOK / "model") if tur == "catboost" else None)
ayar = dict(C.KORUMA_AYAR["politika"])
ayar.update(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})       # deneme: koruma ayarı üzerine yazma
if ayar.pop("bellek", False):
    ayar["bellek"] = {}
H = C.HARITA
yasak = shapely.union_all([H.kara, H.sig_su])
durum = {"t": 0, "ts": b["ts"], "lat": b["lat"], "lon": b["lon"], "cog": b["cog"], "sog": b["sog"]}
log = []
while durum["lat"] < s["bitis"]["cikis_enlemi"] and durum["ts"] + dt <= s["t0_ts"] + s["bitis"]["max_sure_sn"]:
    trafik = tum.iloc[: np.searchsorted(ts_, durum["ts"], side="right")]
    w = C.son_kayitlar(trafik, durum["ts"], 180)
    m_r, m_v = kap.karar(durum, w, C.statik_bilgi(trafik), dt)
    r1, v1 = C.sinirla(durum, m_r, m_v, f)
    trf = koruma._trafik_konumlari(w, float(durum["ts"]), dt, ayar.get("n", 4))
    deg = koruma._en_iyi_devam(durum, r1, v1, trf, dt, ayar.get("n", 4), H, C.EKSEN, f["rota_degisim_max_derece"],
                               ayar.get("devamlar", ("eksen",)))
    r2, v2 = koruma.guvenli(durum, r1, v1, w, f, dt, H, C.EKSEN, gecmis=trafik, **ayar)
    r3, v3 = C.sinirla(durum, r2, v2, f)
    r3, v3 = round(float(r3), 6), round(float(v3), 6)
    lat, lon = ilerlet(durum["lat"], durum["lon"], r3, v3, dt)
    seg = shapely.linestrings([(durum["lon"], durum["lat"]), (float(lon), float(lat))])
    _, e, yon = C.EKSEN.s_e(durum["lat"], durum["lon"])
    log.append({"t": durum["t"], "dk": round(durum["t"] * 0.5, 1), "e_m": round(float(e[0])), "eksen_yon": round(float(yon[0])),
                "cog": round(durum["cog"], 1), "sog": round(durum["sog"], 2),
                "model_rota": round(m_r, 1), "model_hiz": round(m_v, 2), "uyg_rota": round(r3, 1), "uyg_hiz": round(v3, 2),
                "oneri_ilk_adim_yasak": deg[0], "oneri_kurtarilamaz": deg[1], "oneri_trafik_ihlal": deg[3],
                "mudahale": abs(((r3 - r1 + 180) % 360) - 180) > 1e-6 or abs(v3 - v1) > 1e-6,
                "yasaga_uzaklik_m": round(float(shapely.distance(yasak, shapely.points(durum["lon"], durum["lat"]))) * 111000 * 0.75),
                "karaya_oturdu": bool(shapely.intersects(yasak, seg)),
                "trafik_2nm": int(len(w))})
    durum = {"t": durum["t"] + 1, "ts": durum["ts"] + dt, "lat": float(lat), "lon": float(lon), "cog": r3, "sog": v3}
L = pd.DataFrame(log)
L.to_csv(KOK / f"final12_{tur}_log.csv", index=False)
k = L.index[L.karaya_oturdu]
print(tur, sys.argv[2:] , "karaya oturan adımlar:", L.t[k].tolist(), "müdahale", int(L.mudahale.sum()), "/", len(L))
if len(k) and "--ayrinti" in sys.argv:
    a = max(0, k[0] - 12)
    pd.set_option("display.width", 250)
    print(L.iloc[a: k[-1] + 3].drop(columns=["trafik_2nm"]).to_string(index=False))
