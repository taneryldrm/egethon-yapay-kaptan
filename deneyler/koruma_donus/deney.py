"""Koruma dönüş tahmini deneyi: eski/politika kaptanı x dönüş tahmini kapalı/açık, kapalı döngüde.

Seçim YALNIZCA doğrulama senaryolarıyla yapılır (eğitim geçişlerinden üretilen tekrar senaryoları + 3 açık senaryo;
politika her senaryoda o gemiyi görmemiş kat modelini, iki kaptan da o geçişi hariç tutan kNN profilini kullanır).
Finaller yalnızca bilgi için koşulur, karar onlara bakılarak verilmez.

  .venv/bin/python -I deneyler/koruma_donus/deney.py <calisma_klasoru> [--her 8]
"""
import argparse, importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

GEMI = Path(__file__).resolve().parents[2]
KOD = GEMI / "teslim/kod"
sys.path[:0] = [str(KOD)]
sp = importlib.util.spec_from_file_location("pd_", KOD / "egitim/politika_degerlendir.py")
PD = importlib.util.module_from_spec(sp); sp.loader.exec_module(PD)
import numpy as np, pandas as pd  # noqa: E402


def kos(is_):
    import calistir as C, koruma
    yol, cikti, tur, donus, kat, haric, ek = is_
    koruma.DONUS_TAHMINI = donus
    r = C.calistir(yol, cikti, tur, kat=kat, exclude=haric)
    return PD.olc(yol, cikti, {**ek, "kaptan": tur, "donus": donus, "koruma_mudahale": r["mudahale"], "adim": r["adim"]})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("calisma"); ap.add_argument("--her", type=int, default=8)
    a = ap.parse_args()
    W = Path(a.calisma); (W / "senaryo").mkdir(parents=True, exist_ok=True)
    bilgi = json.loads((KOD / "data/model/politika/model_bilgi.json").read_text(encoding="utf-8"))
    sablon = {k: v for k, v in json.loads((PD.TESLIM / "acik/acik_01.json").read_text(encoding="utf-8")).items()
              if k in ("format_surumu", "adim_sn", "fizik", "bitis", "cpa_kontrol")}
    z = np.load(KOD / "data/model/profiles.npz", allow_pickle=True)
    tids = [t for t in z["transit_id"] if t in bilgi["kat_gecis"]][:: a.her]
    cat = pd.read_csv(PD.VERI / "transits_catalog.csv").set_index("transit_id")
    pts = pd.read_parquet(PD.VERI / "transit_points.parquet", columns=["transit_id", "ts", "lat", "lon", "sog", "cog"])
    st = pd.read_parquet(PD.VERI / "vessels_static.parquet").sort_values("date").groupby("track_id")[
        ["length_m", "beam_m", "draft_m", "ship_type"]].last()
    var = [(t, d) for t in ("eski", "politika") for d in (False, True)]
    isler = []
    for tid in tids:
        yol = W / "senaryo" / f"tekrar_{tid}.json"
        if not yol.exists():
            yol.write_text(json.dumps(PD.senaryo_uret(tid, cat, pts, st, sablon)), encoding="utf-8")
        for t, d in var:
            isler.append((str(yol), str(W / f"tekrar_{t}_{int(d)}"), t, d, bilgi["kat_gecis"][tid], [tid], {"grup": "tekrar", "senaryo": tid}))
    K = pd.read_csv(GEMI / "data/raw/v1_1/veri/gecis_katalogu.csv", dtype={"passage_id": str}); catr = cat.reset_index()
    for f in sorted((PD.TESLIM / "acik").glob("*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        tr_id = int(K[(K.giris_ts - s["t0_ts"]).abs() < 120].track_id.iloc[0])
        c = catr[(catr.track_id == tr_id) & (catr.direction == "S2N") & ((catr.t_in - s["t0_ts"]).abs() < 3600)]
        haric = [c.transit_id.iloc[0]] if len(c) else None
        for t, d in var:
            isler.append((str(f), str(W / f"acik_{t}_{int(d)}"), t, d, bilgi["kat_gemi"].get(str(tr_id)), haric, {"grup": "acik", "senaryo": f.stem}))
    for f in sorted((PD.TESLIM / "finaller").glob("*.json")):
        for t, d in var:
            isler.append((str(f), str(W / f"final_{t}_{int(d)}"), t, d, None, None, {"grup": "final", "senaryo": f.stem}))
    with ProcessPoolExecutor(8) as ex:
        R = pd.DataFrame(list(ex.map(kos, isler)))
    R.to_csv(W / "sonuclar.csv", index=False)
    for grup in ("tekrar", "acik", "final"):
        G = R[R.grup == grup]
        o = G.groupby(["kaptan", "donus"]).agg(senaryo=("senaryo", "count"), cikis=("cikis", "mean"),
                                               fizik=("fizik_ihlal_adim", "sum"), karaya=("karaya_adim", "sum"),
                                               alti50=("alti50_adim", lambda x: int((x > 0).sum())),
                                               en_yakin_min=("en_yakin_m", "min"), en_yakin_p10=("en_yakin_m", lambda x: x.quantile(.1)),
                                               mudahale=("koruma_mudahale", "sum"), adim=("adim", "sum"),
                                               **({"yol_m": ("yol_m", "mean"), "zaman_sn": ("zaman_sn", "mean"), "hiz_kn": ("hiz_kn", "mean")}
                                                  if "yol_m" in G and G.yol_m.notna().any() else {}))
        o["mudahale"] = o.mudahale / o.adim
        print(f"\n=== {grup} ===\n" + o.drop(columns="adim").round(3).to_string())


if __name__ == "__main__":
    main()
