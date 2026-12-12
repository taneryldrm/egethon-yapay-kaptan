"""Final koşularının özeti (resmi kontrol.py fonksiyonlarıyla): seçilen model ve teslimdeki kNN çıktısı.

  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/final_ozet.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

import ortak as O

sys.path.insert(0, str(O.TESLIM))
import kontrol as K  # noqa: E402

sat = []
for kaynak, klasor in (("secilen_model", O.SONUC / "final" / "cikti"), ("teslim_knn", O.TESLIM / "cikti")):
    for p in sorted((O.TESLIM / "finaller").glob("final_*.json")):
        s = O.senaryo_oku(p); sid = s["senaryo_id"]
        iz, hata = K.iz_oku(klasor / f"iz_{sid}.csv", s)
        iz, cikti = K.cikisa_kes(iz, s)
        y = K.en_yakin_gemi(s, iz, K.trafik_hazirla(s))
        kk = O.HARITA.adim_kontrol(iz["lat"].values, iz["lon"].values)
        r = {"kaynak": kaynak, "final": sid, "adim": len(iz) - 1, "cikis": cikti,
             "karaya_oturma": int(kk["karaya_oturma"].sum()), "fizik_ihlal_adim": K.fizik_ihlal_adimi(iz, s),
             "min_mesafe_m": round(float(y.mesafe_m.min()), 1), "min_mesafe_adim": int((y.ts.iloc[int(y.mesafe_m.values.argmin())] - s["t0_ts"]) // 30),
             "carpisma_adim_50m": int((y.mesafe_m < 50).sum())}
        lg = klasor / f"karar_log_{sid}.csv"
        if lg.exists():
            L = pd.read_csv(lg)
            r.update({"koruma_mudahale": int(L.koruma_mudahale.sum()), "karar_adim": len(L),
                      "koruma_orani": round(L.koruma_mudahale.mean(), 3), "kaynak_log": ",".join(L.kaynak.unique())})
        sat.append(r)
D = pd.DataFrame(sat); D.to_csv(O.SONUC / "final" / "final_ozet.csv", index=False)
print(D.to_string(index=False))
