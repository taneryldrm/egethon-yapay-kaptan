"""
Örnek kaptan (baseline) ve teslim iskeleti.

    python calistir.py <senaryo.json> <cikti_klasoru>

cikti_klasoru içine iz_<senaryo_id>.csv ve cpa_<senaryo_id>.csv yazar.

Bu dosyayı paketteki kod/ klasörüne koyun (bogaz.py'nin yanına). eksen.csv'yi şu sırayla arar:
bu dosyanın klasörü, ../veri/, ./veri/.

Bu haliyle baseline'ı çalıştırır: 9,1 kn'ye doğru hızlanır/yavaşlar, rotayı eksen yönünden
arctan(e / 300 m) kadar eksene doğru çevirir, trafiğe bakmaz. Puanlamada baseline kadar hata
yapan iz 0 puan alır; bu dosya bir başlangıç noktasıdır, çözüm değildir.

Sizin değiştireceğiniz yerler:
  karar()          -> kendi modeliniz
  cpa_satirlari()  -> CPA/TCPA hesabınız (bu haliyle boş döner, CPA dosyası yalnızca başlık içerir)
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent
sys.path[:0] = [str(KOK), str(KOK.parent / "kod")]
from bogaz import Eksen, ilerlet  # noqa: E402


def eksen_bul():
    for yol in (KOK / "eksen.csv", KOK.parent / "veri" / "eksen.csv", KOK / "veri" / "eksen.csv"):
        if yol.exists():
            return Eksen(yol)
    raise FileNotFoundError("eksen.csv bulunamadı")


EKSEN = eksen_bul()


# ------------------------------------------------------------------ değiştireceğiniz kısım
def karar(durum, iz, trafik, senaryo):
    """
    Bir sonraki adımın rotası (derece) ve hızı (kn).
    durum : şu anki adım (t, ts, lat, lon, cog, sog)
    iz    : şimdiye kadarki adımlar (liste)
    trafik: yalnızca ts <= durum["ts"] olan trafik kayıtları (DataFrame)
    Dönen değerler sinirla() ile fizik sınırlarına kırpılır.
    """
    _, e, yon = EKSEN.s_e(durum["lat"], durum["lon"])
    rota = (float(yon[0]) - math.degrees(math.atan(float(e[0]) / 300.0))) % 360
    return rota, 9.1


def cpa_satirlari(durum, trafik, senaryo):
    """
    Bu adım için [(ts, track_id, cpa_nm, tcpa_sn), ...].
    Tanım: kurallar belgesi, Teslim > CPA ve TCPA tanımı. Bu haliyle boş döner.
    """
    return []


# ------------------------------------------------------------------ iskelet
def sinirla(durum, rota, hiz, f):
    fark = (rota - durum["cog"] + 180) % 360 - 180
    fark = max(-f["rota_degisim_max_derece"], min(f["rota_degisim_max_derece"], fark))
    alt = max(f["sog_min_kn"], durum["sog"] - f["hiz_degisim_max_kn"])
    ust = min(f["sog_max_kn"], durum["sog"] + f["hiz_degisim_max_kn"])
    return (durum["cog"] + fark) % 360, max(alt, min(ust, hiz))


def calistir(senaryo_yolu, cikti):
    s = json.loads(Path(senaryo_yolu).read_text(encoding="utf-8"))
    sid, dt, f, b = s["senaryo_id"], s["adim_sn"], s["fizik"], s["baslangic"]
    son_ts = s["t0_ts"] + s["bitis"]["max_sure_sn"]
    tum_trafik = pd.DataFrame(s["trafik"]).sort_values("ts", kind="mergesort").reset_index(drop=True)

    durum = {"t": 0, "ts": b["ts"], "lat": b["lat"], "lon": b["lon"], "cog": b["cog"], "sog": b["sog"]}
    iz, cpa = [durum], []
    while True:
        trafik = tum_trafik[tum_trafik["ts"] <= durum["ts"]]          # ileriye bakmak yasak
        cpa += cpa_satirlari(durum, trafik, s)
        if durum["lat"] >= s["bitis"]["cikis_enlemi"] or durum["ts"] + dt > son_ts:
            break
        rota, hiz = sinirla(durum, *karar(durum, iz, trafik, s), f)
        rota, hiz = round(float(rota), 6), round(float(hiz), 6)
        lat, lon = ilerlet(durum["lat"], durum["lon"], rota, hiz, dt)
        durum = {"t": durum["t"] + 1, "ts": durum["ts"] + dt, "lat": float(lat), "lon": float(lon),
                 "cog": rota, "sog": hiz}
        iz.append(durum)

    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(iz)[["t", "ts", "lat", "lon", "cog", "sog"]].to_csv(
        cikti / f"iz_{sid}.csv", index=False, float_format="%.8f")
    pd.DataFrame(cpa, columns=["ts", "track_id", "cpa_nm", "tcpa_sn"]).to_csv(cikti / f"cpa_{sid}.csv", index=False)
    print(f"{sid}: {len(iz)} adım, çıkış {'var' if durum['lat'] >= s['bitis']['cikis_enlemi'] else 'yok'}")


if __name__ == "__main__":
    for akim in (sys.stdout, sys.stderr):
        try:
            akim.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if len(sys.argv) != 3:
        sys.exit("kullanım: python calistir.py <senaryo.json> <cikti_klasoru>")
    calistir(sys.argv[1], sys.argv[2])
