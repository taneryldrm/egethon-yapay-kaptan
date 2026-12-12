"""Seçilen (dondurulmuş) modeli finallerde internetsiz çalıştırır — teslim/ klasörüne YAZMAZ.

  deneyler/.venv/bin/python -I deneyler/model_karsilastirma/final_kos.py <model_adi> <cikti_klasoru> [senaryo.json ...]

Senaryo verilmezse teslim/finaller/*.json. İnternet: soket bağlantısı ve DNS engellenir (kullanılırsa hata verir).
Her final için iz_<id>.csv, cpa_<id>.csv ve karar_log_<id>.csv (önerilen / uygulanan komut) yazılır.
"""
import socket
import sys
from pathlib import Path


def _internet_yok(*a, **k):
    raise RuntimeError("internet erişimi engellendi (final koşusu çevrim dışı olmalı)")


socket.socket.connect = _internet_yok          # bağlantı ve ad çözümleme engellenir
socket.socket.connect_ex = _internet_yok
socket.create_connection = _internet_yok
socket.getaddrinfo = _internet_yok

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402

import ortak as O  # noqa: E402
from modeller import Model  # noqa: E402


def main():
    ad, cikti = sys.argv[1], Path(sys.argv[2])
    yollar = [Path(p) for p in sys.argv[3:]] or sorted((O.TESLIM / "finaller").glob("final_*.json"))
    ayrim = json.loads((O.VERI / "ayrim.json").read_text())
    model = Model.yukle(O.MODELLER / ad)
    print(f"model: {ad} ({model.meta['tur']}), dosya: {model.meta['yuklu_dosya']}")
    cikti.mkdir(parents=True, exist_ok=True)
    for p in yollar:
        s = O.senaryo_oku(p)
        k = O.OgrenilmisKaptan(model, O.KnnProfil(ayrim["egitim_track"]), "model:" + ad)
        iz, cpa, log = O.kos(s, k)
        sid = s["senaryo_id"]
        iz.to_csv(cikti / f"iz_{sid}.csv", index=False, float_format="%.8f")
        cpa.to_csv(cikti / f"cpa_{sid}.csv", index=False)
        log.to_csv(cikti / f"karar_log_{sid}.csv", index=False)
        print(f"{sid}: {len(iz)} adım, çıkış {'var' if iz.lat.iloc[-1] >= s['bitis']['cikis_enlemi'] else 'yok'}, "
              f"koruma {int(log.koruma_mudahale.sum())}/{len(log)} adım, kaynak {log.kaynak.unique().tolist()}")


if __name__ == "__main__":
    main()
