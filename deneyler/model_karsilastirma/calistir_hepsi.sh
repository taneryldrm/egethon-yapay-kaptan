#!/usr/bin/env bash
# Model karşılaştırma deneyinin tamamı (proje kökünden): bash deneyler/model_karsilastirma/calistir_hepsi.sh
# Teslim klasörüne ve mevcut model dosyalarına yazmaz; her şey deneyler/model_karsilastirma/ altına gider.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=deneyler/model_karsilastirma
if [ ! -x deneyler/.venv/bin/python ]; then
  /opt/homebrew/bin/python3.14 -m venv deneyler/.venv     # CatBoost'un Python 3.15 wheel'i yok -> 3.14
  deneyler/.venv/bin/python -m pip install -r $D/requirements.txt
fi
PY="deneyler/.venv/bin/python -I"

$PY $D/veri_hazirla.py                                      # ayrım + ortak veri seti + ayrılmış senaryolar
$PY $D/egit.py mlp gru cnn catboost ridge rf                # aynı veri, aynı ayrım
$PY $D/kos_degerlendir.py gercek ornek knn mlp gru cnn catboost ridge rf   # açık + doğrulama + test, kapalı döngü
$PY $D/rapor.py                                             # metrik tablosu, seçim (doğrulama puanı), acik_03 grafiği
SEC=$($PY -c "import json;print(json.load(open('$D/sonuclar/secim.json'))['secilen_model'])")
$PY $D/egit.py "$SEC" catboost --trafiksiz                  # ablasyon: seçilen model (+CatBoost) trafik girdisi olmadan
$PY $D/kos_degerlendir.py "${SEC}_trafiksiz" catboost_trafiksiz --gruplar acik dogrulama test
$PY $D/rapor.py                                             # ablasyon satırlarıyla tabloyu yenile
$PY $D/denetim.py "$SEC" mlp gru cnn catboost               # girdiler, acik_03 örnek adım, gelecek kaydı testi
# finaller: dondurulmuş model, internetsiz; resmi kontrol + tekrar koşusu bayt karşılaştırması
$PY $D/final_kos.py "$SEC" $D/sonuclar/final/cikti
$PY $D/final_kos.py "$SEC" $D/sonuclar/final/cikti_tekrar
(cd teslim && ../deneyler/.venv/bin/python -I kontrol.py finaller ../$D/sonuclar/final/cikti)
$PY $D/final_ozet.py
for f in $D/sonuclar/final/cikti/iz_*.csv $D/sonuclar/final/cikti/cpa_*.csv $D/sonuclar/final/cikti/karar_log_*.csv; do
  cmp "$f" "$D/sonuclar/final/cikti_tekrar/$(basename "$f")" && echo "aynı: $(basename "$f")"
done
