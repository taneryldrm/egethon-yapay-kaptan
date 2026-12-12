# Yapay Kaptan — kod

    pip install -r requirements.txt
    python kod/calistir.py finaller/<senaryo_id>.json cikti      # paket kökünden, her final için
    python kontrol.py finaller cikti

İnternet gerekmez, rastgelelik yoktur (aynı girdi -> bit düzeyinde aynı iz). Bir final ~2-3 sn sürer.

## Karar zinciri (her 30 sn'lik adım, yalnızca ts <= T trafik kayıtları)
1. **Model (öğrenilmiş kaptan)** — `kaptan/reference.py: ReferenceModel.profile_state`
   Eğitim verisi: 53 günlük AIS'ten çıkarılan güneyden kuzeye tanker geçişleri (`data/model/profiles.npz`:
   her geçişin orta hat boyunca 25 m'lik ızgarada yanal konum, hız, pruva, dönüş hızı profili).
   Senaryodaki gemiye boy / su çekimi / genişlik ve başlangıç durumu (yanal konum, son ~1 dk hız) en yakın
   40 geçiş bulunur, ağırlıklı medyan yol/hız profili çıkarılır; başlangıçtaki fark üstel sönümle taşınır.
   Hiperparametreler (k=40, durum ağırlığı 1, lambda_d=6000 m, lambda_v=20000 m, kalıcı hız payı 0,3)
   `egitim/model_eval.py` ile 377 geçişte bırak-birini-dışarıda puanlama ölçüsüyle seçildi.
2. **Güvenlik katmanı** — `kaptan/safety.py` trafiğe göre profil üzerinde yanal ofset/hız seçer (örnekleme MPC).
3. **Dümen** — ofsetli profil yolunun ileri bakış noktasına rota, profil/güvenlik hızı.
4. **Adım koruması** — `koruma.py`: resmi çarpışma tanımıyla (son 180 sn kaydı, ileri taşınmış) 30-120 sn
   içinde trafiğe pay altında yaklaşma ya da kurtarılamaz biçimde sığ suya/karaya yönelme varsa modele en
   yakın güvenli rota/hız seçilir. Finallerde adımların ~%2'sinde devreye girer.
5. Fizik sınırlarına kırpma, resmi `ilerlet` ile ilerletme; CPA/TCPA kurallar 8.4'e göre (`cpa_satirlari`).

## Dosyalar
- `calistir.py`, `koruma.py`, `kaptan/` (model, güvenlik, gemi dinamiği), `data/model/` (eğitilmiş profiller,
  orta hat, dinamik parametreleri), `bogaz.py`, `harita_kontrol.py`, `eksen.csv`, `veri/` (statik harita)
- `egitim/`: veri temizleme (`clean_ais.py`), geçiş çıkarma (`extract_transits.py`), profil modeli
  (`build_reference.py`), gemi dinamiği (`fit_dynamics.py`), davranış klonlama modeli (`build_bc_dataset.py`,
  `train_bc.py`), simülatörde kaptan karşılaştırması (`eval_all.py`, `compare_captains.py`), puanlama
  ölçüsüyle model/hiperparametre seçimi (`model_eval.py`). Bunlar proje kökündeki `data/raw` verisiyle çalışır.

## Anomali tespiti (kriter 20)
- `kaptan/anomali.py`: 8 nedensel dedektör (konum sıçraması, hız tutarsızlığı, AIS karartma, pruva–rota farkı,
  ters yön, şeritte durma, ani hız değişimi, ani dönüş). Her kayıt yalnızca aynı geminin önceki kayıtlarıyla
  değerlendirilir. Ters yön, ≥100 m gemilerden öğrenilen akış alanına göre bulunur (`data/model/akis_alani.npz`).
- `egitim/anomali_tespit.py`: 53 günlük veri + 377 resmi geçişte Isolation Forest. Proje kökünden çalıştırılır.
- Anomali tespiti iz üretimini etkilemez; `calistir.py` bu modülü kullanmaz.
