# 3D simülasyon için GRU kaptanları

ZIP’i açın. PROMPT.txt içindeki metni mevcut 3D simülasyon projesine erişimi olan kodlama asistanına verin. GRU V1 anlık karar modeli, GRU V2 ise güçlü manevraları daha sık örnekleyerek eğitilmiş sürümdür. Her ikisi 19 özellik ve 6 gözlemle çalışır. Arşiv simülasyon entegrasyonu içindir.

## Hızlı başlangıç

Python 3.13 ve CPU kullanılabilir. ZIP’in açıldığı kök klasörde bağımlılıkları internet erişimi varken kurun. Sonraki çalıştırmalar çevrim dışıdır.

```sh
python -m pip install -r requirements.txt
python verify.py
python -m gru_bridge finaller/final_11.json --model v2
```

macOS’ta gerekirse python3, Windows’ta py -3.13 kullanın. Test edilen sürümler Python 3.13.9, torch 2.15.0, numpy 2.3.5, pandas 2.3.3, pyproj 3.8.0. Uyumluluk aralıkları requirements.txt içinde. Farklı ortamda verify.py ile kontrol edin. Python paketleri ve 3D motor arşive dahil değildir.

## Python API

```python
from gru_bridge import frames

stream = frames("finaller/final_11.json", "v2")
current = next(stream)
following = next(stream)
print(current["state"], current["decision"], following["state"])
```

Her next çağrısı bir simülasyon adımı döndürür. Yeni bir koşu, model değişimi veya başa sarma için yeni üretici açın. Model ilk çağrıda bir kez yüklenir. Python dışındaki motorlarda aynı nesneleri stdout üzerinden alın. Her satır tam bir JSON nesnesidir. Satırlar uzun olabilir. Süreç ana render döngüsünden ayrı çalışmalı. JSON ayrıştırmadan önce satırın tamamını bekleyin. Komutun çalışma dizinini bu klasör yapın.

## Veri sözleşmesi

- model ve scenario seçilen sürüm ve senaryo kimliğidir. dt 30 saniye, elapsed_s başlangıca göre saniyedir. state.ts açık senaryolarda Unix zamanı, finallerde göreli saniyedir.
- state anlık t, ts, lat, lon, cog, sog içerir. ship içinde length_m, beam_m, draft_m vardır. 1 kn = 1852/3600 m/s. COG hareket yönüdür. Yön dönüşümü motorun koordinat sistemi ve üç boyutlu varlığın ileri eksenine bağlıdır.
- decision mevcut durumdan bir sonraki duruma giden karardır. model_cog/model_sog ham öneri, final_cog/final_sog uygulanan komuttur. s_m eksen mesafesi, e_m sağa pozitif yanal sapmadır. right_risk ve left_risk 0–1 arası göstergelerdir. nearest_m model girdisi 1.500 m ile sınırlıdır. Gerçek yakın mesafe için traffic konumlarını kullanın.
- traffic 2 deniz mili içindeki geçerli gemileri içerir. lat/lon değerleri şimdiki zamana taşınmıştır. source_ts son AIS kaydının zamanıdır. heading geçersiz veya eksikse cog kullanın. Boyutlar eksik olabilir. cpa_nm en yakın yaklaşım mesafesi, tcpa_sn yaklaşım zamanıdır. Negatif TCPA uzaklaşmaya işaret eder.
- done son kareyi, arrived çıkışa ulaşıldığını gösterir. Son karede decision null olur. Gemi konumlarını yalnız gösterim için yumuşatın. Bir sonraki karar zamanına kadar mevcut göstergeleri kullanın.
- referans/v1 ve referans/v2 yalnız test verilerini içerir. TEST.txt her model ve senaryonun iz ve CPA satır sayısını gösterir. verify.py 20 koşunun durumlarını, uygulanan komutları, CPA değerlerini, trafik kayıt zamanlarını ve çıkışı doğrular. Bu test 3D motorun görsel koordinat dönüşümünü kapsamaz.
