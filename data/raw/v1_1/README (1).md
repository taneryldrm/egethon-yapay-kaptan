# Boğaz Tanker Hackathonu – Veri Paketi

İstanbul Boğazı'nı güneyden kuzeye geçen tankerlerin AIS verisi, Boğaz'ın statik haritası ve iki yardımcı Python modülü. Görev, senaryo dosyasının alanları, CPA/TCPA tanımı, teslim biçimi ve puanlama kurallar belgesindedir.

## İçerik

```
veri/
  ais/                       53 günlük AIS verisi 
  gecis_katalogu.csv         461 tanker geçişi, geçiş başına bir satır
  kesilmis_gecisler.csv      Kalite filtresinden geçen 377 geçişin AIS kayıtları
  statik_harita.geojson      1:22.000 ölçekli harita: kara, derinlik alanları, köprüler, trafik ayırım şeritleri
  harita_kapsami.geojson     Haritanın kapsadığı alanın sınırı
  eksen.csv                  Boğaz boyunca referans eksen (tankerlerin ortalama yolu)
kod/
  bogaz.py                   Eksene göre konum (s, e) hesabı ve gemiyi ilerletme
  harita_kontrol.py          Karaya oturma kontrolü (puanlamadaki kuralın aynısı)
senaryolar/
  acik_01.json … acik_03.json   Açık deneme senaryoları; final senaryolarıyla aynı biçimde, gerçek iz dahil
dokuman/
  harita_ve_ais.png          Haritanın ve geçişlerin genel görünümü
```

## Başlangıç

Paketin kök klasöründe:

```python
import json, sys
import pandas as pd

sys.path.insert(0, "kod")
from bogaz import Eksen, ilerlet
from harita_kontrol import HaritaKontrol

katalog = pd.read_csv("veri/gecis_katalogu.csv", dtype={"passage_id": str})
eksen = Eksen("veri/eksen.csv")
hk = HaritaKontrol("veri")

s = json.load(open("senaryolar/acik_01.json", encoding="utf-8"))
gercek = pd.DataFrame(s["gercek_iz"])
s_m, e_m, yon = eksen.s_e(gercek["lat"], gercek["lon"])
print("karaya oturma adımı:", hk.karaya_oturma_adimi(gercek["lat"], gercek["lon"]))
```



## Kolonlar

gecis_katalogu.csv

| Kolon | Anlamı |
|---|---|
| `giris_ts`, `cikis_ts` | Giriş (41,02° K) ve çıkış (41,22° K) kapısını geçiş zamanı |
| `sure_dk` | Geçiş süresi (dk) |
| `kayit` | Geçiş süresince AIS kayıt sayısı |
| `medyan_sn`, `en_buyuk_sn` | Kayıtlar arasındaki medyan ve en uzun aralık (sn) |
| `bosluk_sn`, `bosluk_orani` | 60 sn'den uzun aralıkların toplamı (sn) ve geçiş süresine oranı (%) |
| `ort_hiz_kn` | Ortalama hız (kn) |
| `durma_dk` | Hızın 0'a düştüğü süre (dk) |
| `track_id` | Gemi kimliği |
| `gun` | Geçişin UTC günü |
| `length_m`, `beam_m`, `draft_m` | Boy, genişlik, su çekimi (m) |
| `ship_type` | AIS gemi tipi (80–89 tanker) |
| `passage_id` | Geçiş kimliği: `track_id` ve `giris_ts` |
| `sinif` | Boy sınıfı: `<120`, `120–160`, `160–200`, `200–250`, `250+`, `Bilinmiyor` |
| `egitime_uygun`, `kesilmis_veri_var` | Kalite filtresinden geçti ve kayıtları `kesilmis_gecisler.csv`'de var. İki kolon aynıdır. |
| `veri_hatasi` | Kayıtlarında hatalı AIS değeri bulunan geçiş. `egitime_uygun` olsa da kullanmadan önce kontrol edin. |

kesilmis_gecisler.csv

| Kolon | Anlamı |
|---|---|
| `ts`, `lat`, `lon`, `sog`, `cog`, `heading` | AIS kaydı |
| `rot_raw`, `rot_deg_min` | Dönüş hızı: AIS'teki ham değer ve derece/dk karşılığı |
| `phase` | `on_gozlem`: girişten önceki 300 sn. `gecis`: girişten çıkışa. `kenar`: bu aralığın hemen öncesindeki ve hemen sonrasındaki birer kayıt. |
| `relative_ts` | Giriş anına göre saniye (girişte 0) |
| `passage_id`, `track_id` | Katalogdaki geçiş ve gemi |

## Birimler

- Zaman: UTC Unix saniyesi. Final senaryolarında başlangıca göre görelidir.
- Konum: WGS84 derece.
- Hız: knot.
- Rota ve pruva: gerçek kuzeye göre derece.
- Ölçü ve mesafe: metre.
- `e`: eksene yanal uzaklık. Eksen yönünde (kuzeye) giderken sağ taraf pozitiftir.

## Dikkat edilecekler

- AIS kayıtları ham haliyle verilmiştir. Geçersiz değerler (lat 91, lon 181, sog 102.3, cog 360) ve boş alanlar (özellikle heading ve ROT) bulunur. Alanların anlamı için ITU-R M.1371'e bakabilirsiniz.
- Açık senaryolardaki `gercek_iz` ham AIS kaydıdır, yaklaşık 10 sn aralıklıdır. Teslim edilecek iz 30 sn adımlıdır.
- Senaryo dosyası trafiğin tamamını içerir, ama yapay kaptan her adımda yalnızca o ana kadar gelmiş kayıtları kullanabilir.
- Trafikte aynı gemi için aynı zaman damgalı birden fazla kayıt olabilir. Dosyada sonra gelen kullanılır.
- CSV dosyaları UTF-8'dir. Excel'de açarken kodlamayı UTF-8 seçin.
- `Eksen.s_e` her nokta için bütün eksen parçalarını birlikte hesaplar. 200 bin satırlık bir tabloyu tek seferde vermeyin, birkaç bin satırlık parçalar halinde verin.
- `s_e` tek nokta verilse de uzunluğu 1 olan diziler döndürür.
