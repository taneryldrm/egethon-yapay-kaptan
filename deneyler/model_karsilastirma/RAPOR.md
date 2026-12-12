# Model karşılaştırma deneyi — 30 sn rota/hız modelleri (12 Aralık 2026)

Teslim kodu (`teslim/`) ve mevcut model dosyaları **değiştirilmedi**. Her şey `deneyler/model_karsilastirma/` altında.
Ortam: `deneyler/.venv` (Python 3.14; CatBoost'un 3.15 paketi yok). Sürümler: `requirements_surumler.txt`.

## Kısa sonuç

- Dört ana model (MLP, GRU, zamansal 1B CNN, CatBoost) ile Ridge ve Random Forest aynı veriyle ve aynı ayrımla eğitildi ve kapalı döngüde koşturuldu.
- **Tek adımda** hepsi "rotayı/hızı aynen tut" tahmininden iyi. En iyisi CatBoost: doğrulamada 1,88° / 0,47 kn (aynen tut: 3,22° / 0,82 kn).
- **Kapalı döngüde** yeni modellerin hiçbiri kNN profil + güvenlik kaptanına yaklaşamadı. Tek adım hataları birikiyor; modeller eksen çevresinde ±300 m'ye kadar salınıyor ve hızları kayıyor (`sonuclar/acik_03_se.png`).
- Önceden belirlenen seçim ölçüsü (doğrulama grubunda ortalama tahmini puan, kriter 1–3, /15) **Ridge**'i seçti: 2,20. kNN aynı grupta 3,11 aldı. Ridge'in testteki puanı 2,36; MLP'ninki 3,33. Yani seçim test grubuna genellenmedi, modeller arasındaki farklar 12 senaryoluk doğrulamada gürültü düzeyinde.
- Ridge, 7 finalde resmî `kontrol.py`'den biçim/fizik/karaya oturma açısından geçti. Ancak **final_06'da 48 m ve final_10'da 44 m** geçiş var; bu iki finalde 1–3. maddeler sıfırlanır. Teslimdeki kNN çıktısında böyle bir durum yok.
- **Öneri:** teslimde kNN profil + güvenlik kalmalı. Bu deney sunumda "öğrenilmiş politikaları denedik, kapalı döngüde neden kNN'in gerisinde kaldıklarını ölçtük" diye kullanılabilir.

## Veri ve ayrım (`veri/ayrim.json`)

- Tanker hareketi ve hedefler: paketteki `kesilmis_gecisler.csv` (377 uygun geçişten 3 `veri_hatasi` çıkarıldı → 374).
- Çevre trafiği: 53 günlük ham AIS'in temizlenmiş hali (`data/processed/traffic`, statik bilgi `vessels_static.parquet`). Senaryolarla aynı olsun diye yalnızca `harita_kapsami.geojson` içindeki kayıtlar alındı; açık senaryolardaki trafiğin bu alanla sınırlı olduğu doğrulandı.
- Ayrım gemi (track_id) bazında, tohum 2026:

| grup | gemi | geçiş | örnek (30 sn karar anı) | kullanım |
|---|---|---|---|---|
| eğitim | 256 | 340 | 65.660 | eğitim, kNN profili |
| doğrulama | 12 (≥250 m) | 12 | 2.249 | erken durdurma, Ridge alfa seçimi, **model seçimi** |
| test | 12 (≥250 m) | 16 | 2.879 | yalnızca rapor |
| açık | 3 (acik_01–03 tankerleri: 12781, 16192, 3832) | 6 | 1.193 | yalnızca rapor |

- Finaller model seçiminde, hiperparametre ayarında ve eğitimde kullanılmadı; yalnızca en sonda dondurulmuş modelle koşuldu.
- Ortak veri seti bir kez üretildi (`veri/ornekler.npz`, `veri/ornek_meta.parquet`) ve bütün modellerde aynen kullanıldı.
- Doğrulama ve test geçişleri için resmî biçimde senaryo üretildi (`senaryolar/`, trafik ayrı parquet dosyasında).

## Girdiler ve hedefler (ayrıntı: `sonuclar/denetim/model_girdileri.md`)

- Dizi: karar anı dahil 11 zaman noktası (T−300 … T, 30 sn) × 38 kolon + 9 sabit kolon. MLP, CatBoost, Ridge ve RF bunu 427 uzunluklu düz vektör olarak, GRU ve CNN kronolojik dizi olarak alır.
- Kendi gemi (5): s, e, (rota − eksen yönü), hız, kayıt-eksik bayrağı. Her nokta t için `ts ≤ t` olan son kendi kaydı t'ye taşınır.
- Trafik (33): 1 nm / 2 nm içindeki gemi sayısı; en yakın 3 gemi için göreli konum (ileri/sancak), göreli hız, CPA, TCPA, boy, var bayrağı; en küçük CPA, onun TCPA'sı, CPA<300 m sayısı; öndeki gemi mesafesi ve göreli hız. Her nokta t için yalnızca `t−180 ≤ ts ≤ t` kayıtları kullanılır (resmî tanım: gemi başına son kayıt, kendi rota/hızıyla t'ye taşınır). Eksik gözlemler 0 ile doldurulur ve bayrakla işaretlenir.
- Sabit (9): boy, en, su çekimi + kNN profili (yalnızca eğitim gemilerinden, eğitim örneklerinde gemi kendisi hariç): profilin s+0/500/1000/2000 m'deki e farkı ile s ve s+1000 m'deki hızı.
- Hedefler (2): sonraki 30 sn'nin rotası (eksen yönüne göre, dairesel fark −180…180) ve hızı. Bunlar gerçek izin T ve T+30 anlarındaki ara değerinden hesaplanır. Gelecekteki tanker kaydı yalnızca hedefte kullanılır.
- Eğitim ve koşu aynı fonksiyonları kullanır (`ortak.py`). acik_03'te gerçek geçmiş koşu kodundan geçirildiğinde kendi gemi, sabit ve profil girdileri eğitim verisiyle **birebir aynı** çıktı (fark 0). Trafik girdilerinde ortalama 0,17 (ölçekli birim) fark var; nedeni kaynak verinin farklı olması: senaryo dosyasında temizlenmiş AIS'e göre ~%6 daha az kayıt var. Bunun ~%60'ı kapsama alanıyla açıklanıyor, gerisi organizatörün bilinmeyen bir filtresi (`sonuclar/denetim/egitim_kosu_tutarlilik.csv`).

## Modeller ve ayarlar (ilk tur: küçük modeller, az ayar; `egit.py` içindeki `AYAR`)

| model | ayar | eğitim süresi |
|---|---|---|
| MLP | 427→128→64→2, ReLU, dropout 0,1, Adam 2e-3, batch 512, erken durdurma (sabır 5) | ~20 sn |
| GRU | 1 katman, 64 gizli; son gizli durum + sabit → 32 → 2 | ~10 sn |
| 1B CNN | çekirdek 3 (genişleme 1 ve 2), 64 kanal; zaman ortalaması + son adım → 32 → 2 | ~7 sn |
| CatBoost | rota ve hız için **iki ayrı** regresör; derinlik 6, lr 0,06, ≤2000 iterasyon, doğrulamada erken durdurma | ~70 sn |
| Ridge | alfa {0,1 … 1000} doğrulamayla seçildi | <20 sn |
| Random Forest | 150 ağaç, derinlik ≤16, yaprak ≥5, max_features 0,3 | ~100 sn |

Bütün ağlar için tohum 0, deterministik algoritmalar açık. MLP ve CatBoost yeniden eğitilince tahminler bit bit aynı çıktı.
Not: CNN'in evrişimi `nn.Conv1d` ile matematiksel olarak eşdeğer (fark 1e-6), ancak kaydırılmış pencere + Linear ile yazıldı. Bu Mac'te `Conv1d`'nin CPU yolu ~10 kat yavaş.

## Tek adım hatası (`sonuclar/tek_adim_ozet.csv`) — ortalama mutlak hata, rota dairesel

| model | rota ° doğrulama | rota ° test | rota ° açık | hız kn doğrulama | hız kn test | hız kn açık |
|---|---|---|---|---|---|---|
| aynen tut (rota/hız değişmez) | 3,22 | 2,93 | 2,82 | 0,82 | 0,83 | 0,50 |
| MLP | 2,32 | 2,03 | 2,27 | 0,52 | 0,55 | 0,37 |
| GRU | 2,11 | 1,90 | 2,18 | 0,48 | 0,49 | 0,33 |
| CNN | 2,18 | 1,93 | 2,17 | 0,52 | 0,52 | 0,37 |
| **CatBoost** | **1,88** | **1,68** | **1,87** | **0,47** | **0,48** | **0,31** |
| Ridge | 2,40 | 2,16 | 2,27 | 0,57 | 0,62 | 0,36 |
| RF | 2,24 | 2,02 | 2,25 | 0,49 | 0,52 | 0,31 |

## Kapalı döngü (`sonuclar/kapali_dongu_ozet.csv`, senaryo bazında `kapali_dongu_puanli.csv`)

Her 30 sn'de sıra şöyle: model önerisi → fizik sınırı (`sinirla`) → teslimdeki adım koruması (`koruma.guvenli`) → fizik sınırı. Ölçümler resmî `kontrol.py` fonksiyonlarıyla yapıldı (eksen boyunca 100 m'de yanal sapma, zaman ve hız hatası; en yakın gemi). Tahmini puan: `5·max(0, 1 − hata/örnek_kaptan_hatası)` × 3 kriter; geçersiz koşu 0 puan.

**Doğrulama (12 senaryo, ≥250 m) — seçim burada yapıldı**

| kaptan | puan /15 | geçerli | yanal sapma m | zaman hatası sn | hız hatası kn | ort. mutlak varış farkı sn | <50 m adım | koruma müdahalesi |
|---|---|---|---|---|---|---|---|---|
| gerçek iz (referans) | — | 10/12 | 0,9 | 1 | 0,04 | 8 | 3 | — |
| kNN profil + güvenlik | 3,11 | 10/12 | 69 | 160 | 0,93 | 253 | 3 | 146/2306 (%6,3) |
| örnek kaptan | 0 | 6/12 | 70 | 328 | 1,34 | 529 | 7 | — |
| MLP | 1,17 | 8/12 | 102 | 220 | 1,25 | 430 | 6 | 138/2144 (%6,4) |
| GRU | 1,27 | 9/12 | 101 | 359 | 1,90 | 789 | 3 | 99/1989 (%5,0) |
| CNN | 1,46 | 11/12 | 115 | 310 | 1,73 | 827 | 1 | 152/1962 (%7,7) |
| CatBoost | 1,68 | 10/12 | 87 | 313 | 1,74 | 826 | 2 | 105/1943 (%5,4) |
| RF | 1,81 | 10/12 | 118 | 206 | 1,16 | 433 | 2 | 147/2182 (%6,7) |
| **Ridge (seçilen)** | **2,20** | 11/12 | 175 | 284 | 1,22 | 516 | 1 | 207/2214 (%9,3) |

**Test (16 senaryo, ≥250 m) ve açık senaryolar (3)**

| kaptan | test puan | test geçerli | test yanal m | test zaman sn | test hız kn | açık puan | açık geçerli | açık yanal m | açık zaman sn |
|---|---|---|---|---|---|---|---|---|---|
| gerçek iz | — | 10/16 | 0,8 | 1 | 0,04 | — | 3/3 | 0,9 | 1 |
| kNN profil + güvenlik | 3,99 | 13/16 | 64 | 107 | 0,80 | 4,50 | 3/3 | 72 | 106 |
| örnek kaptan | 0 | 7/16 | 77 | 275 | 1,34 | 0 | 2/3 | 81 | 250 |
| MLP | 3,33 | 14/16 | 90 | 166 | 1,01 | 2,53 | 2/3 | 104 | 381 |
| GRU | 1,47 | 14/16 | 106 | 278 | 1,63 | 0,00 | 3/3 | 115 | 429 |
| CNN | 2,09 | 14/16 | 117 | 226 | 1,51 | 1,00 | 3/3 | 114 | 589 |
| CatBoost | 1,93 | 15/16 | 79 | 257 | 1,55 | 0,11 | 2/3 | 91 | 570 |
| RF | 2,44 | 14/16 | 116 | 184 | 1,18 | 2,73 | 2/3 | 135 | 425 |
| Ridge | 2,36 | 12/16 | 164 | 180 | 1,01 | 3,47 | 3/3 | 139 | 378 |

Bütün kaptanlar bütün senaryolarda çıkışa vardı. Ayrı bir fizik ihlali yok. Karaya oturma yalnızca trafiksiz Ridge'de görüldü (aşağıda).
Ayrılmış senaryoların bir kısmında gerçek kaptan da 50 m'nin altına iniyor (doğrulamada 12 senaryonun 2'si, testte 16 senaryonun 5'i; örn. 9 m ve 11 m — muhtemelen pilot/römorkör botları; testte bir gerçek kayıt da çıkıştan önce bitiyor). Bu yüzden ayrılmış gruplardaki "geçerli" sayıları mutlak değil, kaptanlar arasında göreli okunmalı.

## Seçim ve finaller (`sonuclar/secim.json`, `sonuclar/final/`)

- Seçilen: **Ridge** (`modeller/ridge/model.joblib`). Destekleyen ölçü: doğrulama grubunda ortalama tahmini puan 2,20. Sıradakiler: RF 1,81, CatBoost 1,68, CNN 1,46, GRU 1,27, MLP 1,17. Ridge öne çıkıyor, çünkü 11/12 koşusu geçerli; yanal sapması ise modellerin en kötüsü.
- Dondurulmuş model 7 finalde internet engellenmiş olarak koşuldu (`final_kos.py` soket bağlantısını ve DNS'i kapatır). Her adımın `kaynak` alanı `model:ridge`.

| final | adım | çıkış | karaya oturma | fizik ihlali | en yakın geçiş (Ridge) | koruma | en yakın geçiş (teslim kNN) |
|---|---|---|---|---|---|---|---|
| final_01 | 182 | var | 0 | 0 | 75,5 m | 19/182 | 70,5 m |
| final_03 | 195 | var | 0 | 0 | 90,8 m | 8/195 | 99,3 m |
| final_06 | 176 | var | 0 | 0 | **48,1 m (adım 55)** | 3/176 | 162,7 m |
| final_07 | 186 | var | 0 | 0 | 60,1 m | 8/186 | 129,8 m |
| final_10 | 194 | var | 0 | 0 | **44,3 m (adım 54)** | 19/194 | 115,1 m |
| final_11 | 200 | var | 0 | 0 | **114,3 m (adım 39)** | 10/200 | 51,6 m |
| final_12 | 181 | var | 0 | 0 | 79,5 m | 30/181 | 98,2 m |

- Resmî `kontrol.py` (`sonuclar/final/cikti/kontrol_raporu.txt`): 7/7 biçim hatası yok, fizik ihlali yok, karaya oturma yok, hepsi çıkışa varıyor. final_06 ve final_10'da "çarpışma (50 m altı) 1 adımda → 1–3. maddeler 0".
- Koruma 1314 adımın 97'sinde devreye girdi (%7,4).
- Tekrar koşusu: `cikti_tekrar/` ile 21 dosyanın (iz, cpa, karar_log) hepsi bayt bayt aynı.

## Denetim (acik_03, `sonuclar/denetim/`)

- Örnek adım: Ridge'in koruma müdahalesine uğradığı ilk adım, adım 24 (T = t0 + 720 sn). `ridge_adim24_karar.json`:
  - Modele giren trafik: 2 nm içinde 88 geminin `ts ≤ T` son kaydı (`ridge_adim24_trafik_kayitlari.csv`); kullanılan en geç kayıt tam T anında. T anındaki 33 trafik özeti ve 11×38 girdinin tamamı `ridge_adim24_girdi.csv` dosyasında.
  - Model çıktısı: eksen yönü 52,53° + fark 2,53° → **önerilen rota 55,06°, hız 10,64 kn**.
  - Fizik sınırından sonra: değişmedi (55,06° / 10,64 kn).
  - **Koruma sonrası uygulanan: rota 40,78°, hız 11,58 kn** (müdahale var).
  - Aynı kayıt MLP, GRU, CNN ve CatBoost için de tutuldu (`<model>_adim24_*`). Kendi koşularında aynı adımda yalnızca MLP'ye müdahale edildi.
- Gelecek kaydı testi (`gelecek_testi.csv`), beş model için: T'den sonraki 42.996 trafik kaydının konumu, hızı ve rotası değiştirildi; %30'u silindi; T+1…T+300 sn'ye gemimizin tam üstüne 4 sahte kayıt eklendi; gerçek iz kaydırıldı. Sonuç: 0–24. adımların bütün önerilen ve uygulanan komutları ile 24. adımdaki girdi dizisi **bit bit aynı**. Pozitif kontrol: T'den önceki tek bir kaydı 300 m kaydırmak girdiyi ve öneriyi değiştiriyor (örn. Ridge 55,064° → 55,040°). Yani test değişikliğe duyarlı.
- Koşu sırasında model, trafik tablosunun yalnızca `ts ≤ T` kesitini görür (`OgrenilmisKaptan.girdi` içinde iddia/assert var).

## Trafik ablasyonu (aynı ayrım, trafik kolonları çıkarılarak yeniden eğitildi)

| model | tek adım rota/hız doğrulama | puan doğrulama | puan test | puan açık | geçerli doğrulama | karaya oturma |
|---|---|---|---|---|---|---|
| Ridge trafikli | 2,40° / 0,573 kn | 2,20 | 2,36 | 3,47 | 11/12 | 0 |
| Ridge trafiksiz | 2,40° / 0,583 kn | 0,97 | 1,94 | 1,95 | 8/12 | **4 adım** (doğrulama) |
| CatBoost trafikli | 1,88° / 0,465 kn | 1,68 | 1,93 | 0,11 | 10/12 | 0 |
| CatBoost trafiksiz | 1,89° / 0,457 kn | 2,02 | 1,68 | 0,14 | 11/12 | 0 |

Tek adımda trafik girdisinin etkisi neredeyse sıfır. Bu, veri notlarıyla uyumlu: gerçek kaptanlar trafiğe çok az tepki veriyor. Kapalı döngüde Ridge için trafik girdisi açıkça faydalı (puan ve geçerlilik). CatBoost'ta etki karışık ve gürültü düzeyinde.

## Hangi kontroller gerçekten geçti

- Geçti: ortak veri seti ve aynı ayrım bütün modellerde; eğitim ↔ koşu girdi kolonları ve boyutları aynı (5 modelde doğrulandı); gelecek kaydı testi (5 model) ve pozitif kontrol; finallerde 7/7 biçim, fizik, karaya oturma ve çıkış; final tekrar koşusu bayt bayt aynı; eğitim tekrar üretilebilir (MLP, CatBoost).
- Geçmedi: seçilen Ridge final_06 (48 m) ve final_10'da (44 m) 50 m kuralını ihlal ediyor. Hiçbir yeni model kapalı döngüde kNN'i geçmedi. Seçim test grubuna genellenmedi.
- Yapılmadı: organizatör senaryolarındaki ek trafik filtresinin birebir taklidi; kapalı HistGradientBoosting (300 sn hedefli) deneyi; Colab notebook (yerine `calistir_hepsi.sh`).

## Sonraki adım (yapılırsa)

Asıl sorun öğretmen zorlamalı (teacher forcing) eğitimde biriken hata. Umut veren iki yol var: (1) modele doğrudan rota yerine kNN profil yoluna göre yanal ofset ve hız farkı öğretmek (profil yolu dümeni sabitler); (2) kapalı döngüden üretilen durumlarla yeniden eğitmek (DAgger benzeri; uzman = gerçek iz/profil).

## Komutlar

```bash
bash deneyler/model_karsilastirma/calistir_hepsi.sh          # her şey baştan (≈15 dk)
# tek tek:
deneyler/.venv/bin/python -I deneyler/model_karsilastirma/veri_hazirla.py
deneyler/.venv/bin/python -I deneyler/model_karsilastirma/egit.py mlp gru cnn catboost ridge rf
deneyler/.venv/bin/python -I deneyler/model_karsilastirma/kos_degerlendir.py gercek ornek knn mlp gru cnn catboost ridge rf
deneyler/.venv/bin/python -I deneyler/model_karsilastirma/rapor.py
deneyler/.venv/bin/python -I deneyler/model_karsilastirma/final_kos.py ridge deneyler/model_karsilastirma/sonuclar/final/cikti
(cd teslim && ../deneyler/.venv/bin/python -I kontrol.py finaller ../deneyler/model_karsilastirma/sonuclar/final/cikti)
deneyler/.venv/bin/python -I deneyler/model_karsilastirma/denetim.py ridge mlp gru cnn catboost
deneyler/.venv/bin/python -I deneyler/model_karsilastirma/final_ozet.py
```

## Dosyalar

- Kod: `ortak.py` (özellikler, koşu döngüsü, kaptanlar), `veri_hazirla.py`, `modeller.py`, `egit.py`, `kos_degerlendir.py`, `rapor.py`, `denetim.py`, `final_kos.py`, `final_ozet.py`, `calistir_hepsi.sh`
- Veri: `veri/ayrim.json`, `veri/ornekler.npz`, `veri/ornek_meta.parquet`, `senaryolar/`
- Modeller: `modeller/<ad>/` (model dosyası + `meta.json`: kolonlar, normalizasyon, ayarlar, eğitim günlüğü)
- Sonuçlar: `sonuclar/tek_adim_ozet.csv`, `kapali_dongu_ozet.csv`, `kapali_dongu_puanli.csv`, `secim.json`, `acik_03_se.png`, `kosular/<kaptan>/<senaryo>/` (iz, cpa, karar_log), `final/`, `denetim/`

## Not: deney sırasında teslim kodunda paralel değişiklik

Deney sürerken (11:22–11:33) başka bir çalışma `teslim/kod/calistir.py`'ye `--kaptan eski|politika` seçeneği ekledi ve `teslim/kod` altına `politika*` dosyaları koydu (varsayılan hâlâ `eski`). Bu deney `teslim/` altına hiçbir şey yazmadı. Kullandığı fonksiyonlar (`sinirla`, `cpa_satirlari`, `son_kayitlar`, `goruntu`, `koruma.guvenli`, kNN kaptanı) değişmedi. Doğrulama: kNN ve Ridge, acik_03 ile test_8491_1792133910'da şimdiki kodla yeniden koşuldu; izler kayıtlı izlerle bayt bayt aynı.
