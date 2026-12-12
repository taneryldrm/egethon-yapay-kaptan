# EGETHON 2026 – Yapay Kaptan (İstanbul Boğazı S→N tanker geçişi)

## Ekip için hızlı başlangıç
```bash
git clone https://github.com/taneryldrm/egethon-yapay-kaptan.git && cd egethon-yapay-kaptan
bash scripts/kurulum.sh          # .venv + paketler + ham AIS (Release'ten) + Claude hafızası
.venv/bin/python run.py --serve  # http://127.0.0.1:8765/viewer/
```
Claude Code kullanıyorsan proje klasöründe aç: `CLAUDE.md` ve `.claude/hafiza/` tüm bağlamı içerir.
Teslim paketi `teslim/` klasöründe. Veri kaynakları ve atıflar: AIS ve harita verisi organizatör (iMarine)
paketinden; 3B kara Copernicus DEM © ESA, uydu Sentinel-2 cloudless 2016 © EOX (CC BY 4.0),
binalar © OpenStreetMap katkıcıları (ODbL).

## Kurulum
```bash
python3 -m venv .venv && .venv/bin/pip install numpy pandas pyarrow matplotlib
```

## Adım 1 – Veri hazırlama
```bash
.venv/bin/python -I scripts/clean_ais.py data/raw/ais data/processed   # ~10 sn
.venv/bin/python -I scripts/extract_transits.py data/processed         # ~3 sn
.venv/bin/python -I scripts/validate_transits.py data/processed reports
```

| Çıktı | İçerik |
|---|---|
| `data/processed/traffic/ais_YYYY-MM-DD.parquet` | Tüm gemilerin temiz konumları (CPA/TCPA için trafik) |
| `data/processed/vessels_static.parquet` | Gün × gemi statik bilgileri (tip, sınıf, a/b/c/d, boy, en, su çekimi) |
| `data/processed/transits_catalog.csv` | Geçiş başına 1 satır (yön, giriş/çıkış zamanı, süre, boyut, kalite bayrakları) |
| `data/processed/transit_points.parquet` | Geçiş noktaları + türetilmiş alanlar |
| `data/processed/daily_quality.csv` | Günlük eksik değer sayıları |

### Kapılar
- Güney: lat = 41.005 (lon 28.975–29.02)
- Kuzey: lat = 41.210 (lon 29.09–29.17)

Geçiş noktaları kapıların 20 dk öncesini/sonrasını da içerir; `in_core=True` iki kapı arasıdır.

### Katalogdaki `usable` bayrağı
`is_large` (boy ≥ 100 m ve Class A) **ve** `q_gap_ok` (en büyük boşluk ≤ 180 s) **ve**
`q_duration_ok` (25–240 dk) **ve** `q_static_ok` (boy/en/su çekimi var ve tutarlı).

### Türetilmiş alanlar (`transit_points`)
- `x_m, y_m`: yerel düzlem (orijin 41.10 N, 29.05 E), metre
- `sog_calc, cog_calc`: konumlardan ±30 s regresyonla hız/rota
- `heading_f`: dolu pruva (AIS heading → AIS cog → cog_calc → interpolasyon), kaynak `heading_src`
- `rot_calc`: heading_f'ten dönüş hızı (°/dk)
- `cx_m, cy_m`: a/b/c/d anten ofsetiyle gemi merkezi

### Veri notları
- `track_id` günler arası tutarlı; izler günler boyunca birleştiriliyor.
- Tüm veride heading %58, ROT %61 eksik (çoğu Class B / küçük tekneler).
  Kullanılabilir büyük tankerlerde heading %96 dolu.
- Ham hız alanında hâlâ tekil sıçramalar olabilir (ör. 30 kn); modelde `sog_calc` tercih edilmeli.

## Adım 0.2 – Örnek rota ve hız profili
```bash
.venv/bin/python -I scripts/build_reference.py   # ~40 sn
```
| Çıktı | İçerik |
|---|---|
| `data/model/centerline.csv` | Orta hat (gerçek S→N geçişlerin medyan yolu), 5 m aralıklı, 27.1 km |
| `data/model/profiles.npz` | 381 geçişin 25 m aralıklı profilleri: yanal sapma, hız, pruva açısı, ROT, süre |
| `data/model/reference_by_class.csv` | Sınıf bazında (küçük <150 m, orta 150–220, büyük ≥220) medyan ve %10/%90 bantları |
| `data/model/loo_eval.csv` | Birini-dışarıda-bırak değerlendirmesi |
| `reports/reference_route.png`, `reports/reference_profiles.png` | Grafikler |

Herhangi bir gemi için profil (yarışma gemisi açıklanınca):
```python
from kaptan.reference import ReferenceModel
ref = ReferenceModel.load()
p = ref.profile_for(length=183, draft=11.0, beam=32)   # en benzer 25 gerçek geçiş
p["s"], p["d"], p["v"], p["rot"], p["t"]   # + *_lo / *_hi bantları
```
Koordinatlar: `s` = güney kapısından ilerleme (m), `d` = orta hattan yanal sapma (m, + sancak).
`kaptan.geo.Centerline` ile (s, d) <-> (x, y) <-> (lat, lon) dönüşümü yapılır.

## Adım 0.3 – Gemi hareket modeli
```bash
.venv/bin/python -I scripts/fit_dynamics.py        # manevra sınırlarını veriden ölç (~2 sn)
.venv/bin/python -I scripts/validate_dynamics.py   # 381 geçişte modeli doğrula (~30 sn)
```
- `kaptan/dynamics.py`: `ShipParams.from_dims(L, B, T)`, `ShipModel.step(state, rot_cmd, sog_cmd, dt)`, `hull_polygon(...)`
  - Birinci derece Nomoto (T = 0.83·L/V), dönüş yarıçapı ≥ 375 + 0.89·L m, ROT ivmesi ≤ ~0.6 °/dk/s,
    hız değişimi ≤ ~0.8–1.1 kn/dk; pruva = rota + sürüklenme(s) (dönüşlerde 5–17°).
- `kaptan/guidance.py`: `PathFollower` – LOS dümenci (ileri besleme + oransal düzeltme).
- Doğrulama (her geçişin kendi yolu/hızı): yoldan sapma medyan 15 m RMS, ROT korelasyonu 0.86,
  süre farkı −0.3 dk. Büyük gemilerde sapma ~27 m RMS.
- Çıktılar: `data/model/dynamics.json`, `drift_profile.csv`, `dynamics_validation.csv`,
  `reports/dynamics_fit.png`, `reports/dynamics_validation.png`

## Adım 0.4 – Simülatör
```bash
.venv/bin/python -I scripts/make_scenarios.py --all            # senaryolar: scenarios/*.json (6 seçili) + scenarios/all/ (381)
.venv/bin/python run.py scenarios/replay_orta_yogun.json       # tek senaryo -> runs/<ad>__<kaptan>/result.json
.venv/bin/python run.py scenarios/replay_*.json --captain ghost
.venv/bin/python -I scripts/eval_all.py --captain profile      # 381 senaryoda toplu değerlendirme (~75 sn)
```
- `kaptan/traffic.py` `TrafficReplay`: o zaman aralığındaki tüm gerçek AIS gemileri 2 s ızgarada (anten→merkez düzeltmeli).
- `kaptan/sim.py` `run_scenario(scn, captain)`: gemi modeli + kaptan + gövde-gövde mesafe (shapely), olaylar, gerçek gemiyle (ghost) kıyas.
- `kaptan/captain.py`: `ProfileCaptain` (v0, trafiğe tepkisiz), `GhostCaptain` (gerçek izi aynen oynatır).
- Senaryo formatı: `kaptan/sim.py` başındaki açıklama. `result.json` görselleştirmenin girdisi (own / ghost / traffic / events / metrics).

Başlangıç (381 senaryo):
| Kaptan | Büyük gemiyle çarpışma | Küçük tekneyle | Büyük gemiye en yakın (medyan) | Gerçek gemiden sapma RMS |
|---|---|---|---|---|
| ghost (gerçek kaptan) | %1 (ölçüm gürültüsü tabanı) | %17 (kılavuz/römorkör yanaşması dahil) | 340 m | 0 |
| profile v0 (tepkisiz) | %17 | %53 | 177 m | 100 m |

Not: trafik kayıttan oynatıldığı için diğer gemiler bize tepki vermez; kaçınma tamamen bizim kaptanın işi.

## Adım 0.5 – Yapay kaptan (davranış klonlama + güvenlik katmanı)
```bash
.venv/bin/python -I scripts/build_bc_dataset.py        # 213k örnek, ~25 sn
.venv/bin/python -I scripts/train_bc.py --h 300         # 5 katlı gemi-bazlı CV, ~75 sn
.venv/bin/python -I scripts/eval_all.py --captain safe  # 381 senaryo, ~3 dk (bc_* ~4.5 dk)
.venv/bin/python -I scripts/compare_captains.py         # reports/captain_comparison.{csv,png}
```
- `kaptan/features.py`: durum özellikleri (eğitim ve simülasyonda aynı kod).
- `kaptan/risk.py`: CPA/TCPA.
- `kaptan/safety.py`: örneklemeli MPC güvenlik katmanı (72 hız×yanal ofset adayı, 8 dk öngörü, gemi etrafında elips).
- `kaptan/captain.py` `LearnedCaptain`: `safe` (kNN rota + güvenlik, **varsayılan**), `bc`, `bc_safe`, `bc_safe_half`.
- Model: `data/model/bc/` (HistGradientBoosting, hedef: 5 dk sonraki yanal konum ve hız, referansa göre).

| Kaptan (381 senaryo) | Çarpışma (bizim sorumluluk) | Yakın durum | En yakın büyük gemi | Gerçek rotadan sapma |
|---|---|---|---|---|
| Gerçek kaptan | %0.8 (gürültü) | %4.5 | 340 m | 0 |
| v0 rota takibi | %14.7 | %35 | 177 m | 100 m |
| Taklit (BC) | %10.0 | %23 | 218 m | 128 m |
| **Rota + güvenlik (varsayılan)** | **%1.3** | %15 | 210 m | **99 m** |
| Taklit + güvenlik | %2.1 | **%9** | **252 m** | 123 m |

Bulgular: büyük gemiler tek yönlü bloklar halinde geçiyor (karşıdan büyük gemi nadir); gerçek kaptanlar
önlerindeki yavaş gemi için hız düşürmüyor, 50–80 m iskeleye açılıp solluyor. Taklit modeli daha fazla
mesafe bırakıyor ama kapalı döngüde gerçek rotadan daha çok sapıyor.
Açık sorun: küçük teknelerle yakınlaşma (%48, gerçek kaptanda %17; kayıttan oynatılan tekneler bize yol vermiyor).

## Adım 0.6 – Risk puanı
`kaptan/risk.py` `RiskAssessor`: 0–100 (düşük <30, orta 30–60, yüksek ≥60). Bileşenler: çarpışma (CPA/TCPA),
karaya/şerit (harita gelene kadar gerçek kaptanların %0.5–99.5 şerit zarfı + 50 m), hız (gerçek kaptanların %90'ı üstü
veya <4 kn), manevra (ROT/sınır > 0.7). Kalibrasyon: gerçek kaptanlar geçişte ~4 dk yüksek riskte; v0 ~11 dk; safe ~3 dk.
Her adımda `result.json` → `own.risk*`, trafik örneklerinde `cpa`/`tcpa`.

## Adım 0.8 – Görselleştirici (internetsiz)
```bash
.venv/bin/python run.py scenarios/replay_orta_yogun.json --view   # çalıştır + tarayıcıda aç
.venv/bin/python run.py --serve                                    # mevcut sonuçları aç (http://127.0.0.1:8765/viewer/)
```
`viewer/` (Three.js r170 yerel `viewer/vendor/`): 3D köprüüstü / takip / serbest kamera, köprüler, AR katmanı
(planlı rota, güvenlik halkaları, CPA çizgisi), CPA/TCPA etiketleri, gerçek kaptan hayaleti, 2D harita, risk göstergesi,
hedef tablosu, olay listesi, risk zaman çizelgesi. Boşluk: oynat/durdur; köprüüstünde fareyle sürükle: etrafa bak.
Kara/kıyı v1.1 haritasıyla eklenecek.

## Gerçekçi 3D sahne (viewer/scene3d.js) – gerçek İstanbul verisi
Bir kez hazırlanır (internet sadece indirme için; görüntüleyici sonra internetsiz çalışır):
- `data/raw/geo/dem/*.tif` – Copernicus DEM GLO-30 (ESA), 4 karo · `data/raw/geo/osm/Istanbul.osm.pbf` – OpenStreetMap (BBBike özeti, ODbL)
- `.venv/bin/python -I scripts/fetch_s2.py` → `viewer/assets/sat.jpg` (Sentinel-2 cloudless 2016, EOX, CC BY 4.0; 8 m/piksel)
- `.venv/bin/python -I scripts/build_geo.py` → `viewer/assets/land.png` (gerçek kıyı = DEM'de deniz 0 m, gerçek tepeler), `outer.png`, `buildings.bin` (~172 bin OSM binası, kat/yükseklik etiketleriyle), `minarets.json`
- Sahnede: uydu dokulu arazi, gerçek bina tabanları (çatı rengi uydu görüntüsünden), camilere kubbe + minare, yeşil alanlara ağaç, asma köprüler, gün/akşam/gece.
- Atıflar ekranın sağ alt köşesinde gösterilir (lisans gereği).
- `scripts/build_land.py` (AIS'ten tahmini kıyı) artık yedek; build_geo.py onun çıktısının üzerine yazar.
- Simge yapılar (konumlar OSM'den, `viewer/assets/landmarks.json`): Rumeli/Anadolu Hisarı surları ve kuleleri, Yoros Kalesi, İstanbul surları, Galata Kulesi, Kız Kulesi, deniz fenerleri (gece yanıp söner), saraylar (Dolmabahçe, Çırağan, Beylerbeyi, Küçüksu – beyaz kemerli cephe), camiler (OSM'deki gerçek minareler; büyük camilerde kasnak + yarım kubbeler), Çamlıca kulesi, Yavuz Sultan Selim Köprüsü'nün A kuleleri ve eğik askıları, kıyı rıhtımı. Gece camiler/simgeler projektörle aydınlatılır.
- Sunum için sabit kamera: tarayıcı konsolunda `KAPTAN.S.fixCam = {p:[x,y,yükseklik], t:[x,y,yükseklik]}` (yerel metre); `KAPTAN.S.fixCam = null` ile geri dön.

## Ayrıntılı kendi gemi + köprüüstü içi + mürettebat avatarı (viewer/ownship.js)
- Tanker modeli: boru hattı + yürüme yolu (catwalk), manifold ve hortum vinçleri, tank kapakları, ırgatlar, babalar, korkuluklar, pencereli yaşam mahalli, baca, serbest düşmeli filika, radar direği (dönen antenler), isim ve bayrak.
- "Köprüüstü" kamerası artık kaptan köşkünün içinden: radar (2 adet, canlı hedefler), ECDIS (canlı harita), seyir/risk ekranı, alarm paneli, tavan göstergeleri (HDG/ROT/SOG/dümen), dümen simidi, koltuklar, harita masası. Gemi hafifçe yalpalar.
- "Mürettebat" kamerası: ok tuşları (veya WASD) ile yürü/dön, Shift koş, V birinci/üçüncü şahıs, fare ile bak. Yürünebilir alanlar: köşk içi, köprü kanatları, dış merdiven, ana güverte, catwalk (merdivenleriyle). Duvar/konsol/boru demeti engeldir.
- `run.py --serve` artık `Cache-Control: no-store` gönderir (kod güncellenince tarayıcı eski dosyayı kullanmaz).

## v1.1 resmi senaryolar (organizatör biçimi)

Paket: `data/raw/v1_1/` (paket_v1_kalan.zip; senaryolar, statik harita, eksen, resmi `bogaz.py` / `harita_kontrol.py`).

    .venv/bin/python -I scripts/run_official.py                          # 3 açık senaryo, safe + profile
    .venv/bin/python -I scripts/run_official.py yeni.json --captain safe # final senaryosu

- `kaptan/official.py`: adaptör. Kaptan trafiği **nedensel** görür (yalnız o ana kadar gelmiş son kayıt, ≤180 sn, ileri kestirim);
  ölçüm için ara değerli gerçek trafik kullanılır. Aynı gemi+ts kayıtlarında sonraki geçerli.
- Teslim izi: `out/<senaryo>__<kaptan>.csv` — 30 sn adım; her adım resmi `ilerlet` ile üretilir, fizik sınırlarına (rota/hız değişimi, sog aralığı) kırpılır; çıkış enlemi (41,22) geçilince biter.
- Ölçüm: resmi `HaritaKontrol` (karaya oturma adımı), resmi `Eksen` ile gerçek ize e-RMS, en yakın mesafeler → `reports/official_summary.csv`, `reports/se_<senaryo>_resmi.png`.
- Senaryonun gerçek geçişi referans modelden çıkarılır (bırak-birini-dışarıda).
