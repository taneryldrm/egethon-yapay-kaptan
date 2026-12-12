# EGETHON 2026 – Yapay Kaptan (ekip notları, Claude için)

Bu dosyayı Claude Code otomatik okur. Ekipteki herkesin Claude'u aynı bağlamla başlasın diye yazıldı.
Ayrıntılı geçmiş ve kararlar: `.claude/hafiza/` (kurulumda `scripts/hafiza_kur.sh` bunları kişinin kendi
Claude hafızasına kopyalar).

## Çalışma şekli
- Ekiple Türkçe, sade dille konuş.
- Hackathon günü: 12 Aralık 2026, **teslim 17:30**. Öncelik her zaman geçerli bir teslimdir.
- Python'u `.venv/bin/python -I` ile çalıştır. Kurulum: `bash scripts/kurulum.sh`.

## Görev ve bağlayıcı kurallar (resmi PDF: `data/raw/final/Bogaz_Tanker_Hackathonu_Yarisma_Kurallari.pdf`)
- Tanker 41,02° K'den 41,22° K'ye; her 30 sn'de rota + hız. Amaç gerçek kaptana benzemek.
- Adım k'da yalnızca `ts ≤ T` trafik kayıtları kullanılabilir (jüri kodu inceler).
- Kararın asıl kaynağı paketteki veriyle eğitilmiş model olmalı; çalışırken internet/LLM yasak.
- Bir finalde 1–3. kriterleri sıfırlayanlar: karaya oturma, herhangi bir gemiye < 50 m, fizik ihlali, çıkışa varmama.
- Teslim: `<takim_adi>.zip` → `cikti/` (iz_, cpa_, kontrol_raporu.txt), `kod/` (kendi başına çalışan,
  deterministik `calistir.py`, ≤ 10 dk), `video/` (≤ 3 dk, ≥ 24 FPS, hız çarpanı ekranda), `sunum/` (≤ 8 slayt).

## Depo düzeni
| Yol | Ne |
|---|---|
| `teslim/` | **Teslim edilecek paket.** `teslim/kod/calistir.py`, `teslim/cikti/` (7 final, hepsi kontrol.py'den geçti) |
| `kaptan/` | Ana paket: referans model (kNN), güvenlik katmanı, risk, simülatör, resmi adaptör, anomali |
| `scripts/` | Veri hazırlama, eğitim, değerlendirme, anomali, görselleştirme betikleri |
| `viewer/` | Three.js 3B köprüüstü + 2B harita (çevrim dışı). `run.py --serve` → http://127.0.0.1:8765/viewer/ |
| `runs/` | Görüntüleyici kayıtları (`final_XX__teslim` = teslim izinin aynısı) |
| `reports/` | Analiz çıktıları: model karşılaştırması, anomali (`reports/anomali/`) |
| `data/raw/` | Organizatör paketleri (v1_1, final) ve 3B için coğrafi veri; ham AIS Release'ten iner |
| `data/processed/` | Temizlenmiş AIS (parquet), geçiş kataloğu |

## Sık komutlar
```bash
# bir final üret + resmi kontrol (teslim klasöründen)
cd teslim && ../.venv/bin/python kod/calistir.py finaller/final_01.json cikti && ../.venv/bin/python kontrol.py finaller cikti
# teslim izini görüntüleyiciye aktar
.venv/bin/python -I scripts/iz_to_viewer.py teslim/finaller/final_01.json teslim/cikti
# model karşılaştırması (kriter 9, 19) ve anomali (kriter 20)
.venv/bin/python -I scripts/model_eval.py
.venv/bin/python -I scripts/anomali_tespit.py
```

## GRU kaptanları (3B görüntüleyicide canlı)
- `gru/` = GRU_3D.zip içeriği (gru_bridge, v1.pt/v2.pt, 3 açık + 7 final, referans/). Ağırlık/özellik/güvenlik katmanı değiştirilmez.
- `run.py --serve` → `/api/gru/stream?scenario=final_11&model=v2` gru_bridge.frames()'i satır başına JSON akıtır
  (`kaptan/gru_akis.py`). Görüntüleyici: `/viewer/?scn=final_11&cap=gru_v2` (varsayılan). Tanker yalnızca model
  state'leriyle ilerler; ara kareler sadece çizim için interpole edilir.
- Doğrulama: `.venv/bin/python -I scripts/gru_dogrula.py --url http://127.0.0.1:8765` (akışı referans CSV ile karşılaştırır).

## Durum (12 Aralık ~11:00)
- Bitti: teslim kodu + 7 final çıktısı (7/7 geçerli, tekrar koşusu bayt bayt aynı), CPA dosyaları,
  durum-farkında kNN modeli (tahmini 5,79/15, baseline 0), anomali tespiti, görüntüleyici.
- Kalan: CPA/TCPA–zaman grafiği (17), doğal hareket karşılaştırması (4), 2B'de resmi harita (15),
  video (16), 8 slayt + gün planı (18), zip. Jürinin video senaryosu ve takım adı bekleniyor.
- Dikkat: Koruma payını final sonuçlarına bakarak ayarlamak "gelecek verisi" sayılır; ayar (75, 90, 105, 120) m'de sabit.
- 12 Aralık öğleden sonra: teslim kaptanı **politika** oldu (kararı model veriyor; kNN kaptan kural tabanlı dümen
  kullandığı için "model sayılmaz" riski vardı). Politika + güvenlik denetçisi + koruma (n_kara=8), ayarlar tekrar
  senaryolarında seçildi (`deneyler/koruma_politika/deney.py`). teslim/cikti yeniden üretildi: 7/7 geçerli, en yakın
  78 m, tekrar koşusu bayt bayt aynı. `--kaptan eski` eski kaptanı çalıştırır (karşılaştırma için).
  runs/final_XX__teslim görüntüleyici kayıtları henüz yeni ize göre güncellenmedi.
- 12 Aralık ~15:00: iki hata düzeltildi (iki kaptanı da etkiliyordu): profil yolu 41,208°'de bitiyor, çıkış 41,22° →
  ileri bakış noktası/denetçi hedefi yol sonuna sabitlendiği için çıkışa yakın geri dönebiliyordu (`_yol_ileri`);
  başlangıç cog/sog eksikse çöküyordu (`baslangici_tamamla`). teslim/cikti yeniden üretildi: 7/7 geçerli, en yakın 78 m,
  tekrar koşusu bayt bayt aynı. `--kaptan catboost` eklendi (numpy ile, catboost paketi gerekmez); görülmemiş 95
  senaryoda 50 m altı politika 6 / CatBoost 8 → teslim kaptanı politika kaldı. Deney: `deneyler/catboost_teslim/`.
