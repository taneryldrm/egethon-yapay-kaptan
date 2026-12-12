# Model girdileri (eğitimde ve koşuda aynı kolon listesi)

Ortak veri seti: `veri/ornekler.npz` — X_adim (71981, 11, 38), X_sabit (71981, 9), Y (71981, 2). Hedefler: ['rota_eksen_farki_der', 'hiz_kn'] (rota = eksen yönü + rota_eksen_farki).


## ridge (ridge, trafik girdisi: var)

- Yüklü model dosyası: `deneyler/model_karsilastirma/modeller/ridge/model.joblib`
- Giriş dizisi: 11 zaman noktası (T-300 ... T, 30 sn) x 38 kolon + 9 sabit kolon (düzleştirilmiş vektör: 427)
- Koşuda acik_03 adım 0'da modele giden dizi: (11, 38) + (9,) — eğitimdekiyle aynı: True
- Hedefler: rota_eksen_farki_der, hiz_kn (tek model, iki çıkış)
- Ayarlar: `{"alpha_izgara": [0.1, 1.0, 10.0, 100.0, 1000.0]}`
- Zaman adımı kolonları (38): s_10km, e_100m, rota_eksen_farki_10der, hiz_10kn, kendi_kayit_eksik, n_1nm_log, n_2nm_log, yakin1_ileri_km, yakin1_sancak_km, yakin1_goreli_vileri_10kn, yakin1_goreli_vsancak_10kn, yakin1_cpa_km, yakin1_tcpa_10dk, yakin1_boy_100m, yakin1_var, yakin2_ileri_km, yakin2_sancak_km, yakin2_goreli_vileri_10kn, yakin2_goreli_vsancak_10kn, yakin2_cpa_km, yakin2_tcpa_10dk, yakin2_boy_100m, yakin2_var, yakin3_ileri_km, yakin3_sancak_km, yakin3_goreli_vileri_10kn, yakin3_goreli_vsancak_10kn, yakin3_cpa_km, yakin3_tcpa_10dk, yakin3_boy_100m, yakin3_var, risk_min_cpa_km, risk_tcpa_10dk, risk_n_cpa300, risk_var, onde_mesafe_km, onde_goreli_v_10kn, onde_var
- Sabit kolonlar (9): boy_100m, en_10m, su_cekimi_10m, knn_e_fark_0m, knn_e_fark_500m, knn_e_fark_1000m, knn_e_fark_2000m, knn_hiz_0m_10kn, knn_hiz_1000m_10kn

## mlp (mlp, trafik girdisi: var)

- Yüklü model dosyası: `deneyler/model_karsilastirma/modeller/mlp/model.pt`
- Giriş dizisi: 11 zaman noktası (T-300 ... T, 30 sn) x 38 kolon + 9 sabit kolon (düzleştirilmiş vektör: 427)
- Koşuda acik_03 adım 0'da modele giden dizi: (11, 38) + (9,) — eğitimdekiyle aynı: True
- Hedefler: rota_eksen_farki_der, hiz_kn (tek model, iki çıkış)
- Ayarlar: `{"gizli": 128, "dropout": 0.1, "lr": 0.002, "batch": 512, "epok": 40, "sabir": 5, "wd": 1e-05}`
- Zaman adımı kolonları (38): s_10km, e_100m, rota_eksen_farki_10der, hiz_10kn, kendi_kayit_eksik, n_1nm_log, n_2nm_log, yakin1_ileri_km, yakin1_sancak_km, yakin1_goreli_vileri_10kn, yakin1_goreli_vsancak_10kn, yakin1_cpa_km, yakin1_tcpa_10dk, yakin1_boy_100m, yakin1_var, yakin2_ileri_km, yakin2_sancak_km, yakin2_goreli_vileri_10kn, yakin2_goreli_vsancak_10kn, yakin2_cpa_km, yakin2_tcpa_10dk, yakin2_boy_100m, yakin2_var, yakin3_ileri_km, yakin3_sancak_km, yakin3_goreli_vileri_10kn, yakin3_goreli_vsancak_10kn, yakin3_cpa_km, yakin3_tcpa_10dk, yakin3_boy_100m, yakin3_var, risk_min_cpa_km, risk_tcpa_10dk, risk_n_cpa300, risk_var, onde_mesafe_km, onde_goreli_v_10kn, onde_var
- Sabit kolonlar (9): boy_100m, en_10m, su_cekimi_10m, knn_e_fark_0m, knn_e_fark_500m, knn_e_fark_1000m, knn_e_fark_2000m, knn_hiz_0m_10kn, knn_hiz_1000m_10kn

## gru (gru, trafik girdisi: var)

- Yüklü model dosyası: `deneyler/model_karsilastirma/modeller/gru/model.pt`
- Giriş dizisi: 11 zaman noktası (T-300 ... T, 30 sn) x 38 kolon + 9 sabit kolon (sabit kolonlar her zaman adımına eklenir)
- Koşuda acik_03 adım 0'da modele giden dizi: (11, 38) + (9,) — eğitimdekiyle aynı: True
- Hedefler: rota_eksen_farki_der, hiz_kn (tek model, iki çıkış)
- Ayarlar: `{"gizli": 64, "dropout": 0.0, "lr": 0.002, "batch": 512, "epok": 40, "sabir": 5, "wd": 1e-05}`
- Zaman adımı kolonları (38): s_10km, e_100m, rota_eksen_farki_10der, hiz_10kn, kendi_kayit_eksik, n_1nm_log, n_2nm_log, yakin1_ileri_km, yakin1_sancak_km, yakin1_goreli_vileri_10kn, yakin1_goreli_vsancak_10kn, yakin1_cpa_km, yakin1_tcpa_10dk, yakin1_boy_100m, yakin1_var, yakin2_ileri_km, yakin2_sancak_km, yakin2_goreli_vileri_10kn, yakin2_goreli_vsancak_10kn, yakin2_cpa_km, yakin2_tcpa_10dk, yakin2_boy_100m, yakin2_var, yakin3_ileri_km, yakin3_sancak_km, yakin3_goreli_vileri_10kn, yakin3_goreli_vsancak_10kn, yakin3_cpa_km, yakin3_tcpa_10dk, yakin3_boy_100m, yakin3_var, risk_min_cpa_km, risk_tcpa_10dk, risk_n_cpa300, risk_var, onde_mesafe_km, onde_goreli_v_10kn, onde_var
- Sabit kolonlar (9): boy_100m, en_10m, su_cekimi_10m, knn_e_fark_0m, knn_e_fark_500m, knn_e_fark_1000m, knn_e_fark_2000m, knn_hiz_0m_10kn, knn_hiz_1000m_10kn

## cnn (cnn, trafik girdisi: var)

- Yüklü model dosyası: `deneyler/model_karsilastirma/modeller/cnn/model.pt`
- Giriş dizisi: 11 zaman noktası (T-300 ... T, 30 sn) x 38 kolon + 9 sabit kolon (sabit kolonlar her zaman adımına eklenir)
- Koşuda acik_03 adım 0'da modele giden dizi: (11, 38) + (9,) — eğitimdekiyle aynı: True
- Hedefler: rota_eksen_farki_der, hiz_kn (tek model, iki çıkış)
- Ayarlar: `{"gizli": 64, "dropout": 0.0, "lr": 0.002, "batch": 512, "epok": 40, "sabir": 5, "wd": 1e-05}`
- Zaman adımı kolonları (38): s_10km, e_100m, rota_eksen_farki_10der, hiz_10kn, kendi_kayit_eksik, n_1nm_log, n_2nm_log, yakin1_ileri_km, yakin1_sancak_km, yakin1_goreli_vileri_10kn, yakin1_goreli_vsancak_10kn, yakin1_cpa_km, yakin1_tcpa_10dk, yakin1_boy_100m, yakin1_var, yakin2_ileri_km, yakin2_sancak_km, yakin2_goreli_vileri_10kn, yakin2_goreli_vsancak_10kn, yakin2_cpa_km, yakin2_tcpa_10dk, yakin2_boy_100m, yakin2_var, yakin3_ileri_km, yakin3_sancak_km, yakin3_goreli_vileri_10kn, yakin3_goreli_vsancak_10kn, yakin3_cpa_km, yakin3_tcpa_10dk, yakin3_boy_100m, yakin3_var, risk_min_cpa_km, risk_tcpa_10dk, risk_n_cpa300, risk_var, onde_mesafe_km, onde_goreli_v_10kn, onde_var
- Sabit kolonlar (9): boy_100m, en_10m, su_cekimi_10m, knn_e_fark_0m, knn_e_fark_500m, knn_e_fark_1000m, knn_e_fark_2000m, knn_hiz_0m_10kn, knn_hiz_1000m_10kn

## catboost (catboost, trafik girdisi: var)

- Yüklü model dosyası: `deneyler/model_karsilastirma/modeller/catboost/rota.cbm`, `deneyler/model_karsilastirma/modeller/catboost/hiz.cbm`
- Giriş dizisi: 11 zaman noktası (T-300 ... T, 30 sn) x 38 kolon + 9 sabit kolon (düzleştirilmiş vektör: 427)
- Koşuda acik_03 adım 0'da modele giden dizi: (11, 38) + (9,) — eğitimdekiyle aynı: True
- Hedefler: rota_eksen_farki_der, hiz_kn (iki ayrı CatBoostRegressor)
- Ayarlar: `{"iterations": 2000, "depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 3, "od_wait": 100}`
- Zaman adımı kolonları (38): s_10km, e_100m, rota_eksen_farki_10der, hiz_10kn, kendi_kayit_eksik, n_1nm_log, n_2nm_log, yakin1_ileri_km, yakin1_sancak_km, yakin1_goreli_vileri_10kn, yakin1_goreli_vsancak_10kn, yakin1_cpa_km, yakin1_tcpa_10dk, yakin1_boy_100m, yakin1_var, yakin2_ileri_km, yakin2_sancak_km, yakin2_goreli_vileri_10kn, yakin2_goreli_vsancak_10kn, yakin2_cpa_km, yakin2_tcpa_10dk, yakin2_boy_100m, yakin2_var, yakin3_ileri_km, yakin3_sancak_km, yakin3_goreli_vileri_10kn, yakin3_goreli_vsancak_10kn, yakin3_cpa_km, yakin3_tcpa_10dk, yakin3_boy_100m, yakin3_var, risk_min_cpa_km, risk_tcpa_10dk, risk_n_cpa300, risk_var, onde_mesafe_km, onde_goreli_v_10kn, onde_var
- Sabit kolonlar (9): boy_100m, en_10m, su_cekimi_10m, knn_e_fark_0m, knn_e_fark_500m, knn_e_fark_1000m, knn_e_fark_2000m, knn_hiz_0m_10kn, knn_hiz_1000m_10kn
