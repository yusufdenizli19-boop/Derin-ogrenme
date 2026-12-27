# IMDb Film Yorumları ile Duygu Analizi (LSTM ve Parametre Deneyleri)

Bu çalışmada 50.000 İngilizce film yorumundan oluşan **IMDb** veri seti üzerinde duygu analizi (`positive` / `negative`) için **LSTM** ve **Bidirectional LSTM** modelleri eğitilmiş, Dropout oranı ve gizli birim sayısı kontrollü deneylerle karşılaştırılmıştır. Tüm deneylerde tekrarlanabilirlik için `SEED = 26` kullanılmıştır.

---

## Veri Seti ve Ön İşleme Özeti

- **Ham veri:** `50.000` yorum → tekrar eden `420` yorum çıkarıldıktan sonra **`49.580`** benzersiz yorum
- **Sınıf dağılımı:** `24.882` olumlu (`positive`), `24.698` olumsuz (`negative`) — dengeli dağılım
- **Kelime uzunluğu:** Ortalama `233.96` kelime, medyan `175` kelime, en uzun `2.493` kelime
- **Eğitim / Test ayrımı:** `%80` eğitim (`39.664`) / `%20` test (`9.916`), `stratify=etiket`
- **Vektörleştirme (`TextVectorization`):** Sözlük boyutu `10.000`, sabit dizi uzunluğu `200` (sadece eğitim kümesine `adapt` uygulanmıştır). Zipf analizine göre en sık `10.000` kelime, eğitimdeki toplam `9.252.751` kelime kullanımının **`%94,81`**'ini kapsamaktadır.

---

## Kontrollü Parametre Deneyleri

| Deney | LSTM Birim | Dropout | Bidirectional | Parametre | Çalışan Epoch | En İyi Epoch | En İyi `val_loss` | Test Accuracy | Test F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (LSTM-64, Dropout 0.5)** | 64 | 0.5 | Hayır | 673.089 | 3 | 1 | 0.3161 | 0.8681 | 0.8681 | **0.9405** |
| **Deney 1 (LSTM-64, Dropout 0.2)** | 64 | 0.2 | Hayır | 673.089 | 4 | 2 | **0.3139** | 0.8690 | 0.8690 | 0.9403 |
| **Deney 2 (LSTM-128, Dropout 0.5)** | 128 | 0.5 | Hayır | 738.945 | 4 | 2 | 0.3271 | **0.8708** | **0.8708** | 0.9370 |
| **Deney 3 (BiLSTM-64, Dropout 0.5)** | 64 | 0.5 | Evet | 706.177 | 3 | 1 | 0.3259 | 0.8632 | 0.8629 | 0.9395 |

---

## Ek Analiz Bulguları (Baseline Model)

- **Tahmin Güveni:** Test tahminlerinin `%63,04`'ü çok emin bölgede (`<0.1` veya `>0.9`), yalnızca `%6,51`'i kararsız bölgede (`0.4–0.6`) yer almıştır.
- **ROC-AUC ve Eşik:** `AUC = 0.9405`. Varsayılan `0.50` eşiğinde doğruluk `0.8681` iken, test seti üzerindeki en yüksek doğruluk (`0.8693`) `0.51` eşiğinde gözlenmiştir.
- **Kelime Skorları:** Tekil kelime testlerinde en olumsuz skorlar `worst (0.1642)`, `waste (0.2032)`, `awful (0.2173)`, `terrible (0.2349)`; en olumlu skorlar `excellent (0.7226)`, `amazing (0.6888)`, `wonderful (0.6871)`, `perfect (0.6773)` olarak ölçülmüştür.
- **Örnek Cümle Testleri:**
  - `"This movie was fantastic, I loved the acting and the story"` → `0.7505` (**positive**)
  - `"Terrible film, boring plot and a complete waste of time"` → `0.0275` (**negative**)
  - `"The film was not good at all"` → `0.5631` (**positive**)
  - `"Not bad at all, I actually enjoyed the performances"` → `0.3793` (**negative**)

---

## Görseller

| Sınıf Dağılımı | Kelime Sayısı Dağılımı |
| :---: | :---: |
| ![Sınıf Dağılımı](grafikler/1_sinif_dagilimi.png) | ![Kelime Sayısı](grafikler/2_kelime_sayisi_dagilimi.png) |

| Baseline Eğitim Eğrileri | Baseline Karışıklık Matrisi |
| :---: | :---: |
| ![Baseline Eğitim](grafikler/3_baseline_egitim_grafigi.png) | ![Karışıklık Matrisi](grafikler/4_baseline_karisiklik_matrisi.png) |

| Deney Doğrulama Eğrileri | Test Başarı Karşılaştırması |
| :---: | :---: |
| ![Deney Eğrileri](grafikler/5_deney_egrileri.png) | ![Test Doğruluğu](grafikler/6_test_dogrulugu.png) |

| Zipf Kelime Sıklığı | Tahmin Olasılıkları Histogramı |
| :---: | :---: |
| ![Zipf](grafikler/7_zipf_kelime_sikligi.png) | ![Olasılık Histogramı](grafikler/8_olasilik_histogrami.png) |

| ROC Eğrisi ve Eşik Analizi | Kelime Duygu Skorları |
| :---: | :---: |
| ![ROC ve Eşik](grafikler/9_roc_esik_analizi.png) | ![Kelime Skorları](grafikler/10_kelime_duygu_skorlari.png) |

---

## Dosyalar

- `imdb_duygu_analizi_lstm.py`: Veri yükleme, temizlik, LSTM/BiLSTM deneyleri, ek analizler ve tüm grafikleri üreten betik
- `IMDb_Duygu_Analizi_LSTM.ipynb`: Colab ve yerel çalıştırmaya uygun Jupyter Notebook
- `IMDB_Duygu_Analizi_Rapor.docx`: Çalışmanın ayrıntılı Word raporu
- `grafikler/`: Üretilen tüm PNG grafikleri
- `sonuclar/`: `deney_tablosu.csv` ve `ozet.json`
