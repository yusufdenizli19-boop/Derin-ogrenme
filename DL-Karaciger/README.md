# Karaciğer Hastalığı Teşhisi: Derin Öğrenme (MLP) ile Makine Öğrenmesi Karşılaştırması

Bu çalışmada UCI **Indian Liver Patient Dataset** (`indian_liver_patient.csv`, **583 kayıt**, **10 giriş özelliği**) üzerinde karaciğer hastalığı tahmini yapılmış; klasik makine öğrenmesi algoritmaları (**Lojistik Regresyon**, **Random Forest**, **SVM (RBF)**) ile bir derin öğrenme modeli (**Çok Katmanlı Algılayıcı / MLP**) karşılaştırılmıştır. Tüm deneylerde tekrarlanabilirlik için `SEED = 26` kullanılmıştır.

---

## Veri Seti ve Ön İşleme Özeti

- **Toplam kayıt:** 583 (`416` Karaciğer Hastası / `%71,4`, `167` Sağlıklı / `%28,6`)
- **Cinsiyet dağılımı:** `441` Erkek (`Male`), `142` Kadın (`Female`)
- **Eksik veriler:** Yalnızca `Albumin_and_Globulin_Ratio` sütununda `4` eksik değer tespit edilmiş ve sütun ortalaması ile doldurulmuştur.
- **Ön işleme:** `Gender` sütunu one-hot encoding (`drop_first=True` → `Gender_Male`) ile sayısallaştırılmış; veriler `%70` eğitim (`408`) / `%30` test (`175`) olarak tabakalı (`stratify=y`) ayrılmıştır. `StandardScaler` yalnızca eğitim kümesine `fit` edilerek veri sızıntısı önlenmiştir.
- **Sınıf dengesizliği:** Tüm modellerde `class_weight='balanced'` (`0 -> 1.7436`, `1 -> 0.7010`) uygulanmıştır.

---

## Test Kümesi Sonuçları (%30 Ayrım, n = 175)

| Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lojistik Regresyon** | 0.6057 | **0.8784** | 0.5200 | **0.8200** | 0.6533 | 0.7274 |
| **Random Forest** | 0.6857 | 0.8125 | 0.7280 | 0.5800 | 0.7679 | 0.7475 |
| **SVM (RBF)** | **0.7314** | 0.7407 | **0.9600** | 0.1600 | **0.8362** | **0.7541** |
| **MLP (Derin Öğrenme)** | 0.6286 | 0.8659 | 0.5680 | 0.7800 | 0.6860 | 0.7171 |

> **Not:** Keras MLP mimarisi (`Input(10) -> Dense(32, ReLU) -> Dropout(0.3) -> Dense(16, ReLU) -> Dropout(0.3) -> Dense(1, Sigmoid)`, toplam `897` parametre) `EarlyStopping(patience=20)` ile `63. epoch` sonunda durmuştur.

---

## 5-Katlı Stratified K-Fold Çapraz Doğrulama (Ortalama ± Std)

Tek bir eğitim/test ayrımı küçük veri setlerinde şansa duyarlı olabildiği için tüm modeller 5 katlı tabakalı çapraz doğrulama ile yeniden değerlendirilmiştir:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.6981 ± 0.0223** | 0.8329 ± 0.0250 | **0.7235 ± 0.0457** | **0.7732 ± 0.0226** | **0.7566 ± 0.0340** |
| **MLP (Derin Öğrenme)** | 0.6432 ± 0.0433 | 0.8772 ± 0.0512 | 0.5863 ± 0.0821 | 0.6985 ± 0.0533 | 0.7154 ± 0.0280 |
| **Lojistik Regresyon** | 0.6329 ± 0.0371 | 0.8869 ± 0.0656 | 0.5646 ± 0.0875 | 0.6840 ± 0.0530 | 0.7535 ± 0.0441 |
| **SVM (RBF)** | 0.6226 ± 0.0657 | **0.9166 ± 0.0606** | 0.5215 ± 0.0977 | 0.6592 ± 0.0844 | 0.7437 ± 0.0506 |

---

## Görseller

| Keşifsel Analiz (Sınıf & Cinsiyet) | Korelasyon Matrisi |
| :---: | :---: |
| ![Sınıf ve Cinsiyet Dağılımı](grafikler/1_sinif_cinsiyet_dagilimi.png) | ![Korelasyon Matrisi](grafikler/2_korelasyon_matrisi.png) |

| Karışıklık Matrisleri | ROC Eğrileri |
| :---: | :---: |
| ![Karışıklık Matrisleri](grafikler/5_karisiklik_matrisleri.png) | ![ROC Eğrileri](grafikler/6_roc_egrileri.png) |

| Model Karşılaştırması | 5-Katlı Çapraz Doğrulama |
| :---: | :---: |
| ![Model Karşılaştırması](grafikler/7_model_karsilastirma.png) | ![Çapraz Doğrulama](grafikler/9_capraz_dogrulama.png) |

---

## Genel Değerlendirme

1. **Tekli Ayrım vs. Çapraz Doğrulama:** Tekli `%70/%30` test ayrımında `SVM (RBF)` en yüksek `F1` (`0.8362`) skoruna ulaşmış gibi görünse de, bu skor `Specificity = 0.1600` (sağlıklı 50 kişinin 42'sini hasta tahmin etme) pahasına elde edilmiştir. 5-katlı çapraz doğrulamada ise **Random Forest** hem en yüksek ortalama `F1` (`0.7732`) ve `ROC-AUC` (`0.7566`) hem de en düşük standart sapma (`± 0.0226`) ile en kararlı model olmuştur.
2. **Küçük Tablo Verisinde DL vs. ML:** `583` satırlık küçük bir tablo veri setinde ağaç tabanlı topluluk yöntemi (Random Forest), `897` parametreli MLP derin öğrenme modelini geride bırakmıştır. Derin öğrenme modelleri genellikle yüksek hacimli veya metin/görüntü gibi yapılandırılmamış verilerde daha belirgin üstünlük sağlamaktadır.
3. **Klinik Özellikler:** Random Forest özellik önemlerine göre bilirubin (`Total_Bilirubin`, `Direct_Bilirubin`), enzim (`Alkaline_Phosphotase`, `Aspartate_Aminotransferase`, `Alamine_Aminotransferase`) ve yaş değerleri karaciğer hastalığı teşhisinde en belirleyici değişkenlerdir.

---

## Dosyalar

- `indian_liver_patient.csv`: Veri seti
- `karaciger_dl_vs_ml.py`: Tüm analizleri, grafikleri ve 5-katlı çapraz doğrulamayı çalıştıran Python betiği
- `karaciger_dl_vs_ml.ipynb`: Etkileşimli Jupyter Notebook sürümü
- `Karaciger_Hastaligi_Rapor.docx`: Çalışmanın ayrıntılı Word raporu
- `grafikler/`: Üretilen tüm PNG grafikleri
- `sonuclar/`: `test_sonuclari.csv`, `cv_sonuclari.csv` ve `ozet.json`
