# Derin Öğrenme Çalışmaları (Yusuf Denizli)

Marmara Üniversitesi, Yapay Zeka Operatörlüğü (YZO) programı **Derin Öğrenme** dersi çalışmaları (`SEED = 26`).
**Araçlar:** Python, TensorFlow / Keras, scikit-learn

## Çalışmalar

| Çalışma | Ne yapıldı? | Sonuç |
| :--- | :--- | :--- |
| [odev.py](odev.py) | Temel ağırlık güncelleme alıştırması | Hedef sıfıra yakınsama döngüsü |
| [Perceptron](Perceptron) | AND kapısı, tek katmanlı Perceptron ve karar sınırı | `12. epoch` sonunda sıfır hata |
| [Hiperparametre](Hiperparametre) | Regresyonda (`y = 1 + sin(πp/2)`) 6 meta parametre deneyi + rapor | `RMSE = 0.00148` · `R² = 0.99999` (`tanh`, `Adam`, `5x50`) |
| [Diyabet Tahmini Odev](Diyabet%20Tahmini%20Odev) | Sentetik diyabet verisinde (N=5000) 6 DNN yapılandırması + rapor | `5 K-Fold`: `F1 = 0.7043` · `AUC = 0.7615` |
| [Karaciger](Karaciger) | Keras MLP, Lojistik Regresyon, Random Forest ve SVM + 5-Fold CV + rapor | En iyi CV (`Random Forest`): `F1 = 0.7732` · `AUC = 0.7566` |
| [IMDb](IMDb) | 50.000 film yorumunda LSTM / BiLSTM, Dropout ve birim deneyleri + rapor | Doğruluk **%87,08** (`LSTM-128`) · `AUC = 0.9405` (`Baseline`) |

> **Not:** `Jetson-TX2` çalışması ortak proje olarak hazırlanmış olup ayrıca fork edilerek hesaba eklenecektir.
