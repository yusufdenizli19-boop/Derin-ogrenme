# IMDB Duygu Analizi — Dropout ile Aşırı Öğrenmeyi Azaltma (NVIDIA Jetson TX2)

Marmara Üniversitesi Teknik Bilimler MYO, Yapay Zeka Programcılığı, **Derin Öğrenme** dersi uygulamalı lab çalışması.

Hocamızın IMDB film yorumu sınıflandırma notebook'unda modelin **aşırı öğrendiği (overfitting)** görüldü. Hocamız iki çözüm önerdi: nöron sayısını azaltmak ya da **dropout** eklemek. En uygunu dropout olduğu için modele dropout eklendi (v2) ve model, okulun **NVIDIA Jetson TX2** geliştirme kartında eğitildi.

> 📖 Sürecin baştan sona, yapıldığı sırayla adım adım anlatımı: **[surec/README.md](surec/README.md)**

---

## İçindekiler
- [Proje özeti ve sonuçlar](#proje-özeti-ve-sonuçlar)
- [v1 → v2 değişiklikleri](#v1--v2-değişiklikleri)
- [Nasıl çalıştırılır](#nasıl-çalıştırılır)
- [Jetson TX2 kurulum notları](#jetson-tx2-kurulum-notları)
- [Dosyalar](#dosyalar)

---

## Proje özeti ve sonuçlar

**Görev:** IMDB yorumlarını olumlu (1) / olumsuz (0) olarak sınıflandırmak. Veri seti 25.000 eğitim ve 25.000 test yorumundan oluşuyor. Yorumlar 10.000 kelimelik multi-hot vektörlere çevriliyor.

**Model (v2):**

```
Giriş (10.000) → Dense(16, relu) → Dropout(0.5) → Dense(16, relu) → Dropout(0.5) → Dense(1, sigmoid)
```

### Dropout'suz ve dropout'lu karşılaştırma (Jetson TX2, 20 epoch)

| Model | En düşük doğrulama kaybı | 20. epoch doğrulama kaybı | 20. epoch doğrulama doğruluğu |
|---|---|---|---|
| Dropout'suz (v1 modeli) | 0.2717 (4. epoch) | 0.7020 | 0.8672 |
| **Dropout(0.5) (v2)** | 0.2761 (6. epoch) | **0.5521** | **0.8857** |

![Dropout karşılaştırması](jetson_sonuclari/grafikler/09.png)

**Yorum:**
- Dropout, aşırı öğrenmenin başladığı noktayı **4. epoch'tan 6. epoch'a** erteledi.
- Doğrulama kaybı dropout'lu modelde çok daha yavaş yükseliyor. 20. epoch'ta 0.70 yerine 0.55.
- Eğitim ve doğrulama kaybı arasındaki fark (genelleme açığı) her epoch'ta daha küçük kalıyor.
- En düşük doğrulama kaybı iki modelde de hemen hemen aynı (≈0.27). Yani dropout modelin ulaşabildiği en iyi sonucu büyütmedi ama modeli ezberlemeye karşı **daha dayanıklı** hale getirdi.

![Aşırı öğrenme grafiği](jetson_sonuclari/grafikler/08.png)

### Son model (dropout'lu, 6 epoch, tüm eğitim verisi) — test sonuçları

| Ölçüt | Değer |
|---|---|
| Test doğruluğu (accuracy) | **0.8836** |
| Test kaybı | 0.2908 |
| Precision | 0.8994 |
| Recall | 0.8637 |
| F1 | 0.8812 |

Karşılaştırma için: v1'in (dropout'suz, 4 epoch) Colab'daki test doğruluğu 0.8842'ydi.

![Tahmin olasılıkları ve karışıklık matrisi](jetson_sonuclari/grafikler/11.png)

Model kapasitesi deneyi (Jetson TX2, dropout'suz):

| Nöron sayısı | En düşük doğrulama kaybı | 20. epoch doğrulama doğruluğu |
|---|---|---|
| 4 | 0.2752 (8. epoch) | 0.8748 |
| 16 | 0.2775 (4. epoch) | 0.8646 |
| 512 | 0.2664 (2. epoch) | 0.8843 |

Örnek tahminler:
- "This movie was fantastic, I loved the acting and the story" → olumlu olasılığı **0.859**
- "Terrible film, boring plot and a complete waste of time" → olumlu olasılığı **0.031**

Tüm grafikler [`jetson_sonuclari/grafikler/`](jetson_sonuclari/grafikler/) klasöründe, çalıştırmanın tam çıktısı da [`jetson_sonuclari/calisma.log`](jetson_sonuclari/calisma.log) dosyasında.

---

## v1 → v2 değişiklikleri

| # | Değişiklik | Neden |
|---|---|---|
| 1 | Ana modele ve son modele her `Dense(16)` katmanından sonra `layers.Dropout(0.5)` eklendi | Aşırı öğrenmeyi azaltmak (hocanın önerisi) |
| 2 | Yeni bölüm: **Dropout karşılaştırması** (dropout'suz ve dropout'lu model, aynı grafikte) | Dropout'un etkisini göstermek |
| 3 | Son modelde `epochs=4` yerine `epochs=en_iyi_epoch` | Dropout en iyi epoch'u değiştirir (4 → 6), sabit 4 artık doğru değil |
| 4 | `from tensorflow.keras.datasets import imdb` satırı yorum satırından çıkarıldı | v1'de bu satır yorum satırıydı, notebook baştan çalıştırılınca hata veriyordu |
| 5 | ROC/AUC hesabı `scikit-learn` yerine NumPy ile yapıldı | Jetson'da scikit-learn kurulu değil. Sonuç sklearn ile aynı (test edildi) |
| 6 | Mimari şeması Dropout katmanlarını da çiziyor | Eski kod Dropout katmanında `units` aradığı için hata verirdi |
| 7 | Eski hücre çıktıları temizlendi | Dropout'suz modele aittiler, yanıltıcıydılar |
| 8 | Açıklama hücresine `layers.Dropout(rate)` açıklaması eklendi | Notebook'un diğer açıklamalarıyla tutarlı olsun diye |

### Jetson için `.py` sürümü (`IMDB_gelistirilmis_v2_jetson.py`)
Jetson'da Jupyter olmadığı için notebook'un kod hücreleri tek bir Python dosyasına çevrildi. Notebook'tan farkları:
- `plt.show()` grafikleri ekrana açmak yerine `grafikler/01.png, 02.png, …` olarak kaydediyor.
- Notebook'ta hücrenin son satırı otomatik gösterilir. `.py`'de bu satırlar `print(...)` içine alındı.
- TensorFlow GPU belleği için `set_memory_growth` açıldı. Jetson'da CPU ve GPU aynı 8 GB RAM'i paylaşıyor.
- **Bellek yaması:** İlk `model.fit` çağrısında 15.000 × 10.000 boyutlu eğitim verisi (~600 MB) tek seferde GPU'ya kopyalanınca `Dst tensor is not initialized` hatası alındı ([ilk çalıştırma logu](jetson_sonuclari/calisma_1_bellek_hatasi.log)). TX2'de CPU ve GPU aynı 8 GB RAM'i paylaştığı için bellek yetmedi. Hatadan önce ilk 5 grafik kaydedilmişti. 100 MB'tan büyük diziler artık `fit/evaluate/predict` sırasında `tf.data` ile 512'lik parçalar halinde gönderiliyor. Yama yalnızca `.py` dosyasında var, `.ipynb` aynen kaldı. Model ve sonuçlar değişmiyor.

---

## Nasıl çalıştırılır

### Google Colab
`IMDB_gelistirilmis_v2.ipynb` dosyasını Colab'da açıp **Çalışma zamanı → Tümünü çalıştır** demek yeterli. Ek kurulum gerekmiyor.

### Jetson TX2
TensorFlow kurulduktan sonra ([kurulum notları](#jetson-tx2-kurulum-notları)). Kart, laptoptan **SSH** ile uzaktan yönetildi:

```bash
# Kartın IP adresi, kartta şu komutla öğrenilir:
hostname -I

# Laptoptan bağlanma (SSH anahtarı kurulduktan sonra şifre sorulmaz):
ssh nvidia@<kartın-ip-adresi>

# Dosyayı laptoptan karta kopyalama:
scp IMDB_gelistirilmis_v2_jetson.py nvidia@<kartın-ip-adresi>:~/imdb_v2/

# Kartta çalıştırma: nohup sayesinde SSH bağlantısı kopsa da eğitim devam eder
cd ~/imdb_v2
nohup python3 IMDB_gelistirilmis_v2_jetson.py > calisma.log 2>&1 &
tail -f calisma.log   # çıktıyı canlı izlemek için
```

- Şifresiz bağlantı için laptopta `ssh-keygen -t ed25519` ile anahtar oluşturulup kartın `~/.ssh/authorized_keys` dosyasına eklendi.
- Her epoch GPU'da yaklaşık 2 saniye sürdü.
- Grafikler dosyanın yanındaki `grafikler/` klasörüne kaydedilir.
- Eğitim sürerken GPU kullanımını izlemek için ikinci bir terminalde `tegrastats` çalıştırılabilir (`GR3D_FREQ` = GPU kullanımı).

---

## Jetson TX2 kurulum notları

### Kartın sistemi

| | |
|---|---|
| Kart | NVIDIA Jetson TX2 geliştirme kiti (P2597 taşıyıcı kart) |
| JetPack / L4T | JetPack 4.6.x / L4T R32.7.6 (TX2 için son sürüm) |
| İşletim sistemi | Ubuntu 18.04.6 LTS |
| Python | 3.6.9 |
| Hazır gelenler | numpy 1.13.3, pandas 0.22, matplotlib 2.1.1, OpenCV 4.1.1 |
| Eksikler | TensorFlow, Keras, PyTorch, scikit-learn, Jupyter |

### ⚠️ Kartı bozmamak için kurallar
- `do-release-upgrade` **asla** çalıştırılmamalı. Ubuntu yükseltmesi NVIDIA sürücülerini bozar. Güncelleme penceresi çıkarsa "Don't Upgrade" seçilmeli.
- Toplu `sudo apt upgrade` yapılmamalı, sadece gereken paketler kurulmalı.
- Python paketleri `--user` ile kurulmalı. Böylece sistemin kendi Python paketlerine dokunulmaz.
- Kurulum sırasında güç kesilmemeli.

### TensorFlow 2.7 kurulumu (adım adım)

**1. Sistem kütüphaneleri** (NVIDIA'nın resmi listesi):
```bash
sudo apt-get update
sudo apt-get install libhdf5-serial-dev hdf5-tools libhdf5-dev zlib1g-dev zip libjpeg8-dev liblapack-dev libblas-dev gfortran
```

**2. Hangi TensorFlow sürümleri var?** (hiçbir şey kurmaz, sadece listeler):
```bash
pip3 install tensorflow==listele --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v461
# → from versions: 1.15.5+nv22.1, 2.7.0+nv22.1
```

**3. TensorFlow dosyasını indir** (353 MB, kaldığı yerden devam edebilir):
```bash
mkdir -p ~/indirilenler && cd ~/indirilenler
wget -c --tries=0 --timeout=60 -O tensorflow-2.7.0+nv22.1-cp36-cp36m-linux_aarch64.whl "https://developer.download.nvidia.com/compute/redist/jp/v461/tensorflow/tensorflow-2.7.0%2Bnv22.1-cp36-cp36m-linux_aarch64.whl"
```

**4. Uyumlu numpy ve derleme araçları:**
```bash
python3 -m pip install --user --default-timeout=120 numpy==1.19.4 "Cython<3" pkgconfig
```

**5. h5py 3.1.0'ı derle** (15-40 dakika):
```bash
H5PY_SETUP_REQUIRES=0 HDF5_DIR=/usr/lib/aarch64-linux-gnu/hdf5/serial python3 -m pip install --user --no-build-isolation --default-timeout=120 h5py==3.1.0
```

**6. TensorFlow'u kur ve Keras sürümünü sabitle:**
```bash
python3 -m pip install --user --default-timeout=120 ~/indirilenler/tensorflow-2.7.0+nv22.1-cp36-cp36m-linux_aarch64.whl
python3 -m pip install --user keras==2.7.0 tensorflow-estimator==2.7.0
```

**7. Test:**
```bash
python3 -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
# → 2.7.0
# → [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

### Karşılaşılan sorunlar ve çözümleri

| Sorun | Sebep | Çözüm |
|---|---|---|
| Kart açılmıyor, USB'den (recovery modunda bile) görünmüyor, HDMI'den görüntü yok | Güç kablosu tam oturmamıştı | Güç fişini karta ve prize sıkıca takmak |
| `ReadTimeoutError: ... Read timed out` (pip, %20'de) | 353 MB'lık dosya yavaş Wi-Fi'de (~120 kB/s) pip ile inerken bağlantı koptu | Dosyayı `wget -c` ile ayrı indirip yerel dosyadan kurmak (adım 3) |
| `xlocale.h: No such file or directory` → `No matching distribution found for h5py~=3.1.0` | pip, h5py'yi derlerken kendi içinde numpy 1.12 kurmaya çalışıyor. Bu eski numpy Ubuntu 18.04'te derlenemiyor | numpy 1.19.4 ve Cython<3'ü önceden kurup h5py'yi `--no-build-isolation` ile derlemek (adım 4-5) |
| `uff 0.6.9 requires protobuf>=3.3.0, but you have protobuf 3.0.0` | Kartta önceden var olan bir uyumsuzluk (TensorRT'nin `uff` aracı ve Ubuntu'nun eski protobuf'u) | Bilgilendirme amaçlı, kurulumu etkilemiyor |
| TensorFlow yüklenip GPU'yu gördü, ama model kurulurken `ImportError: cannot import name 'dtensor'` (Keras yüklenemedi) | NVIDIA paketi sadece `keras~=2.6` istiyor. pip de bu yüzden TensorFlow 2.7 ile uyumsuz yeni Keras (2.10) ve tensorflow-estimator (2.8) seçti | `keras==2.7.0 tensorflow-estimator==2.7.0` ile sürümleri sabitlemek (adım 6) |
| Eğitimde `Dst tensor is not initialized` | ~600 MB'lık eğitim verisi tek seferde GPU'ya kopyalanamıyor (CPU ve GPU aynı 8 GB RAM'i paylaşıyor) | `.py` dosyasındaki bellek yaması, veriyi parça parça gönderiyor |

---

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `IMDB_gelistirilmis.ipynb` | v1: hocanın orijinal notebook'u (dropout'suz) |
| `IMDB_gelistirilmis_v2.ipynb` | v2: dropout eklenmiş, Jetson uyumlu notebook |
| `IMDB_gelistirilmis_v2_jetson.py` | v2'nin Jetson'da Jupyter'sız çalışan `.py` sürümü |
| `jetson_sonuclari/calisma.log` | Jetson'daki başarılı çalıştırmanın tam çıktısı |
| `jetson_sonuclari/calisma_1_bellek_hatasi.log` | Bellek yamasından önceki ilk çalıştırma (hata) |
| `jetson_sonuclari/grafikler/` | Jetson'da üretilen 13 grafik |

---

**Hazırlayan:** Muhammet Hasan Ali ÇOLAK — Marmara Üniversitesi Teknik Bilimler MYO, Yapay Zeka Programcılığı
