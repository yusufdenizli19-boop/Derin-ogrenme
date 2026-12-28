# Süreç: Jetson TX2 üzerinde IMDB + Dropout çalışması (adım adım)

Bu belge, çalışmanın **yapıldığı sırayla** nasıl ilerlediğini anlatır: kartın açılmamasından eğitimin sonuçlarına kadar. Kısa özet, kurulum komutları ve sorun tablosu için [ana README](../README.md)'ye bakın.

> Kurulum ve hata ayıklama adımları yapay zekâ asistanı **Claude Code** desteğiyle yapıldı.

---

## Kısaca

| | |
|---|---|
| **Elimizde ne vardı?** | Okulun NVIDIA Jetson TX2 geliştirme kartı (Ubuntu 18.04 kurulu, eski bir sistem) ve hocanın IMDB duygu analizi notebook'u |
| **Görev** | Notebook'u kartın GPU'sunda çalıştırmak ve aşırı öğrenmeyi azaltmak için modele **Dropout** eklemek |
| **Ana kısıt** | Kartın işletim sistemi bozulmamalı. Yanlış bir güncelleme sistemi kullanılamaz hale getirebilir. |
| **Karşılaşılan sorunlar** | Kart açılmadı · TensorFlow ve Jupyter yoktu · indirme zaman aşımı · h5py derlenemedi · Keras sürüm uyuşmazlığı · GPU bellek hatası |
| **Sonuç** | Model kartın GPU'sunda eğitildi. Test doğruluğu **%88,36**. Dropout aşırı öğrenmeyi belirgin şekilde azalttı. Sistemde hiçbir paket kaldırılmadı ya da yükseltilmedi. |

**Akış:** Kartı tanıma → kartı açma → sistemi inceleme → plan → sistem kütüphaneleri → TensorFlow sürümünü bulma → indirme → h5py → SSH bağlantısı → TensorFlow + Keras → ilk çalıştırma (hata) → bellek yaması → başarılı çalıştırma → sonuçlar

---

## İçindekiler
1. [Kartı tanıma](#adım-1--kartı-tanıma)
2. [Kart açılmıyordu](#adım-2--kart-açılmıyordu)
3. [Sistemi bozmadan inceleme](#adım-3--sistemi-bozmadan-inceleme)
4. [Plan: neyi kuracağız, neyi kurmayacağız?](#adım-4--plan-neyi-kuracağız-neyi-kurmayacağız)
5. [Sistem kütüphaneleri](#adım-5--sistem-kütüphaneleri)
6. [Hangi TensorFlow sürümü?](#adım-6--hangi-tensorflow-sürümü)
7. [Sorun: indirme zaman aşımı](#adım-7--sorun-indirme-zaman-aşımı)
8. [Sorun: h5py derlenemedi](#adım-8--sorun-h5py-derlenemedi)
9. [Laptoptan SSH bağlantısı](#adım-9--laptoptan-ssh-bağlantısı)
10. [TensorFlow kurulumu ve Keras hatası](#adım-10--tensorflow-kurulumu-ve-keras-hatası)
11. [İlk çalıştırma: bellek hatası](#adım-11--ilk-çalıştırma-bellek-hatası)
12. [Bellek yaması ve başarılı çalıştırma](#adım-12--bellek-yaması-ve-başarılı-çalıştırma)
13. [Sonuçlar](#adım-13--sonuçlar)

---

## Adım 1 – Kartı tanıma

Jetson TX2, içinde GPU olan avuç içi büyüklüğünde bir bilgisayardır. Eğitilmiş modelleri cihazın üstünde çalıştırmak (*edge AI*) için tasarlanmıştır.

- **Modül** (soğutucunun altında):
  - 256 CUDA çekirdekli Pascal GPU
  - 6 çekirdekli ARM CPU
  - 8 GB RAM (**CPU ve GPU ortak kullanır**)
  - 32 GB dahili hafıza (eMMC)
- **Taşıyıcı kart (P2597):**
  - USB0 (micro-USB, bilgisayara bağlantı) ve USB1 (USB-A)
  - HDMI, Ethernet, SD kart, SATA
  - Wi-Fi antenleri ve CSI kamera modülü
  - POWER / RESET / VOL / REC düğmeleri

Kartta ayrıca bir USB hub ve USB Wi-Fi adaptörü takılıydı.

## Adım 2 – Kart açılmıyordu

**Belirti:** Güç verildiğinde bir LED yanıyordu ama fan dönmüyordu. HDMI'den görüntü gelmiyordu.

**Denenenler:**
1. Kartın micro-USB (USB0) portu laptopa bağlandı. Windows'ta NVIDIA'ya ait bir USB cihazı arandı (NVIDIA kartların USB kimliği `VID_0955`'tir):
   ```powershell
   Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0955|RNDIS' }
   ```
   Sonuç: hiçbir cihaz görünmedi.
2. USB kablosu değiştirildi. Yine bir şey görünmedi.
3. **Recovery modu** denendi (REC düğmesi basılıyken açma). Bu modda kart, işletim sistemi olmasa bile USB'de `APX` cihazı olarak görünmelidir. Yeşil ışıklar yandı ama Aygıt Yöneticisi'nde yine cihaz yoktu.
4. "Kartta hiç işletim sistemi kurulu olmayabilir mi?" sorusu üzerine karar verildi: karta yeniden kurulum (flash) gibi riskli bir şey yapmadan önce hocaya danışmak.

**Çözüm:** Hoca güç kablosunu oynatınca kart açıldı. Sorun **tam oturmamış güç fişiydi**.

> **Ders:** Kart hiçbir şekilde tepki vermiyorsa önce en basit şeye, yani güç bağlantısına bakılmalı. Recovery modunda bile USB'de görünmemesi, kartın enerji almadığına işaretti.

## Adım 3 – Sistemi bozmadan inceleme

Hiçbir şey kurmadan önce sadece **okuma yapan** komutlarla sistem tanındı:

```bash
cat /etc/nv_tegra_release; lsb_release -d; python3 --version; df -h /
```
```
# R32 (release), REVISION: 7.6, ...  BOARD: t186ref, EABI: aarch64
Description:	Ubuntu 18.04.6 LTS
Python 3.6.9
Filesystem      Size  Used Avail Use% Mounted on
/dev/mmcblk0p1   28G   21G  5,6G  79% /
```

Gereken Python paketleri kurulu mu diye bakıldı:

```bash
python3 -c "import importlib;[print(m, getattr(importlib.import_module(m),'__version__','?')) if importlib.util.find_spec(m) else print(m,'YOK') for m in ['numpy','tensorflow','keras','torch','pandas','matplotlib','sklearn','cv2','jupyter']]"
```
```
numpy 1.13.3
tensorflow YOK
keras YOK
torch YOK
pandas 0.22.0
matplotlib 2.1.1
sklearn YOK
cv2 4.1.1
jupyter YOK
```

**Ne öğrendik?**
- L4T R32.7.6, JetPack 4.6.x'e karşılık gelir. Bu, TX2 için çıkan **son sürümdür**.
- Kart Ubuntu 18.04'te kalmak zorundadır, çünkü daha yeni Ubuntu sürümleri için TX2 desteği yok.
- Python 3.6 eski olduğu için normal `pip install tensorflow` çalışmaz. NVIDIA'nın bu karta özel derlediği paket gerekir.
- Diskte yalnızca **5,6 GB** boş yer var.

## Adım 4 – Plan: neyi kuracağız, neyi kurmayacağız?

**Kartı bozmamak için konan kurallar:**
- `do-release-upgrade` **asla** çalıştırılmayacak. Ubuntu yükseltmesi NVIDIA sürücülerini bozar.
- Toplu `sudo apt upgrade` yapılmayacak. Sadece gereken paketler tek tek kurulacak.
- Python paketleri `--user` ile kurulacak. Böylece her şey `/home/nvidia/.local` altına gider ve sistemin kendi Python paketlerine dokunulmaz.

**Eksiklere karşı alınan kararlar:**

| Eksik | Karar | Neden |
|---|---|---|
| TensorFlow | NVIDIA'nın JetPack 4.6.1 için hazırladığı paketi kurmak | Kartın GPU'sunu kullanabilen tek yol bu |
| Jupyter | Kurmamak. Notebook'u `.py` dosyasına çevirmek (`IMDB_gelistirilmis_v2_jetson.py`) | Disk az, ekstra paket kurmamak için. Grafikler ekrana açılmak yerine PNG olarak kaydediliyor. |
| scikit-learn | Kurmamak. ROC/AUC hesabını numpy ile yazmak | Sadece bir grafik için koca bir kütüphane kurmaya gerek yok |

## Adım 5 – Sistem kütüphaneleri

NVIDIA'nın TensorFlow kurulum belgesindeki sistem kütüphaneleri kuruldu:

```bash
sudo apt-get update
sudo apt-get install libhdf5-serial-dev hdf5-tools libhdf5-dev zlib1g-dev zip libjpeg8-dev liblapack-dev libblas-dev gfortran
```
```
Aşağıdaki YENİ paketler kurulacak:
  gfortran gfortran-7 hdf5-tools libblas-dev libgfortran-7-dev liblapack-dev
0 paket yükseltilecek, 6 yeni paket kurulacak, 0 paket kaldırılacak ve 7 paket yükseltilmeyecek.
```

`0 paket yükseltilecek, 0 paket kaldırılacak` satırı önemli: mevcut sisteme hiç dokunulmadı, sadece yeni paketler eklendi.

## Adım 6 – Hangi TensorFlow sürümü?

NVIDIA'nın paket deposunda bu kart için hangi sürümlerin olduğu, hiçbir şey kurmadan listelendi. Var olmayan bir sürüm (`listele`) istenince pip mevcut sürümleri hata mesajında yazar:

```bash
pip3 install tensorflow==listele --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v461
```
```
from versions: 1.15.5+nv22.1, 2.7.0+nv22.1
```

**Seçim: 2.7.0.** Hocanın notebook'u TensorFlow 2 için yazılmış. 1.15 ise eski 1.x serisinden, notebook'u onunla çalıştırmak için kodu değiştirmek gerekirdi.

## Adım 7 – Sorun: indirme zaman aşımı

İlk kurulum denemesi:

```bash
python3 -m pip install --user --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v461 tensorflow==2.7.0+nv22.1
```
```
Downloading .../tensorflow-2.7.0%2Bnv22.1-cp36-cp36m-linux_aarch64.whl (353.7 MB)
     |██████▌                         | 71.3 MB 120 kB/s eta 0:39:01 ERROR: Exception:
...
socket.timeout: The read operation timed out
```

**Sebep:** 353,7 MB'lık dosya yaklaşık 120 kB/s hızla inerken bağlantı bir an yavaşladı ve pip indirmeyi kesti. pip kaldığı yerden devam edemiyor.

**Çözüm:** Dosya `wget` ile ayrı indirildi. `-c` kaldığı yerden devam eder, `--tries=0` bağlantı kopsa da durmadan yeniden dener:

```bash
mkdir -p ~/indirilenler && cd ~/indirilenler
wget -c --tries=0 --timeout=60 -O tensorflow-2.7.0+nv22.1-cp36-cp36m-linux_aarch64.whl "https://developer.download.nvidia.com/compute/redist/jp/v461/tensorflow/tensorflow-2.7.0%2Bnv22.1-cp36-cp36m-linux_aarch64.whl"
```

Ardından pip'e kurulum indirilen dosyadan yaptırıldı:

```bash
python3 -m pip install --user --default-timeout=120 ~/indirilenler/tensorflow-2.7.0+nv22.1-cp36-cp36m-linux_aarch64.whl
```

## Adım 8 – Sorun: h5py derlenemedi

TensorFlow, `h5py~=3.1.0` paketine ihtiyaç duyuyor. Bu paketin ARM için hazır sürümü yok, kart üzerinde derlenmesi gerekiyor. Derleme başarısız oldu:

```
xlocale.h: No such file or directory
...
No matching distribution found for h5py~=3.1.0
```

**Sebep:** pip, h5py'yi derlerken kendi içinde ayrı bir ortam açıp (*build isolation*) oraya çok eski **numpy 1.12** kuruyor. numpy 1.12, Ubuntu 18.04'te artık olmayan `xlocale.h` dosyasını arıyor. Ayrıca pip, eski h5py'yi derleyemeyen Cython 3'ü seçiyordu.

**Çözüm:** İki adımda yapıldı.

1. Uyumlu numpy ve derleme araçları önceden kuruldu:
   ```bash
   python3 -m pip install --user --default-timeout=120 numpy==1.19.4 "Cython<3" pkgconfig
   ```
   ```
   Successfully installed Cython-0.29.37 numpy-1.19.4 pkgconfig-1.5.5
   ```
   - `numpy==1.19.4`: Python 3.6 ile uyumlu ve bu kart için hazır paketi olan sürüm, derleme gerekmiyor.
   - `"Cython<3"`: eski h5py'yi derleyebilen son Cython sürümü.
2. h5py, pip'in ayrı ortamı kapatılarak (`--no-build-isolation`) derlendi. Böylece az önce kurulan numpy'yi kullandı:
   ```bash
   H5PY_SETUP_REQUIRES=0 HDF5_DIR=/usr/lib/aarch64-linux-gnu/hdf5/serial python3 -m pip install --user --no-build-isolation --default-timeout=120 h5py==3.1.0
   ```
   Derleme kart üzerinde 15–40 dakika sürüyor.

> Arada görülen `uff 0.6.9 requires protobuf>=3.3.0, but you have protobuf 3.0.0` uyarısı kartta önceden vardı. Kurulumu etkilemiyor.

## Adım 9 – Laptoptan SSH bağlantısı

h5py derlenirken, kartı laptoptan uzaktan yönetmek için SSH kuruldu. Böylece komutlar kartın kendi klavyesi yerine laptoptan çalıştırılabildi.

1. Kartın IP adresi öğrenildi (kartta):
   ```bash
   hostname -I
   ```
   Birden fazla adres çıkarsa `172.17.x.x` Docker'ın iç adresidir, kullanılacak olan okul ağındaki adres.
2. Laptopta bir SSH anahtarı oluşturuldu (Windows PowerShell):
   ```powershell
   ssh-keygen -t ed25519 -f "$env:USERPROFILE\.ssh\id_ed25519"
   ```
   İlk denemede anahtar oluşmadı (`Saving key ... failed: No such file or directory`). Sadeleştirilmiş komutla tekrar denenince oluştu.
3. Anahtarın açık kısmı kartın `authorized_keys` dosyasına eklendi (son kez şifre soruldu, şifreyi kullanıcı kendisi girdi):
   ```powershell
   type "$env:USERPROFILE\.ssh\id_ed25519.pub" | ssh nvidia@<kartın-ip-adresi> "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
   ```
4. Artık şifresiz bağlanılabiliyor:
   ```powershell
   ssh nvidia@<kartın-ip-adresi>
   ```

## Adım 10 – TensorFlow kurulumu ve Keras hatası

TensorFlow kurulumu SSH üzerinden `nohup` ile başlatıldı. Böylece bağlantı kopsa da kurulum devam etti, çıktı da bir log dosyasına yazıldı:

```bash
# (özetle)
nohup python3 -m pip install --user --default-timeout=120 ~/indirilenler/tensorflow-2.7.0+nv22.1-cp36-cp36m-linux_aarch64.whl > ~/kurulum_kayitlari/tensorflow_kurulum.log 2>&1 &
```
```
Successfully installed ... tensorflow-2.7.0+nv22.1 ... keras-2.10.0 ... tensorflow-estimator-2.8.0
```

**Test:** TensorFlow 2.7.0 yüklendi ve GPU'yu gördü. Ama küçük bir test modeli kurulurken hata çıktı:

```
ImportError: cannot import name 'dtensor'
```

**Sebep:** Hata TensorFlow'da değil **Keras**'taydı. NVIDIA paketi Keras için sadece `keras~=2.6` şartını koyuyor. pip de bu yüzden en yeni uygun sürümleri, yani Keras 2.10 ve tensorflow-estimator 2.8'i seçti. Bunlar TensorFlow 2.7'de olmayan `dtensor` özelliğini arıyor.

**Çözüm:** Keras ve tensorflow-estimator, TensorFlow ile aynı sürüme (2.7.0) sabitlendi:

```bash
python3 -m pip install --user keras==2.7.0 tensorflow-estimator==2.7.0
```

Test tekrarlandı: Dropout'lu küçük bir model GPU'da eğitildi (`KERAS EGITIM OK`).

```bash
python3 -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```
```
2.7.0
[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

## Adım 11 – İlk çalıştırma: bellek hatası

`.py` dosyası laptoptan karta kopyalanıp `nohup` ile başlatıldı:

```bash
# Laptopta:
scp IMDB_gelistirilmis_v2_jetson.py nvidia@<kartın-ip-adresi>:~/imdb_v2/
# Kartta:
cd ~/imdb_v2
nohup python3 IMDB_gelistirilmis_v2_jetson.py > calisma.log 2>&1 &
```

İlk 5 grafik kaydedildi, ama ilk `model.fit` çağrısında program durdu:

```
Failed copying input tensor from /job:localhost/replica:0/task:0/device:CPU:0 to /job:localhost/replica:0/task:0/device:GPU:0 in order to run _EagerConst: Dst tensor is not initialized.
```

**Sebep:** 15.000 × 10.000 boyutlu eğitim verisi (`float32`, yaklaşık **600 MB**) tek parça halinde GPU'ya kopyalanmaya çalışıldı. TX2'de CPU ve GPU aynı 8 GB RAM'i paylaşıyor. Başlangıçta kullanılabilir RAM yaklaşık 5 GB'tı, ve veri, modelin kendisi ve TensorFlow birlikte belleğe sığmadı.

Hatalı çalıştırmanın logu [`jetson_sonuclari/calisma_1_bellek_hatasi.log`](../jetson_sonuclari/calisma_1_bellek_hatasi.log) olarak saklandı.

## Adım 12 – Bellek yaması ve başarılı çalıştırma

**Çözüm:** `.py` dosyasının başına küçük bir yama eklendi:
- 100 MB'tan büyük NumPy dizileri artık `fit`, `evaluate` ve `predict` sırasında **`tf.data` ile 512'lik parçalar halinde** GPU'ya gönderiliyor.
- Model, dropout ve sonuçlar değişmiyor. Sadece verinin GPU'ya taşınma şekli değişti.
- Yama yalnızca Jetson `.py` dosyasında var. Colab için olan `.ipynb` aynen kaldı.

Script yeniden başlatıldı ve bu kez sonuna kadar çalıştı:
- 13 grafik PNG olarak kaydedildi.
- Her epoch GPU'da yaklaşık **2 saniye** sürdü.
- Sonuçlar laptopa kopyalandı ([`jetson_sonuclari/`](../jetson_sonuclari/)):
  ```powershell
  # (özetle, laptopta)
  scp -r nvidia@<kartın-ip-adresi>:~/imdb_v2/calisma.log nvidia@<kartın-ip-adresi>:~/imdb_v2/grafikler jetson_sonuclari/
  ```

## Adım 13 – Sonuçlar

**Dropout'suz ve dropout'lu model (20 epoch):**

| Model | En düşük doğrulama kaybı | 20. epoch doğrulama kaybı | 20. epoch doğrulama doğruluğu |
|---|---|---|---|
| Dropout'suz | 0,2717 (4. epoch) | 0,7020 | 0,8672 |
| **Dropout(0.5)** | 0,2761 (6. epoch) | **0,5521** | **0,8857** |

![Dropout karşılaştırması](../jetson_sonuclari/grafikler/09.png)

- Dropout aşırı öğrenmeyi **azalttı ve geciktirdi**. En iyi nokta 4. epoch'tan 6. epoch'a kaydı ve 20. epoch'taki doğrulama kaybı 0,70'ten 0,55'e düştü.
- Aşırı öğrenmeyi tamamen engellemedi. En iyi noktadaki başarı iki modelde neredeyse aynı.

**Son model** (dropout'lu, 6 epoch, 25.000 eğitim verisi), test verisinde:

| Accuracy | Loss | Precision | Recall | F1 |
|---|---|---|---|---|
| **0,8836** | 0,2908 | 0,8994 | 0,8637 | 0,8812 |

**Kapasite deneyi** (en düşük doğrulama kaybı):
- 4 nöron: 0,2752 (8. epoch)
- 16 nöron: 0,2775 (4. epoch)
- 512 nöron: 0,2664 (2. epoch)

Büyük model en iyi noktaya çok hızlı ulaşıyor ama hemen ardından aşırı öğrenmeye başlıyor.

**Kartın son durumu:** Eklenen her şey ya yeni sistem paketi (6 adet, hiçbiri yükseltme değil) ya da `--user` ile kullanıcı klasörüne kurulan Python paketi. İşletim sistemine ve NVIDIA sürücülerine dokunulmadı.
