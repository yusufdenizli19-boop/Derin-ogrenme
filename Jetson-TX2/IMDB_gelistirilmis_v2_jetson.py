# -*- coding: utf-8 -*-
# IMDB_gelistirilmis_v2.ipynb dosyasının Jetson TX2 (Jupyter olmadan) için .py sürümü.
# Çalıştırma:  python3 IMDB_gelistirilmis_v2_jetson.py
# Grafikler ekrana açılmaz; bu dosyanın yanındaki "grafikler" klasörüne PNG olarak kaydedilir.

import os  # Klasör işlemleri için
import matplotlib  # Grafik kütüphanesi
matplotlib.use("Agg")  # Pencere açmadan, dosyaya çizim yapan arka uç
import matplotlib.pyplot as plt  # Grafik çizimi

GRAFIK_KLASORU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafikler")  # Grafiklerin kaydedileceği klasör
os.makedirs(GRAFIK_KLASORU, exist_ok=True)  # Klasör yoksa oluşturur
_grafik_no = [0]  # Kaydedilen grafik sayacı


def _grafikleri_kaydet(*args, **kwargs):  # plt.show() yerine çalışır: açık tüm figürleri PNG olarak kaydeder
    for num in plt.get_fignums():  # Açık her figür için
        _grafik_no[0] += 1  # Sayaç artar
        yol = os.path.join(GRAFIK_KLASORU, "%02d.png" % _grafik_no[0])  # Dosya adı: 01.png, 02.png ...
        plt.figure(num).savefig(yol, dpi=100, bbox_inches="tight")  # Figürü kaydeder
        print("[grafik kaydedildi] " + yol)  # Bilgi verir
    plt.close("all")  # Belleği boşaltmak için figürleri kapatır


plt.show = _grafikleri_kaydet  # Notebook'taki plt.show() çağrıları artık dosyaya kaydeder

import tensorflow as tf  # TensorFlow
print("TensorFlow sürümü:", tf.__version__)  # Kurulu sürümü yazdırır
for _gpu in tf.config.list_physical_devices("GPU"):  # Jetson'da GPU ile CPU aynı RAM'i paylaşır
    tf.config.experimental.set_memory_growth(_gpu, True)  # TensorFlow'un tüm RAM'i baştan ayırmasını engeller
print("GPU:", tf.config.list_physical_devices("GPU"))  # GPU görülüyor mu?

# --- Jetson bellek düzeltmesi ---
# Jetson'da CPU ve GPU aynı RAM'i paylaşır. Keras, büyük NumPy dizilerini (ör. 15.000 x 10.000) fit/evaluate/predict
# sırasında TEK SEFERDE GPU'ya kopyalamaya çalışır ve "Dst tensor is not initialized" hatası verir.
# Aşağıdaki ek, büyük dizileri otomatik olarak küçük parçalar (batch) halinde GPU'ya gönderir. Model ve sonuçlar aynıdır.
import numpy as _np
from tensorflow import keras as _keras
_BUYUK = 100 * 1024 * 1024  # 100 MB'tan büyük diziler parça parça gönderilir


def _parcali_veri(diziler, batch_size, karistir):  # Dizileri, satır numaraları üzerinden parça parça okuyan tf.data akışı
    n = len(diziler[0])
    def _al(idx):  # Seçilen satırları NumPy'dan alır (kopya sadece o parça için yapılır)
        idx = _np.sort(idx)
        return tuple(_np.asarray(d[idx], dtype="float32") for d in diziler)
    ds = tf.data.Dataset.range(n)
    if karistir:
        ds = ds.shuffle(n, reshuffle_each_iteration=True)  # fit()'in varsayılan karıştırması gibi
    ds = ds.batch(batch_size)
    def _esle(idx):
        cikti = tf.numpy_function(_al, [idx], [tf.float32] * len(diziler))
        for c, d in zip(cikti, diziler):
            c.set_shape([None] + list(d.shape[1:]))
        return tuple(cikti)
    return ds.map(_esle).prefetch(1)


def _buyuk_mu(x):
    return isinstance(x, _np.ndarray) and x.nbytes > _BUYUK


_orj_fit, _orj_evaluate, _orj_predict = _keras.Model.fit, _keras.Model.evaluate, _keras.Model.predict


def _fit(self, x=None, y=None, batch_size=None, epochs=1, verbose="auto", validation_data=None, **kw):
    bs = batch_size or 32
    if _buyuk_mu(x):
        x, y = _parcali_veri([x, _np.asarray(y)], bs, karistir=True), None
        batch_size = None
    if isinstance(validation_data, tuple) and _buyuk_mu(validation_data[0]):
        validation_data = _parcali_veri([validation_data[0], _np.asarray(validation_data[1])], bs, karistir=False)
    return _orj_fit(self, x, y, batch_size=batch_size, epochs=epochs, verbose=verbose, validation_data=validation_data, **kw)


def _evaluate(self, x=None, y=None, batch_size=None, **kw):
    if _buyuk_mu(x):
        return _orj_evaluate(self, _parcali_veri([x, _np.asarray(y)], batch_size or 32, karistir=False), **kw)
    return _orj_evaluate(self, x, y, batch_size=batch_size, **kw)


def _predict(self, x, batch_size=None, **kw):
    if _buyuk_mu(x):
        return _orj_predict(self, _parcali_veri([x], batch_size or 32, karistir=False), **kw)
    return _orj_predict(self, x, batch_size=batch_size, **kw)


_keras.Model.fit, _keras.Model.evaluate, _keras.Model.predict = _fit, _evaluate, _predict


# Classifying movie reviews: A binary classification example

# The IMDB dataset

# Sinir ağlarında ağırlıklar rastgele başlatılır; bu yüzden her çalıştırmada sonuçlar biraz değişir.Aşağıdaki satır rastgelelik tohumunu sabitleyerek ders sırasında herkesin benzer eğri ve sayıları görmesini sağlar.

# ----- [Hücre 3] -----
if hasattr(tf.keras.utils, "set_random_seed"):  # TensorFlow 2.7 ve sonrası
    tf.keras.utils.set_random_seed(42)  # Python, NumPy ve TensorFlow tohumlarını 42'ye sabitler
else:  # Daha eski TensorFlow sürümleri için aynı işi elle yapar
    import random, numpy
    random.seed(42); numpy.random.seed(42); tf.random.set_seed(42)  # Python, NumPy ve TensorFlow tohumlarını aynı anda 42'ye sabitler; sonuçlar çalıştırmalar arasında benzer olur

# IMDB film yorumları veri setini indirir/önbellekten yükler ve `(train_data, train_labels), (test_data, test_labels)` demetlerini döndürür.
#
# imdb.load_data(path="imdb.npz", num_words=None, skip_top=0, maxlen=None, seed=113, start_char=1, oov_char=2, index_from=3)`
#
# num_words`: Tutulacak en sık kullanılan kelime sayısı (`10000` verildiğinde `0`–`9999` arası indeksler kalır.
#
# path`: İndirilen veri dosyasının `~/.keras/datasets/` altındaki adı (varsayılan `"imdb.npz"'.
#
# skip_top`: En sık geçen ilk *N* kelimeyi (ör. çok yaygın bağlaçları) atlar (varsayılan `0`.
# maxlen`: İzin verilen maksimum yorum uzunluğu; daha uzun yorumlar kırpılmaz, veri setinden tamamen elenir (varsayılan `None` = hiçbiri elenmez.
#
# seed`: Verinin karıştırılması için rastgelelik tohumu (varsayılan `113'.
# start_char` / `oov_char` / `index_from`: Yorum başlangıç belirteci (`1`,
# max(iterable)`: Verilen liste/yineleyici içerisindeki en büyük değeri döndürür.

# ----- [Hücre 5] -----
from tensorflow.keras.datasets import imdb  # Keras içerisinden hazır IMDB veri seti modülünü içe aktarır
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=10000)

# ----- [Hücre 6] -----
print(train_data [0])  # İlk eğitim yorumunun kelime indekslerinden oluşan sayısal listesini gösterir .where 0 stands for negative and 1 stands for positive:

# ----- [Hücre 7] -----
print(train_labels[0])  # İlk eğitim yorumunun etiketini gösterir (0: olumsuz, 1: olumlu)

# ----- [Hücre 8] -----
print(max([max(sequence) for sequence in train_data]))  # Tüm eğitim yorumları içindeki en büyük kelime indeksini bulur (num_words=10000 olduğu için max 9999)

# 📊 Görselleştirme  Veri setine ilk bakış
# Modele geçmeden önce veriyi tanımak gerekir. Aşağıdaki üç grafik şunları gösterir:
# Sınıf dengesi: Olumlu/olumsuz yorum sayıları eşit mi? (Eşitse -accuracy- anlamlı bir ölçüttür.)
# Yorum uzunluğu: Yorumlar kaç kelimeden oluşuyor? Uzunluklar çok farklıdır; bu yüzden sabit boyutlu vektöre çevirmeye ihtiyaç duyarız.
# Sınıfa göre uzunluk:  Olumlu ve olumsuz yorumların uzunluk dağılımı birbirine benziyor mu?

# ----- [Hücre 10] -----
import matplotlib.pyplot as plt  # Grafik çizimi için Matplotlib'i içe aktarır
import numpy as np  # Sayısal işlemler için NumPy'ı içe aktarır

lengths = np.array([len(s) for s in train_data])  # Her eğitim yorumundaki kelime (belirteç) sayısını bir diziye alır
all_tokens = np.concatenate([np.asarray(s, dtype="int64") for s in train_data])  # Tüm eğitim yorumlarındaki indeksleri tek bir uzun diziye birleştirir (sonraki hücrelerde de kullanılacak)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))  # Yan yana 3 grafik alanı oluşturur

# 1) Sınıf dağılımı (eğitim ve test)
x_pos = np.arange(2)  # İki küme için x konumları (eğitim, test)
neg_sayilari = [np.sum(train_labels == 0), np.sum(test_labels == 0)]  # Olumsuz yorum sayıları
pos_sayilari = [np.sum(train_labels == 1), np.sum(test_labels == 1)]  # Olumlu yorum sayıları
ax[0].bar(x_pos - 0.2, neg_sayilari, width=0.4, label="Olumsuz (0)", color="tab:red")  # Olumsuz sütunları
ax[0].bar(x_pos + 0.2, pos_sayilari, width=0.4, label="Olumlu (1)", color="tab:green")  # Olumlu sütunları
ax[0].set_xticks(x_pos); ax[0].set_xticklabels(["Eğitim", "Test"])  # Eksen etiketleri
ax[0].set_title("Sınıf dağılımı"); ax[0].set_ylabel("Yorum sayısı"); ax[0].legend()  # Başlık, eksen adı, lejant

# 2) Yorum uzunluğu histogramı
ax[1].hist(lengths, bins=60, color="tab:blue", alpha=0.8)  # Uzunlukların histogramı
ax[1].axvline(lengths.mean(), color="k", ls="--", label=f"Ortalama = {lengths.mean():.0f}")  # Ortalama çizgisi
ax[1].axvline(np.median(lengths), color="orange", ls="--", label=f"Medyan = {np.median(lengths):.0f}")  # Medyan çizgisi
ax[1].set_title("Yorum uzunluğu dağılımı"); ax[1].set_xlabel("Kelime sayısı"); ax[1].set_ylabel("Yorum sayısı"); ax[1].legend()  # Süsleme

# 3) Sınıfa göre uzunluk
ax[2].hist(lengths[train_labels == 0], bins=60, alpha=0.6, label="Olumsuz", color="tab:red", range=(0, 1000))  # Olumsuz yorumların uzunlukları
ax[2].hist(lengths[train_labels == 1], bins=60, alpha=0.6, label="Olumlu", color="tab:green", range=(0, 1000))  # Olumlu yorumların uzunlukları
ax[2].set_title("Sınıfa göre uzunluk (0–1000 kelime)"); ax[2].set_xlabel("Kelime sayısı"); ax[2].legend()  # Süsleme
plt.tight_layout(); plt.show()  # Yerleşimi düzeltir ve grafiği gösterir

print(f"En kısa: {lengths.min()}, en uzun: {lengths.max()}, ortalama: {lengths.mean():.1f} kelime")  # Özet istatistikler
print(f"Sözlük dışı (bilinmeyen, indeks=2) kelime oranı: %{100 * np.mean(all_tokens == 2):.2f}")  # 10.000 kelime sınırının dışında kalan kelimelerin oranı

# Decoding reviews back to text

# `imdb.get_word_index(path="imdb_word_index.json")`**: Kelimeleri tamsayı indekslerine eşleyen sözlüğü döndürür.
# `path`: İndeks dosyasının önbellek adı (varsayılan `"imdb_word_index.json"`).
# `dict.items() Sözlükteki tüm (anahtar, değer) çiftlerini döndürür.
# `dict(mapping)`: Verilen `(anahtar, değer)` çiftlerinden yeni bir Python sözlüğü  oluşturur.
# `dict.get(key, default=None)`: Sözlükte `key` varsa karşılık gelen değeri, yoksa `default` değerini (`"?"`) döndürür. (`i - 3` yapılmasının sebebi `0`: dolgu, `1`: başlangıç, `2`: bilinmeyen kelime için ayrılmış olmasıdır.)
# `str.join(iterable)`: Listedeki metin parçalarını belirtilen ayırıcı (`" "`) ile birleştirir.

# ----- [Hücre 13] -----
word_index = imdb.get_word_index()  # Kelimeleri sayısal indekslere eşleyen sözlüğü (kelime -> indeks) indirir/yükler
reverse_word_index = dict( [(value, key) for (key, value) in word_index.items()])
# İndeksleri kelimelere çevirebilmek için yeni bir sözlük oluşturur
# Orijinal sözlükteki (kelime, indeks) çiftlerini (indeks, kelime) olarak tersine çevirir
decoded_review = " ".join([reverse_word_index.get(i - 3, "?") for i in train_data[0]])
# Elde edilen kelime listesini aralarına boşluk koyarak tek bir metin haline getirir
#  İlk yorumdaki her indeksi 3 kaydırarak kelimeye çevirir; özel/bilinmeyen indeksler için '?' koyar

# 📊 Görselleştirme 2 — Sayılar kelimelere nasıl karşılık geliyor? En sık kullanılan kelimeler
# İlk hücre, bir yorumun ilk 12 sayısını kelimelere çevirerek özel belirteçleri (`0`, `1`, `2`) görünür kılar. Ardından en sık geçen 20 kelime ve kelime sıklığınıdağılımı çizilir: az sayıda kelime çok sık, çok sayıda kelime ise nadiren geçer. Bu yüzden 10.000 kelimeyle sınırlamak çoğu bilgiyi korur.

# ----- [Hücre 15] -----
ozel = {0: "<dolgu>", 1: "<başlangıç>", 2: "<bilinmeyen>"}  # Ayrılmış özel indekslerin anlamları
print("İlk yorumun ilk 12 indeksi ve karşılığı:")  # Başlık
for idx in train_data[0][:12]:  # İlk yorumun ilk 12 indeksini gezer
    print(f"  {idx:>5}  ->  {ozel.get(idx, reverse_word_index.get(idx - 3, '?'))}")  # İndeksi kelimeye çevirip yazdırır

sayac = np.bincount(all_tokens, minlength=10000)  # Her indeksin eğitim verisinde kaç kez geçtiğini sayar
sira = np.argsort(sayac)[::-1]  # İndeksleri sıklığa göre büyükten küçüğe sıralar
sira = [i for i in sira if i >= 4][:20]  # Özel belirteçleri (0-3) atlayıp en sık 20 kelime indeksini seçer

fig, ax = plt.subplots(1, 2, figsize=(15, 5))  # İki grafik alanı
kelimeler = [reverse_word_index.get(i - 3, "?") for i in sira]  # Seçilen indekslerin kelime karşılıkları
ax[0].barh(kelimeler[::-1], [sayac[i] for i in sira][::-1], color="tab:blue")  # En sık 20 kelimenin yatay çubuk grafiği
ax[0].set_title("En sık geçen 20 kelime (eğitim verisi)"); ax[0].set_xlabel("Geçme sayısı")  # Başlık ve eksen

sirali_sayac = np.sort(sayac[4:])[::-1]  # Özel belirteçler hariç tüm kelime sıklıklarını büyükten küçüğe dizer
ax[1].loglog(np.arange(1, len(sirali_sayac) + 1), sirali_sayac, color="tab:purple")  # Sıra–sıklık grafiği (log-log)
ax[1].set_title("Kelime sıklığı dağılımı (Zipf benzeri)"); ax[1].set_xlabel("Kelime sırası (log)"); ax[1].set_ylabel("Geçme sayısı (log)")  # Süsleme
plt.tight_layout(); plt.show()  # Grafiği gösterir

# Preparing the data Encoding the integer sequences via multi-hot encoding
# vectorize_sequences(sequences, dimension=10000): Bu notebook içinde tanımlanan yardımcı fonksiyondur.
# `sequences`: Tamsayı listelerinden oluşan yorum koleksiyonu (`train_data` veya `test_data`).
# `dimension`: Her yorum için oluşturulacak vektörün uzunluğu/kelime dağarcığı boyutu (varsayılan `10000`).
# `np.zeros(shape, dtype=float, order="C")`: Belirtilen boyutta, içi sıfırlarla dolu bir NumPy dizisi oluşturur.
# `shape`: Dizi boyutları (`(len(sequences), dimension)` = `(25000, 10000)`).
# `dtype`: Eleman veri tipi (`"float32"` seçilerek hem bellek tasarrufu sağlanır hem Keras katmanlarıyla uyum korunur).
# `enumerate(iterable, start=0)`: Döngüde hem eleman indeksini (`i`) hem elemanın kendisini (`sequence`) döndürür.
# `np.asarray(a, dtype=None)`: Python listesi veya benzeri veriyi NumPy dizisine dönüştürür.
# `ndarray.astype(dtype)`: NumPy dizisinin veri tipini dönüştürür (`"float32"` ikili çapraz entropi kaybı için uygundur).

# ----- [Hücre 17] -----
import numpy as np  # Sayısal dizi ve matris işlemleri için NumPy kütüphanesini içe aktarır
def vectorize_sequences(sequences, dimension=10000):  # Değişken uzunluktaki yorum listelerini sabit boyutlu 0/1 vektörlerine çeviren fonksiyonu tanımlar
    results = np.zeros((len(sequences), dimension), dtype="float32")  # Tüm elemanları 0.0 olan (örnek_sayısı x 10000) boyutunda float32 matris oluşturur
    for i, sequence in enumerate(sequences):  # Her yorumu sıra numarası (i) ve içerdiği kelime indeksleri (sequence) ile gezer
        for j in sequence:  # Yorumdaki her bir kelime indeksini (j) tek tek alır
            results[i, j] = 1.  # İlgili yorumun (i. satır) o kelimeye karşılık gelen sütununu (j) 1.0 yapar (multi-hot encoding)
    return results  # Oluşturulan vektör matrisini döndürür
x_train = vectorize_sequences(train_data)  # Eğitim yorumlarını (25000, 10000) boyutlu çoklu-sıcak matrise dönüştürür
x_test = vectorize_sequences(test_data)  # Test yorumlarını (25000, 10000) boyutlu çoklu-sıcak matrise dönüştürür

# ----- [Hücre 18] -----
print(x_train[0])  # Vektörleştirilmiş ilk eğitim yorumunun 0 ve 1'lerden oluşan sayısal temsilini gösterir

# ----- [Hücre 19] -----
y_train = np.asarray(train_labels).astype("float32")  # Eğitim etiketlerini NumPy dizisine alıp sinir ağı için 32-bit float tipine çevirir
y_test = np.asarray(test_labels).astype("float32")  # Test etiketlerini NumPy dizisine alıp 32-bit float tipine çevirir

# 📊 Görselleştirme 3 — Multi-hot kodlama gözle görülebilir
# Küçük örnek:  Kodlamanın mantığını 6 boyutlu minik bir sözlükle gösterir.
# Histogram:** Bir yorumda kaç farklı kelimenin "1" olduğu.
# Isı haritası: İlk 30 yorumun ilk 300 kelime sütunu; her * siyah nokta* "bu kelime bu yorumda geçiyor" demektir.
# Isı haritası: İlk 30 yorumun ilk 300 kelime sütunu; her *siyah nokta "bu kelime bu yorumda geçiyor" demektir.
# Vektörlerin çoğu * 0'dır * (seyrek/sparse temsil).

# ----- [Hücre 21] -----
print(vectorize_sequences([[1, 3, 4], [0, 2]], dimension=6))  # Küçük örnek: 1. yorum {1,3,4} kelimelerini, 2. yorum {0,2} kelimelerini içeriyor

fig, ax = plt.subplots(1, 2, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})  # İki grafik alanı
ax[0].imshow(x_train[:30, :300], aspect="auto", cmap="Greys", interpolation="nearest")  # İlk 30 yorum x ilk 300 kelime sütununu ısı haritası olarak çizer
ax[0].set_title("Multi-hot matris (30 yorum × ilk 300 kelime)"); ax[0].set_xlabel("Kelime indeksi"); ax[0].set_ylabel("Yorum no")  # Süsleme

aktif = x_train.sum(axis=1)  # Her yorumda kaç sütunun 1 olduğunu (kaç farklı kelime geçtiğini) hesaplar
ax[1].hist(aktif, bins=50, color="tab:blue")  # Dağılımın histogramı
ax[1].axvline(aktif.mean(), color="k", ls="--", label=f"Ortalama = {aktif.mean():.0f}")  # Ortalama çizgisi
ax[1].set_title("Yorum başına farklı kelime sayısı"); ax[1].set_xlabel("1 olan sütun sayısı (en fazla 10.000)"); ax[1].legend()  # Süsleme
plt.tight_layout(); plt.show()  # Grafiği gösterir
print(f"Matrisin %{100 * x_train.mean():.2f} kadarı 1, geri kalanı 0'dır (seyrek temsil).")  # Doluluk oranı

# Building your model
# `keras.Sequential(layers=None, name=None)`: Katmanları doğrusal bir yığın (ardışık akış) halinde birleştiren model sınıfı.
# `layers`: Sırayla eklenecek Keras katmanlarının listesi.
# ` keras.Input(shape=None, batch_size=None, dtype=None, name=None)`: Modele girecek verinin şeklini bildirir.
# `shape`: Tek bir giriş örneğinin boyutu (`(10000,)` — batch boyutu hariç 10.000 özellik).
# `layers.Dense(units, activation=None, use_bias=True, ...)`**: Tam bağlı (*fully connected*) katman; # `çıktı = activation(dot(girdi, ağırlık) + bias)` işlemini uygular.
# `units`: Katmandaki nöron sayısı (`16` gizli temsiller için, `1` ikili olasılık çıkışı için).
# `activation`: Nöron çıkışına uygulanacak doğrusal olmayan fonksiyon (`"relu"` veya `"sigmoid"`).
# `model.compile(optimizer="rmsprop", loss=None, metrics=None, ...)`**: Modelin nasıl eğitileceğini yapılandırır.
# `optimizer`: Ağırlık güncelleme algoritması (`"rmsprop"`).
# `loss`: Model hatasını ölçen amaç fonksiyonu (`"binary_crossentropy"`).
# `metrics`: Eğitim/doğrulama sırasında raporlanacak değerlendirme metrikleri (`["accuracy"]`).
# `layers.Dropout(rate)`: Eğitim sırasında her adımda önceki katmanın çıktılarının `rate` oranını (`0.5` = yarısını) rastgele sıfırlar; ağın tek tek nöronları ezberlemesini zorlaştırarak aşırı öğrenmeyi (overfitting) azaltır. Test/tahmin sırasında devre dışıdır.

# ----- [Hücre 24] -----
from tensorflow import keras  # TensorFlow içerisinden yüksek seviyeli Keras API'sini içe aktarır
from tensorflow.keras import layers  # Sinir ağı katmanlarını (Dense vb.) içeren modülü içe aktarır

model = keras.Sequential([  # Katmanların sırayla birbirine bağlandığı ardışık (Sequential) bir model oluşturur
    keras.Input(shape=(10000,)),  # Modelin her örnek için 10.000 elemanlı 1B vektör alacağını tanımlayan giriş katmanı
    layers.Dense(16, activation="relu"),  # 16 nöronlu tam bağlı gizli katman; negatif değerleri sıfırlayan ReLU aktivasyonu kullanır
    layers.Dropout(0.5),  # Eğitimde bu katmanın çıktılarının yarısını rastgele sıfırlar (aşırı öğrenmeye karşı)
    layers.Dense(16, activation="relu"),  # İkinci 16 nöronlu tam bağlı gizli katman; ReLU aktivasyonu ile daha soyut özellikler öğrenir
    layers.Dropout(0.5),  # İkinci gizli katmandan sonra da çıktıların yarısını rastgele sıfırlar
    layers.Dense(1, activation="sigmoid")  # Tek nöronlu çıkış katmanı; çıktıyı [0, 1] aralığında olumlu yorum olasılığına dönüştüren Sigmoid kullanır
])  # Model katman listesini kapatır

# Compiling the model**

# ----- [Hücre 26] -----
model.compile(optimizer="rmsprop",  # Ağırlıkları gradyanlara göre güncelleyecek optimizasyon algoritması olarak RMSprop'u seçer
              loss="binary_crossentropy",  # İkili sınıflandırma (0 veya 1) olasılık çıktıları için uygun kayıp fonksiyonunu seçer
              metrics=["accuracy"])  # Eğitim ve test aşamalarında doğruluk (accuracy) oranının izlenmesini sağlar

# 📊 Görselleştirme 4 — Model mimarisi, aktivasyon ve kayıp fonksiyonları
# `model.summary()` katman başına parametre sayısını verir. İlk katman `10000×16 + 16 = 160.016` parametre ile modelin neredeyse tamamını oluşturur.
# ReLU negatif girdileri sıfırlar, pozitifleri aynen geçirir; ağa doğrusal olmayan davranış kazandırır.
# Sigmoid her sayıyı (0, 1) aralığına sıkıştırır; çıktıyı "olumlu olma olasılığı" olarak yorumlarız.
# İkili çapraz entropi: Doğru etiket 1 iken model 0'a yakın olasılık verirse ceza çok büyür; bu, modeli "emin ve yanlış" olmaktan caydırır.

# ----- [Hücre 28] -----
model.summary()  # Katmanları, çıktı şekillerini ve parametre sayılarını tablo olarak yazdırır

from matplotlib.patches import FancyBboxPatch  # Mimari şeması için yuvarlak köşeli kutu çizimi
fig, ax = plt.subplots(figsize=(20, 2.8)); ax.axis("off"); ax.set_xlim(0, 21.5); ax.set_ylim(0, 3)  # Boş bir çizim alanı hazırlar
kutular = [("Giriş", "10.000 özellik\n(multi-hot vektör)", "#d9e8fb")]  # İlk kutu: giriş katmanı
for k in model.layers:  # Modeldeki her katman için bir kutu ekler
    if isinstance(k, layers.Dropout):  # Dropout katmanının nöronu/aktivasyonu yoktur
        kutular.append((f"Dropout({k.rate})", "eğitimde yarısını\nrastgele sıfırlar", "#eeeeee"))  # Dropout kutusu
        continue  # Sonraki katmana geçer
    kutular.append((f"Dense({k.units})", f"{k.activation.__name__}\n{k.count_params():,} parametre", "#fde9c9" if k.activation.__name__ == "relu" else "#d8f0d4"))  # Başlık, aktivasyon+parametre, renk
for n, (baslik, alt, renk) in enumerate(kutular):  # Kutuları soldan sağa dizer
    x0 = 0.4 + n * 3.5  # Kutunun sol kenarı
    ax.add_patch(FancyBboxPatch((x0, 0.6), 2.7, 1.8, boxstyle="round,pad=0.05", fc=renk, ec="k"))  # Kutuyu çizer
    ax.text(x0 + 1.35, 1.85, baslik, ha="center", va="center", fontsize=12, fontweight="bold")  # Kutu başlığı
    ax.text(x0 + 1.35, 1.15, alt, ha="center", va="center", fontsize=9.5)  # Kutu alt açıklaması
    if n < len(kutular) - 1:  # Son kutudan sonra ok çizmez
        ax.annotate("", xy=(x0 + 3.45, 1.5), xytext=(x0 + 2.75, 1.5), arrowprops=dict(arrowstyle="->", lw=1.8))  # Kutular arası ok
ax.set_title("Modelin veri akışı: Giriş → 16 ReLU → Dropout → 16 ReLU → Dropout → 1 Sigmoid", fontsize=12)  # Şema başlığı
plt.show()  # Şemayı gösterir

x = np.linspace(-6, 6, 400)  # Aktivasyon grafikleri için -6..6 arası değerler
p = np.linspace(0.001, 0.999, 400)  # Kayıp grafiği için olasılık değerleri
fig, ax = plt.subplots(1, 3, figsize=(16, 4))  # Üç grafik alanı
ax[0].plot(x, np.maximum(0, x), color="tab:orange"); ax[0].set_title("ReLU: max(0, x)")  # ReLU eğrisi
ax[1].plot(x, 1 / (1 + np.exp(-x)), color="tab:green"); ax[1].axhline(0.5, color="gray", ls=":"); ax[1].set_title("Sigmoid: 1 / (1 + e^-x)")  # Sigmoid eğrisi ve 0.5 eşiği
ax[2].plot(p, -np.log(p), label="Gerçek etiket = 1 (olumlu)", color="tab:green")  # Etiket 1 iken ceza
ax[2].plot(p, -np.log(1 - p), label="Gerçek etiket = 0 (olumsuz)", color="tab:red")  # Etiket 0 iken ceza
ax[2].set_ylim(0, 5); ax[2].set_xlabel("Modelin verdiği olumlu olasılığı"); ax[2].set_ylabel("Kayıp"); ax[2].set_title("İkili çapraz entropi"); ax[2].legend()  # Süsleme
plt.tight_layout(); plt.show()  # Grafikleri gösterir

# Validating your approach

# ----- [Hücre 31] -----
x_val = x_train[:10000]  # Eğitim verisinin ilk 10.000 örneğini doğrulama (validation) özellikleri olarak ayırır
partial_x_train = x_train[10000:]  # Geri kalan 15.000 örneği kısmi eğitim özellikleri olarak ayırır
y_val = y_train[:10000]  # İlk 10.000 etiketi doğrulama etiketleri olarak ayırır
partial_y_train = y_train[10000:]  # Geri kalan 15.000 etiketi kısmi eğitim etiketleri olarak ayırır

# Training your model**
# `model.fit(x=None, y=None, batch_size=None, epochs=1, verbose="auto", validation_data=None, ...)`: Modeli veriler üzerinde eğitir ve metrik geçmişini içeren `History` nesnesi döndürür.
# `x`: Giriş eğitim verisi (`partial_x_train`).
# `y`: Hedef eğitim etiketleri (`partial_y_train`).
# `epochs`: Eğitim veri setinin baştan sona kaç kez işleneceği (`20`).
# `batch_size`: Gradyan hesaplanıp ağırlıkların güncellenmesi için tek seferde işlenen örnek sayısı (`512`).
# `validation_data`: Eğitimde kullanılmayan, her epoch sonunda performans izlemek için kullanılan `(girdi, etiket)` çifti (`(x_val, y_val)`).
# `history.history`**: Her epoch sonunda ölçülen kayıp ve metrik değerlerinin listelerini tutan  sözlük; `.keys()` bu metrik isimlerini verir.

# ----- [Hücre 33] -----
history = model.fit(partial_x_train,  # Modeli kısmi eğitim verisi (15.000 örnek) üzerinde eğitir ve geçmişi 'history' nesnesine kaydeder
                    partial_y_train,  # Kısmi eğitim verisine ait hedef etiketleri verir
                    epochs=20,  # Tüm kısmi eğitim verisinin modelden 20 tam tur (epoch) geçmesini sağlar
                    batch_size=512,  # Her ağırlık güncellemesi için 512 örnekten oluşan mini gruplar (batch) kullanır
                    validation_data=(x_val, y_val))  # Her epoch sonunda modelin görmediği doğrulama verisi üzerinde kayıp ve doğruluğu ölçer

# ----- [Hücre 34] -----
history_dict = history.history  # Eğitim sırasında kaydedilen metrik sözlüğünü history nesnesinden alır
print(history_dict.keys())  # Kaydedilen metriklerin anahtar adlarını ('accuracy', 'loss', 'val_accuracy', 'val_loss') listeler

# Plotting the training and validation loss**
# range(start, stop, step=1)`**: `start` dahil, `stop` hariç tamsayı aralığı üretir (`1`..`20`.
# `plt.plot(x, y, fmt="", label=None, ...)`: Verilen `x` ve `y` değerlerini grafikte çizer.
# `x`, `y`: Yatay ve dikey eksen veri serileri.
# `fmt`: Çizim stili ve rengi (`"bo"` = mavi (`b`) daire nokta (`o`), `"b"` = düz mavi çizgi).
# `label`: `plt.legend()` içinde görünecek seri adı.
# `plt.title(label)`**: Grafiğin başlığını belirler.
# `plt.xlabel(xlabel)` / `plt.ylabel(ylabel)`: X ve Y eksenlerinin etiket metinlerini ayarlar.
# `plt.legend()`: Grafiğe `label` değerlerinden oluşan açıklama kutusunu ekler.
# `plt.show()`: Aktif Matplotlib figürünü ekrana basar.
# `plt.clf()`  Mevcut figürün içeriğini temizler (clear figure).

# ----- [Hücre 36] -----
import matplotlib.pyplot as plt  # Grafik çizimi için Matplotlib'in pyplot arayüzünü içe aktarır
history_dict = history.history  # Eğitim geçmişindeki metrik sözlüğünü alır
loss_values = history_dict["loss"]  # Her epoch'taki eğitim kaybı (loss) değerlerini alır
val_loss_values = history_dict["val_loss"]  # Her epoch'taki doğrulama kaybı (val_loss) değerlerini alır
epochs = range(1, len(loss_values) + 1)  # X ekseni için 1'den 20'ye kadar epoch numaralarını oluşturur
plt.plot(epochs, loss_values, "bo", label="Training loss")  # Eğitim kaybını mavi noktalar ('bo') olarak çizer ve lejant etiketi atar
plt.plot(epochs, val_loss_values, "b", label="Validation loss")  # Doğrulama kaybını düz mavi çizgi ('b') olarak çizer ve lejant etiketi atar
plt.title("Training and validation loss")  # Grafiğe üst başlık ekler
plt.xlabel("Epochs")  # X ekseninin adını 'Epochs' olarak ayarlar
plt.ylabel("Loss")  # Y ekseninin adını 'Loss' olarak ayarlar
plt.legend()  # Çizgilerin anlamını gösteren açıklama kutusunu (lejant) grafiğe ekler
plt.show()  # Hazırlanan kayıp grafiğini ekranda görüntüler

# Plotting the training and validation accuracy**

# ----- [Hücre 38] -----
plt.clf()  # Yeni grafik çizmeden önce mevcut figür alanını temizler
acc = history_dict["accuracy"]  # Her epoch'taki eğitim doğruluğu (accuracy) değerlerini alır
val_acc = history_dict["val_accuracy"]  # Her epoch'taki doğrulama doğruluğu (val_accuracy) değerlerini alır
plt.plot(epochs, acc, "bo", label="Training acc")  # Eğitim doğruluğunu mavi noktalar ('bo') olarak çizer
plt.plot(epochs, val_acc, "b", label="Validation acc")  # Doğrulama doğruluğunu düz mavi çizgi ('b') olarak çizer
plt.title("Training and validation accuracy")  # Doğruluk grafiğine başlık ekler
plt.xlabel("Epochs")  # X ekseninin adını 'Epochs' olarak ayarlar
plt.ylabel("Accuracy")  # Y ekseninin adını 'Accuracy' olarak ayarlar
plt.legend()  # Grafik lejantını (açıklama kutusunu) gösterir
plt.show()  # Hazırlanan doğruluk grafiğini ekranda görüntüler

# 📊 Görselleştirme 5 — Aşırı öğrenme (overfitting) nerede başlıyor?
# - Sol grafik: Eğitim kaybı sürekli düşerken doğrulama kaybı belirli bir epoch'tan sonra yükselmeye başlar. Kesikli çizgi -en iyi epoch'u- (doğrulama kaybının en düşük olduğu nokta) gösterir; sağındaki kırmızı bölge aşırı öğrenme bölgesidir.
# Sağ grafik: Genelleme açığı = doğrulama kaybı − eğitim kaybı. Açık büyüdükçe model eğitim verisini ezberliyor demektir. Bu nedenle son modelde, doğrulama kaybının en düşük olduğu epoch (`en_iyi_epoch`) kullanılır. (Dropout'suz ilk sürümde bu değer 4'tü; dropout ekleyince değişebilir.)

# ----- [Hücre 40] -----
val_loss_arr = np.array(val_loss_values)  # Doğrulama kaybını NumPy dizisine çevirir
loss_arr = np.array(loss_values)  # Eğitim kaybını NumPy dizisine çevirir
en_iyi_epoch = int(np.argmin(val_loss_arr)) + 1  # Doğrulama kaybının en düşük olduğu epoch numarası (1'den başlar)

fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))  # İki grafik alanı
ax[0].plot(epochs, loss_arr, "bo-", label="Eğitim kaybı")  # Eğitim kaybı eğrisi
ax[0].plot(epochs, val_loss_arr, "ro-", label="Doğrulama kaybı")  # Doğrulama kaybı eğrisi
ax[0].axvline(en_iyi_epoch, color="gray", ls="--", label=f"En iyi epoch = {en_iyi_epoch}")  # En iyi epoch çizgisi
ax[0].axvspan(en_iyi_epoch, epochs[-1] + 0.5, color="red", alpha=0.08, label="Aşırı öğrenme bölgesi")  # Aşırı öğrenme bölgesini gölgeler
ax[0].set_title("Kayıp: eğitim vs doğrulama"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Kayıp"); ax[0].legend()  # Süsleme
ax[1].bar(epochs, val_loss_arr - loss_arr, color=["tab:green" if e <= en_iyi_epoch else "tab:red" for e in epochs])  # Genelleme açığı çubukları
ax[1].set_title("Genelleme açığı (doğrulama kaybı − eğitim kaybı)"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Fark")  # Süsleme
plt.tight_layout(); plt.show()  # Grafikleri gösterir
print(f"Doğrulama kaybı en düşük {en_iyi_epoch}. epoch'ta: {val_loss_arr[en_iyi_epoch - 1]:.4f}")  # Özet

# 📊 Dropout karşılaştırması — Dropout aşırı öğrenmeyi azalttı mı?
# Aynı veriyle dropout'suz (ilk sürümdeki) model 20 epoch eğitilir ve yukarıda eğitilen dropout'lu modelle karşılaştırılır.
# Beklenen: dropout'lu modelde doğrulama kaybı daha geç ve daha yavaş yükselir; eğitim ile doğrulama kaybı arasındaki açık daha küçük kalır.

# ----- [Hücre 42] -----
dropoutsuz = keras.Sequential([  # İlk sürümdeki dropout'suz modeli yeniden kurar
    keras.Input(shape=(10000,)),  # 10.000 boyutlu giriş
    layers.Dense(16, activation="relu"),  # 1. gizli katman
    layers.Dense(16, activation="relu"),  # 2. gizli katman
    layers.Dense(1, activation="sigmoid")  # Olasılık çıkışı
])
dropoutsuz.compile(optimizer="rmsprop", loss="binary_crossentropy", metrics=["accuracy"])  # Ana modelle aynı derleme ayarları
gecmis_dropoutsuz = dropoutsuz.fit(partial_x_train, partial_y_train, epochs=20, batch_size=512,
                                   validation_data=(x_val, y_val), verbose=0).history  # Sessizce eğitir, geçmişi alır

fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))  # İki grafik alanı
ax[0].plot(epochs, gecmis_dropoutsuz["val_loss"], "o-", color="tab:red", label="Dropout'suz")  # Dropout'suz doğrulama kaybı
ax[0].plot(epochs, history_dict["val_loss"], "o-", color="tab:blue", label="Dropout(0.5)")  # Dropout'lu doğrulama kaybı
ax[0].set_title("Doğrulama kaybı"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Kayıp"); ax[0].legend()  # Süsleme
ax[1].plot(epochs, np.array(gecmis_dropoutsuz["val_loss"]) - np.array(gecmis_dropoutsuz["loss"]), "o-", color="tab:red", label="Dropout'suz")  # Dropout'suz genelleme açığı
ax[1].plot(epochs, np.array(history_dict["val_loss"]) - np.array(history_dict["loss"]), "o-", color="tab:blue", label="Dropout(0.5)")  # Dropout'lu genelleme açığı
ax[1].set_title("Genelleme açığı (doğrulama kaybı − eğitim kaybı)"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Fark"); ax[1].legend()  # Süsleme
plt.tight_layout(); plt.show()  # Grafikleri gösterir
for ad, g in (("Dropout'suz", gecmis_dropoutsuz), ("Dropout(0.5)", history_dict)):  # Özet tablo
    print(f"{ad:>13} | en düşük val_loss = {min(g['val_loss']):.4f} (epoch {int(np.argmin(g['val_loss'])) + 1}) | son epoch val_loss = {g['val_loss'][-1]:.4f} | son epoch val_acc = {g['val_accuracy'][-1]:.4f}")

# Deney — Model kapasitesi sonuçları nasıl değiştirir?
# Aynı veriyle 4, 16 ve 512 nöronlu üç model eğitilir (`verbose=0` ile sessiz). Beklenen: küçük model geç ve yavaş öğrenir ama az aşırı öğrenir; büyük model eğitim verisini hızla ezberler ve doğrulama kaybı çok çabuk yükselir. (Not: 512 nöronlu model CPU'da birkaç dakika sürebilir.)

# ----- [Hücre 44] -----
def build_model(units):  # Verilen nöron sayısıyla aynı yapıda bir model kuran yardımcı fonksiyon
    m = keras.Sequential([keras.Input(shape=(10000,)),  # 10.000 boyutlu giriş
                          layers.Dense(units, activation="relu"),  # 1. gizli katman
                          layers.Dense(units, activation="relu"),  # 2. gizli katman
                          layers.Dense(1, activation="sigmoid")])  # Olasılık çıkışı
    m.compile(optimizer="rmsprop", loss="binary_crossentropy", metrics=["accuracy"])  # Ana modelle aynı derleme ayarları
    return m  # Derlenmiş modeli döndürür

kapasite_gecmisi = {}  # Her kapasite için eğitim geçmişini saklayacak sözlük
for units in (4, 16, 512):  # Karşılaştırılacak nöron sayıları
    h = build_model(units).fit(partial_x_train, partial_y_train, epochs=20, batch_size=512,
                               validation_data=(x_val, y_val), verbose=0)  # Modeli eğitir, çıktıyı bastırır
    kapasite_gecmisi[units] = h.history  # Geçmişi kaydeder

fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))  # İki grafik alanı
renkler = {4: "tab:blue", 16: "tab:orange", 512: "tab:red"}  # Her kapasite için renk
for units, g in kapasite_gecmisi.items():  # Her modelin eğrisini çizer
    ax[0].plot(epochs, g["val_loss"], "-o", ms=3, color=renkler[units], label=f"{units} nöron")  # Doğrulama kaybı
    ax[1].plot(epochs, g["loss"], "-o", ms=3, color=renkler[units], label=f"{units} nöron")  # Eğitim kaybı
ax[0].set_title("Doğrulama kaybı (düşük ve düz = iyi)"); ax[1].set_title("Eğitim kaybı (ne kadar ezberlediği)")  # Başlıklar
for a in ax: a.set_xlabel("Epoch"); a.set_ylabel("Kayıp"); a.legend()  # Ortak süsleme
plt.tight_layout(); plt.show()  # Grafikleri gösterir
for units, g in kapasite_gecmisi.items():  # Özet tablo
    print(f"{units:>4} nöron | en düşük val_loss = {min(g['val_loss']):.4f} (epoch {int(np.argmin(g['val_loss'])) + 1}) | son epoch val_acc = {g['val_accuracy'][-1]:.4f}")

# *Retraining a model from scratch**
# `model.evaluate(x=None, y=None, batch_size=None, verbose="auto", ...)`**: Modeli test verisi üzerinde değerlendirir ve `[loss, metric...]` değerlerini döndürür.
# `x`: Test girdi verisi (`x_test`).
# `y`: Test gerçek etiketleri (`y_test`).
# `batch_size`: Değerlendirme sırasındaki grup boyutu (varsayılan `32`).
# `model.predict(x, batch_size=None, verbose="auto", ...)`**: Verilen giriş örnekleri için modelin çıkış tahminlerini (`ndarray`) üretir.
# `x`: Tahmin üretilecek giriş verisi (`x_test`).
# `batch_size Tahmin sırasındaki grup boyutu (varsayılan `32'.

# ----- [Hücre 46] -----
model = keras.Sequential([  # Aşırı öğrenmeyi (overfitting) önlemek için modeli sıfırdan yeniden oluşturur
    keras.Input(shape=(10000,)),  # Her yorum için 10.000 boyutlu vektör bekleyen giriş katmanı
    layers.Dense(16, activation="relu"),  # 16 nöronlu ve ReLU aktivasyonlu ilk gizli katman
    layers.Dropout(0.5),  # Eğitimde çıktıların yarısını rastgele sıfırlar
    layers.Dense(16, activation="relu"),  # 16 nöronlu ve ReLU aktivasyonlu ikinci gizli katman
    layers.Dropout(0.5),  # Eğitimde çıktıların yarısını rastgele sıfırlar
    layers.Dense(1, activation="sigmoid")  # Olasılık (0-1 arası) üreten tek nöronlu çıkış katmanı
])  # Yeni model tanımını tamamlar
model.compile(optimizer="rmsprop",  # Optimizasyon algoritması olarak RMSprop'u ayarlar
              loss="binary_crossentropy",  # İkili sınıflandırma için ikili çapraz entropi kaybını ayarlar
              metrics=["accuracy"])  # Doğruluk metriğini izlenecek metrik olarak ekler
model.fit(x_train, y_train, epochs=en_iyi_epoch, batch_size=512)  # Doğrulama grafiğinde aşırı öğrenmenin başlamadığı en iyi epoch sayısı kadar tüm 25.000 eğitim verisiyle eğitir
results = model.evaluate(x_test, y_test)  # Eğitilen nihai modelin hiç görmediği 25.000 test örneği üzerindeki kayıp ve doğruluk skorunu hesaplar

# ----- [Hücre 47] -----
print(results)  # Test değerlendirmesinden dönen [test_loss, test_accuracy] listesini ekrana yazdırır

# ----- [Hücre 48] -----
print(model.predict(x_test))  # Test setindeki her yorum için olumlu (1) olma olasılık tahminlerini üretir

#
# Aşağıdaki hücreler, yukarıda eğitilen *son modeli (dropout'lu, en iyi epoch sayısı kadar, tüm eğitim verisi) test verisi üzerinde derinlemesine inceler.

# 📊 Görselleştirme 6 — Tahmin olasılıkları ve karışıklık matrisi
# Sol: Her test yorumu için modelin verdiği olasılık. İyi bir modelde olumsuzlar 0'a, olumlular 1'e yığılır; ortada kalanlar "kararsız" yorumlardır.
# Sağ: Karışıklık matrisi (confusion matrix): doğru/yanlış sınıflandırılan yorumları 4 kutuda gösterir (TN, FP, FN, TP).
# Precision = tahmin ettiklerimizin kaçı gerçekten olumlu;
# Recall = gerçek olumluların kaçını yakaladık;
# F1 = ikisinin dengesi.

# ----- [Hücre 51] -----
y_prob = model.predict(x_test, verbose=0).ravel()  # Test yorumlarının olumlu olma olasılıklarını düz bir diziye alır
y_pred = (y_prob > 0.5).astype("float32")  # 0.5 eşiğine göre kesin sınıf tahmini (1: olumlu, 0: olumsuz)

tn = int(np.sum((y_test == 0) & (y_pred == 0)))  # Doğru negatif: olumsuzu olumsuz bildi
fp = int(np.sum((y_test == 0) & (y_pred == 1)))  # Yanlış pozitif: olumsuzu olumlu sandı
fn = int(np.sum((y_test == 1) & (y_pred == 0)))  # Yanlış negatif: olumluyu olumsuz sandı
tp = int(np.sum((y_test == 1) & (y_pred == 1)))  # Doğru pozitif: olumluyu olumlu bildi
cm = np.array([[tn, fp], [fn, tp]])  # 2x2 karışıklık matrisi

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))  # İki grafik alanı
ax[0].hist(y_prob[y_test == 0], bins=40, alpha=0.7, color="tab:red", label="Gerçek: olumsuz (0)")  # Olumsuz yorumların olasılıkları
ax[0].hist(y_prob[y_test == 1], bins=40, alpha=0.7, color="tab:green", label="Gerçek: olumlu (1)")  # Olumlu yorumların olasılıkları
ax[0].axvline(0.5, color="k", ls="--", label="Karar eşiği 0.5")  # Karar eşiği
ax[0].set_title("Tahmin edilen olasılıkların dağılımı"); ax[0].set_xlabel("Modelin verdiği olumlu olasılığı"); ax[0].set_ylabel("Yorum sayısı"); ax[0].legend()  # Süsleme
ax[1].imshow(cm, cmap="Blues")  # Matrisi renkli kutular olarak çizer
for (i, j), v in np.ndenumerate(cm):  # Her kutuya sayıyı yazar
    ax[1].text(j, i, f"{v}", ha="center", va="center", fontsize=16, color="white" if v > cm.max() / 2 else "black")  # Sayı etiketi
ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1])  # Eksen işaretleri
ax[1].set_xticklabels(["Tahmin: olumsuz", "Tahmin: olumlu"]); ax[1].set_yticklabels(["Gerçek: olumsuz", "Gerçek: olumlu"])  # Eksen etiketleri
ax[1].set_title("Karışıklık matrisi")  # Başlık
plt.tight_layout(); plt.show()  # Grafikleri gösterir

precision = tp / (tp + fp); recall = tp / (tp + fn); f1 = 2 * precision * recall / (precision + recall)  # Ölçütleri hesaplar
print(f"Accuracy: {(tp + tn) / len(y_test):.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")  # Özet

# 📊 Görselleştirme 7 — ROC eğrisi ve eşik seçimi
# ROC eğrisi: Eşik değiştikçe doğru pozitif oranı (TPR) ile yanlış pozitif oranı (FPR) arasındaki dengeyi gösterir. Eğri sol üst köşeye ne kadar yakınsa model o kadar iyidir;
# AUC** = eğrinin altında kalan alan (0.5 = yazı-tura, 1.0 = mükemmel).
# Eşik grafiği: 0.5 "kutsal" bir sayı değildir. Eşiği yükseltmek precision'ı artırır ama recall'u düşürür; uygulamanın ihtiyacına göre seçilir.

# ----- [Hücre 53] -----
# ROC eğrisi ve AUC, scikit-learn olmadan yalnızca NumPy ile hesaplanır (Jetson'da scikit-learn kurulu değil)
sira_roc = np.argsort(-y_prob)  # Olasılıkları büyükten küçüğe sıralayan indeksler
y_sirali, p_sirali = y_test[sira_roc], y_prob[sira_roc]  # Etiketler ve olasılıklar aynı sırada
esik_son = np.r_[np.where(np.diff(p_sirali))[0], len(p_sirali) - 1]  # Her farklı eşik değerinin son konumu (eşit olasılıklar tek nokta sayılır)
tp_say = np.cumsum(y_sirali == 1)[esik_son]  # Her eşikte doğru pozitif sayısı
fp_say = np.cumsum(y_sirali == 0)[esik_son]  # Her eşikte yanlış pozitif sayısı
tpr = np.r_[0, tp_say / tp_say[-1]]  # Doğru pozitif oranı (0 noktasından başlar)
fpr = np.r_[0, fp_say / fp_say[-1]]  # Yanlış pozitif oranı (0 noktasından başlar)
roc_auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))  # Eğrinin altında kalan alan (yamuk kuralı)

esikler = np.linspace(0.05, 0.95, 91)  # Denenecek eşik değerleri
prec_l, rec_l, acc_l = [], [], []  # Her eşik için ölçütleri biriktirecek listeler
for t in esikler:  # Her eşik için ölçütleri hesaplar
    tahmin = y_prob > t  # Bu eşikte kesin tahminler
    tp_ = np.sum(tahmin & (y_test == 1)); fp_ = np.sum(tahmin & (y_test == 0)); fn_ = np.sum(~tahmin & (y_test == 1))  # TP, FP, FN sayıları
    prec_l.append(tp_ / max(tp_ + fp_, 1)); rec_l.append(tp_ / max(tp_ + fn_, 1)); acc_l.append(np.mean(tahmin == (y_test == 1)))  # Precision, recall, accuracy

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))  # İki grafik alanı
ax[0].plot(fpr, tpr, color="tab:blue", lw=2, label=f"Model (AUC = {roc_auc:.3f})")  # ROC eğrisi
ax[0].plot([0, 1], [0, 1], "k--", label="Rastgele tahmin (AUC = 0.5)")  # Rastgele tahmin çizgisi
ax[0].set_title("ROC eğrisi"); ax[0].set_xlabel("Yanlış pozitif oranı (FPR)"); ax[0].set_ylabel("Doğru pozitif oranı (TPR)"); ax[0].legend()  # Süsleme
ax[1].plot(esikler, prec_l, label="Precision"); ax[1].plot(esikler, rec_l, label="Recall"); ax[1].plot(esikler, acc_l, label="Accuracy")  # Ölçüt eğrileri
ax[1].axvline(0.5, color="gray", ls="--")  # Varsayılan eşik
ax[1].set_title("Karar eşiğine göre ölçütler"); ax[1].set_xlabel("Eşik"); ax[1].legend()  # Süsleme
plt.tight_layout(); plt.show()  # Grafikleri gösterir

# 🔬 Görselleştirme 9 — Model hangi kelimeleri olumlu / olumsuz sayıyor?
# Her kelime tek başına bir "yorum" gibi modele verilir (yalnızca o sütun 1, diğerleri 0) ve çıkış olasılığına bakılır. Böylece ağın öğrendiği kelime duyarlılıkları görünür olur.
# (Not: Bu yöntem kaba # bir yorumlamadır; yalnızca eğitimde en az 50 kez geçen kelimeler dikkate alınır.)

# ----- [Hücre 55] -----
skorlar = []  # Her kelime indeksi için modelin olumlu olasılığını biriktirir
for bas in range(0, 10000, 1000):  # 10.000 kelimeyi 1000'erli bloklarla işler (bellek tasarrufu)
    blok = np.zeros((1000, 10000), dtype="float32")  # Her satırı tek kelimelik sahte bir yorum olacak matris
    blok[np.arange(1000), np.arange(bas, bas + 1000)] = 1.  # Her satırda yalnızca bir kelime sütununu 1 yapar
    skorlar.append(model.predict(blok, verbose=0).ravel())  # Bloğun olumlu olasılıklarını alır
skorlar = np.concatenate(skorlar)  # Tüm blokları tek diziye birleştirir

gecerli = [i for i in range(4, 10000) if sayac[i] >= 50]  # Özel belirteçleri ve nadir kelimeleri eler
gecerli = np.array(gecerli)  # Diziye çevirir
sirali = gecerli[np.argsort(skorlar[gecerli])]  # Geçerli kelimeleri skora göre küçükten büyüğe sıralar
en_olumsuz, en_olumlu = sirali[:15], sirali[::-1][:15]  # En düşük ve en yüksek skorlu 15'er kelime

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))  # İki grafik alanı
ax[0].barh([reverse_word_index.get(i - 3, "?") for i in en_olumsuz][::-1], skorlar[en_olumsuz][::-1], color="tab:red")  # En olumsuz kelimeler
ax[0].set_title("Modelin en olumsuz saydığı kelimeler"); ax[0].set_xlabel("Tek başına olumlu olasılığı")  # Süsleme
ax[1].barh([reverse_word_index.get(i - 3, "?") for i in en_olumlu][::-1], skorlar[en_olumlu][::-1], color="tab:green")  # En olumlu kelimeler
ax[1].set_title("Modelin en olumlu saydığı kelimeler"); ax[1].set_xlabel("Tek başına olumlu olasılığı")  # Süsleme
plt.tight_layout(); plt.show()  # Grafikleri gösterir

# 🧪 Kendi yorumunuzu deneyin
# Aşağıdaki fonksiyon, *İngilizce** bir cümleyi modelin anlayacağı multi-hot vektöre çevirir ve olumlu olasılığını yazdırır. (Model İngilizce IMDB yorumlarıyla eğitildiği için Türkçe cümleler çalışmaz.) Kendi cümlelerinizi -ornekler- listesine ekleyerek deneyin.

# ----- [Hücre 57] -----
import re  # Metni kelimelere ayırmak için düzenli ifadeler

def metni_vektore_cevir(metin, dimension=10000):  # Bir metni (1, 10000) boyutlu multi-hot vektöre çeviren fonksiyon
    v = np.zeros((1, dimension), dtype="float32")  # Tamamı sıfır olan vektör
    for kelime in re.findall(r"[a-z']+", metin.lower()):  # Metni küçük harfe çevirip kelimelere ayırır
        idx = word_index.get(kelime)  # Kelimenin sözlükteki indeksi (yoksa None)
        if idx is not None and idx + 3 < dimension:  # Sözlükte varsa ve ilk 10.000 kelime içindeyse (+3 kaydırma unutulmamalı)
            v[0, idx + 3] = 1.  # İlgili sütunu 1 yapar
    return v  # Vektörü döndürür

ornekler = ["This movie was fantastic, I loved the acting and the story",  # Olumlu örnek
            "Terrible film, boring plot and a complete waste of time",  # Olumsuz örnek
            "The film was not good at all"]  # Olumsuzlama içeren zor örnek (bag-of-words için)
for m in ornekler:  # Her örnek için tahmin yazdırır
    print(f"Olumlu olasılığı: {model.predict(metni_vektore_cevir(m), verbose=0)[0, 0]:.3f} | {m}")  # Sonuç
