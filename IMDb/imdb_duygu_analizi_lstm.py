"""
IMDb Film Yorumları ile Duygu Analizi (LSTM ve Parametre Deneyleri)
Veri Seti: IMDb 50.000 Film Yorumu (positive / negative)
Öğrenci Seed: 26
"""

import os
import re
import json
import random
import platform
import warnings
from collections import Counter

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 26
KELIME_SAYISI = 10000
DIZI_UZUNLUGU = 200
GOMME_BOYUTU = 64
BATCH_SIZE = 128
MAX_EPOCH = 8
PATIENCE = 2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GRAPH_DIR = os.path.join(BASE_DIR, "grafikler")
OUT_DIR = os.path.join(BASE_DIR, "sonuclar")

os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def set_seeds(seed: int = SEED) -> None:
    """Tekrarlanabilirlik için rastgelelik çekirdeklerini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def load_imdb_dataframe() -> pd.DataFrame:
    """
    Yerelde 'IMDB Dataset.csv' varsa onu okur; yoksa Keras'ın resmi
    50.000 örneklik IMDb veri setinden yorum metinlerini geri oluşturur.
    """
    csv_path = os.path.join(BASE_DIR, "IMDB Dataset.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    (x_tr, y_tr), (x_te, y_te) = keras.datasets.imdb.load_data()
    word_index = keras.datasets.imdb.get_word_index()
    reverse_word_index = {idx + 3: word for word, idx in word_index.items()}
    reverse_word_index[0] = ""
    reverse_word_index[1] = ""
    reverse_word_index[2] = ""

    all_seqs = np.concatenate([x_tr, x_te])
    all_labels = np.concatenate([y_tr, y_te])

    reviews = [
        " ".join(reverse_word_index.get(i, "") for i in seq).strip()
        for seq in all_seqs
    ]
    sentiments = ["positive" if int(lbl) == 1 else "negative" for lbl in all_labels]
    return pd.DataFrame({"review": reviews, "sentiment": sentiments})


def metni_temizle(metin: str) -> str:
    """HTML etiketlerini, noktalama işaretlerini ve fazla boşlukları temizler."""
    metin = re.sub(r"<.*?>", " ", str(metin))
    metin = metin.lower()
    metin = re.sub(r"[^a-z' ]", " ", metin)
    metin = re.sub(r"\s+", " ", metin).strip()
    return metin


def build_lstm_model(lstm_birim: int = 64, dropout_orani: float = 0.5, bidirectional: bool = False) -> keras.Model:
    """Verilen hiperparametrelere göre LSTM duygu analizi modeli kurar."""
    keras.backend.clear_session()
    set_seeds(SEED)

    rnn_layer = layers.LSTM(lstm_birim)
    if bidirectional:
        rnn_layer = layers.Bidirectional(rnn_layer)

    model = keras.Sequential(
        [
            layers.Input(shape=(DIZI_UZUNLUGU,)),
            layers.Embedding(input_dim=KELIME_SAYISI, output_dim=GOMME_BOYUTU, mask_zero=True),
            rnn_layer,
            layers.Dropout(dropout_orani),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        loss="binary_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        metrics=["accuracy"],
    )
    return model


def run_experiment(
    deney_adi: str,
    X_tr,
    y_tr,
    X_te,
    y_te,
    lstm_birim: int = 64,
    dropout_orani: float = 0.5,
    bidirectional: bool = False,
) -> dict:
    """Bir LSTM konfigürasyonunu eğitir, test eder ve metriklerini döndürür."""
    print(f"Eğitiliyor: {deney_adi} (LSTM={lstm_birim}, Dropout={dropout_orani}, BiDir={bidirectional})", flush=True)
    model = build_lstm_model(lstm_birim=lstm_birim, dropout_orani=dropout_orani, bidirectional=bidirectional)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True
    )
    history = model.fit(
        X_tr,
        y_tr,
        epochs=MAX_EPOCH,
        batch_size=BATCH_SIZE,
        validation_split=0.20,
        callbacks=[early_stop],
        verbose=2,
    )

    probs = model.predict(X_te, batch_size=256, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    report = classification_report(y_te, preds, target_names=["negative", "positive"], output_dict=True)
    cm = confusion_matrix(y_te, preds)
    fpr, tpr, _ = roc_curve(y_te, probs)
    roc_auc = float(auc(fpr, tpr))

    return {
        "deney": deney_adi,
        "lstm_birim": lstm_birim,
        "dropout": dropout_orani,
        "bidirectional": bidirectional,
        "parametre_sayisi": int(model.count_params()),
        "calisan_epoch": len(history.history["loss"]),
        "en_iyi_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "en_iyi_val_loss": round(float(min(history.history["val_loss"])), 4),
        "test_accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "test_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "test_auc": round(roc_auc, 4),
        "gecmis": {k: [round(float(x), 4) for x in v] for k, v in history.history.items()},
        "karisiklik": cm.tolist(),
        "report": report,
        "probs": probs,
        "preds": preds,
        "model": model,
    }


def main() -> None:
    set_seeds(SEED)
    sns.set_style("whitegrid")

    veri = load_imdb_dataframe()
    ham_boyut = len(veri)
    tekrar_sayisi = int(veri.duplicated(subset="review").sum())
    veri = veri.drop_duplicates(subset="review").reset_index(drop=True)

    veri["kelime_sayisi"] = veri["review"].apply(lambda t: len(str(t).split()))
    veri["temiz_yorum"] = veri["review"].apply(metni_temizle)
    veri["etiket"] = veri["sentiment"].map({"negative": 0, "positive": 1})

    # EDA Grafikleri
    plt.figure(figsize=(6, 4))
    sns.countplot(x="sentiment", data=veri, palette=["#ef4444", "#22c55e"])
    plt.title("Sınıf Dağılımı (Tekrarlar Temizlendikten Sonra)")
    plt.xlabel("Duygu")
    plt.ylabel("Yorum Sayısı")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "1_sinif_dagilimi.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(9, 4))
    sns.histplot(veri["kelime_sayisi"], bins=80, color="#2563eb")
    medyan_kelime = float(veri["kelime_sayisi"].median())
    plt.axvline(medyan_kelime, color="red", linestyle="--", label=f"Medyan = {medyan_kelime:.0f}")
    plt.title("Yorumların Kelime Sayısı Dağılımı")
    plt.xlabel("Kelime Sayısı")
    plt.ylabel("Yorum Sayısı")
    plt.xlim(0, 1000)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "2_kelime_sayisi_dagilimi.png"), dpi=160)
    plt.close()

    # Eğitim / Test Ayrımı (%80 / %20)
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        veri["temiz_yorum"].values,
        veri["etiket"].values,
        test_size=0.20,
        random_state=SEED,
        stratify=veri["etiket"].values,
    )

    # TextVectorization (Sadece eğitim verisi ile adapt)
    vektorlestirici = layers.TextVectorization(
        max_tokens=KELIME_SAYISI,
        output_mode="int",
        output_sequence_length=DIZI_UZUNLUGU,
    )
    vektorlestirici.adapt(tf.data.Dataset.from_tensor_slices(X_egitim).batch(512))
    sozluk = [str(w) for w in vektorlestirici.get_vocabulary()]

    X_egitim_sayi = np.vstack([vektorlestirici(b).numpy() for b in np.array_split(X_egitim, 32)])
    X_test_sayi = np.vstack([vektorlestirici(b).numpy() for b in np.array_split(X_test, 16)])

    # Kontrollü Deneyler
    deney_ayarları = [
        ("Baseline (LSTM-64, Dropout 0.5)", dict(lstm_birim=64, dropout_orani=0.5, bidirectional=False)),
        ("Deney 1 (LSTM-64, Dropout 0.2)", dict(lstm_birim=64, dropout_orani=0.2, bidirectional=False)),
        ("Deney 2 (LSTM-128, Dropout 0.5)", dict(lstm_birim=128, dropout_orani=0.5, bidirectional=False)),
        ("Deney 3 (BiLSTM-64, Dropout 0.5)", dict(lstm_birim=64, dropout_orani=0.5, bidirectional=True)),
    ]

    tum_deneyler = [
        run_experiment(ad, X_egitim_sayi, y_egitim, X_test_sayi, y_test, **cfg)
        for ad, cfg in deney_ayarları
    ]
    baseline = tum_deneyler[0]
    base_model = baseline["model"]
    base_probs = baseline["probs"]
    base_cm = np.array(baseline["karisiklik"])

    # Baseline Eğitim Eğrileri
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(baseline["gecmis"]["loss"], marker="o", label="Eğitim")
    axes[0].plot(baseline["gecmis"]["val_loss"], marker="o", label="Doğrulama")
    axes[0].set_title("Baseline – Kayıp (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(baseline["gecmis"]["accuracy"], marker="o", label="Eğitim")
    axes[1].plot(baseline["gecmis"]["val_accuracy"], marker="o", label="Doğrulama")
    axes[1].set_title("Baseline – Doğruluk (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "3_baseline_egitim_grafigi.png"), dpi=160)
    plt.close()

    # Baseline Karışıklık Matrisi
    plt.figure(figsize=(5.2, 4.4))
    sns.heatmap(
        base_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["negative", "positive"],
        yticklabels=["negative", "positive"],
    )
    plt.title("Baseline – Karışıklık Matrisi")
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "4_baseline_karisiklik_matrisi.png"), dpi=160)
    plt.close()

    # Deney Doğrulama Eğrileri
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for d in tum_deneyler:
        ep = range(1, len(d["gecmis"]["val_loss"]) + 1)
        axes[0].plot(ep, d["gecmis"]["val_loss"], marker="o", label=d["deney"])
        axes[1].plot(ep, d["gecmis"]["val_accuracy"], marker="o", label=d["deney"])
    axes[0].set_title("Deneyler – Doğrulama Kaybı (val_loss)")
    axes[1].set_title("Deneyler – Doğrulama Doğruluğu (val_accuracy)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "5_deney_egrileri.png"), dpi=160)
    plt.close()

    # Test Doğruluğu ve AUC Çubuk Grafiği
    karsilastirma_df = pd.DataFrame(
        [
            {
                "Deney": d["deney"],
                "LSTM Birim": d["lstm_birim"],
                "Dropout": d["dropout"],
                "Bidirectional": d["bidirectional"],
                "Parametre": d["parametre_sayisi"],
                "Çalışan Epoch": d["calisan_epoch"],
                "En İyi Epoch": d["en_iyi_epoch"],
                "En İyi val_loss": d["en_iyi_val_loss"],
                "Test Accuracy": d["test_accuracy"],
                "Test F1": d["test_f1"],
                "ROC-AUC": d["test_auc"],
            }
            for d in tum_deneyler
        ]
    )
    karsilastirma_df.to_csv(os.path.join(OUT_DIR, "deney_tablosu.csv"), index=False, encoding="utf-8-sig")

    plt.figure(figsize=(10, 4.6))
    x = np.arange(len(tum_deneyler))
    w = 0.35
    b1 = plt.bar(x - w / 2, karsilastirma_df["Test Accuracy"], w, label="Test Accuracy", color="#2563eb")
    b2 = plt.bar(x + w / 2, karsilastirma_df["ROC-AUC"], w, label="ROC-AUC", color="#0d9488")
    plt.bar_label(b1, fmt="%.4f", fontsize=8.5)
    plt.bar_label(b2, fmt="%.4f", fontsize=8.5)
    plt.xticks(x, [d["deney"] for d in tum_deneyler], rotation=12, ha="right")
    plt.ylim(0.75, 1.0)
    plt.title("Deneylere Göre Test Accuracy ve ROC-AUC Karşılaştırması")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "6_test_dogrulugu.png"), dpi=160)
    plt.close()

    # Ek Analiz 1: Zipf Kelime Sıklığı
    sayac = Counter()
    for y_metin in X_egitim:
        sayac.update(y_metin.split())
    siklik = np.array(sorted(sayac.values(), reverse=True))
    toplam_kullanim = int(siklik.sum())
    kapsama_10k = float(siklik[:KELIME_SAYISI].sum() / toplam_kullanim)
    en_sik_20 = sayac.most_common(20)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].barh([k for k, _ in en_sik_20][::-1], [s for _, s in en_sik_20][::-1], color="#3b82f6")
    axes[0].set_title("En Sık Geçen 20 Kelime")
    axes[0].set_xlabel("Geçme Sayısı")

    siralar = np.arange(1, len(siklik) + 1)
    axes[1].loglog(siralar, siklik)
    axes[1].axvline(KELIME_SAYISI, color="red", linestyle="--", label=f"Sözlük Sınırı ({KELIME_SAYISI})")
    axes[1].set_title("Zipf Dağılımı (Log-Log)")
    axes[1].set_xlabel("Sıklık Sırası (Rank)")
    axes[1].set_ylabel("Frekans")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "7_zipf_kelime_sikligi.png"), dpi=160)
    plt.close()

    # Ek Analiz 2: Tahmin Olasılıkları Histogramı
    plt.figure(figsize=(9.5, 4.2))
    plt.hist(base_probs[y_test == 0], bins=45, alpha=0.65, color="#ef4444", label="Gerçekte Olumsuz (0)")
    plt.hist(base_probs[y_test == 1], bins=45, alpha=0.65, color="#22c55e", label="Gerçekte Olumlu (1)")
    plt.axvline(0.5, color="black", linestyle="--", label="Eşik = 0.5")
    plt.title("Baseline Model – Test Tahmin Olasılıkları Dağılımı")
    plt.xlabel("Olumlu Olma Olasılığı")
    plt.ylabel("Yorum Sayısı")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "8_olasilik_histogrami.png"), dpi=160)
    plt.close()

    emin_orani = float(((base_probs < 0.1) | (base_probs > 0.9)).mean())
    kararsiz_orani = float(((base_probs > 0.4) & (base_probs < 0.6)).mean())

    # Ek Analiz 3: ROC Eğrisi ve Eşik Analizi
    fpr, tpr, _ = roc_curve(y_test, base_probs)
    roc_auc_val = float(auc(fpr, tpr))
    esikler = np.linspace(0.05, 0.95, 91)
    esik_prec = [precision_score(y_test, (base_probs > e).astype(int), zero_division=0) for e in esikler]
    esik_rec = [recall_score(y_test, (base_probs > e).astype(int)) for e in esikler]
    esik_acc = [accuracy_score(y_test, (base_probs > e).astype(int)) for e in esikler]
    en_iyi_esik = float(esikler[int(np.argmax(esik_acc))])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(fpr, tpr, label=f"Baseline LSTM (AUC = {roc_auc_val:.4f})", linewidth=2)
    axes[0].plot([0, 1], [0, 1], "k--", label="Rastgele (AUC = 0.50)")
    axes[0].set_title("ROC Eğrisi")
    axes[0].set_xlabel("Yanlış Pozitif Oranı (FPR)")
    axes[0].set_ylabel("Doğru Pozitif Oranı (TPR)")
    axes[0].legend()

    axes[1].plot(esikler, esik_prec, label="Precision")
    axes[1].plot(esikler, esik_rec, label="Recall")
    axes[1].plot(esikler, esik_acc, label="Accuracy")
    axes[1].axvline(0.5, color="black", linestyle="--", label="Varsayılan Eşik (0.5)")
    axes[1].set_title("Karar Eşiğine Göre Metrik Değişimi")
    axes[1].set_xlabel("Eşik Değeri")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "9_roc_esik_analizi.png"), dpi=160)
    plt.close()

    # Ek Analiz 4: Tekil Kelime Duygu Skorları
    tek_kelime = np.zeros((len(sozluk) - 2, DIZI_UZUNLUGU), dtype="int64")
    tek_kelime[:, 0] = np.arange(2, len(sozluk))
    kelime_skor = base_model.predict(tek_kelime, batch_size=512, verbose=0).ravel()
    kelime_arr = np.array(sozluk[2:])
    sira = np.argsort(kelime_skor)
    en_olumsuz = [(str(k), round(float(s), 4)) for k, s in zip(kelime_arr[sira[:15]], kelime_skor[sira[:15]])]
    en_olumlu = [(str(k), round(float(s), 4)) for k, s in zip(kelime_arr[sira[-15:]][::-1], kelime_skor[sira[-15:]][::-1])]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].barh([k for k, _ in en_olumsuz][::-1], [s for _, s in en_olumsuz][::-1], color="#dc2626")
    axes[0].set_title("En Olumsuz 15 Kelime")
    axes[0].set_xlabel("Olumlu Olasılığı")
    axes[0].set_xlim(0, 1)

    axes[1].barh([k for k, _ in en_olumlu][::-1], [s for _, s in en_olumlu][::-1], color="#16a34a")
    axes[1].set_title("En Olumlu 15 Kelime")
    axes[1].set_xlabel("Olumlu Olasılığı")
    axes[1].set_xlim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "10_kelime_duygu_skorlari.png"), dpi=160)
    plt.close()

    # Ek Analiz 5: Örnek Cümle Testleri
    ornek_cumleler = [
        "This movie was fantastic, I loved the acting and the story",
        "Terrible film, boring plot and a complete waste of time",
        "The film was not good at all",
        "Not bad at all, I actually enjoyed the performances",
    ]
    cumle_sonuclari = []
    for cumle in ornek_cumleler:
        temiz = metni_temizle(cumle)
        vec = vektorlestirici([temiz]).numpy()
        p_val = float(base_model.predict(vec, verbose=0)[0, 0])
        cumle_sonuclari.append(
            {
                "cumle": cumle,
                "olasilik": round(p_val, 4),
                "tahmin": "positive" if p_val >= 0.5 else "negative",
            }
        )

    # JSON Çıktılarını Kaydet
    deney_json = []
    for d in tum_deneyler:
        kayit = {k: v for k, v in d.items() if k not in ("probs", "preds", "model")}
        deney_json.append(kayit)

    ozet = {
        "seed": SEED,
        "ortam": {"tensorflow": tf.__version__, "python": platform.python_version()},
        "veri": {
            "ham_satir": int(ham_boyut),
            "silinen_tekrar": int(tekrar_sayisi),
            "kalan_satir": int(len(veri)),
            "sinif_dagilimi": {k: int(v) for k, v in veri["sentiment"].value_counts().items()},
            "kelime_sayisi_ozet": {k: round(float(v), 2) for k, v in veri["kelime_sayisi"].describe().items()},
            "egitim_ornek": int(len(X_egitim)),
            "test_ornek": int(len(X_test)),
        },
        "hiperparametreler": {
            "KELIME_SAYISI": KELIME_SAYISI,
            "DIZI_UZUNLUGU": DIZI_UZUNLUGU,
            "GOMME_BOYUTU": GOMME_BOYUTU,
            "batch_size": BATCH_SIZE,
            "max_epoch": MAX_EPOCH,
            "patience": PATIENCE,
        },
        "deneyler": deney_json,
        "ek_analiz": {
            "zipf": {
                "farkli_kelime": len(sayac),
                "toplam_kullanim": toplam_kullanim,
                "kapsama_10k": round(kapsama_10k, 4),
                "en_sik_20": [[k, int(s)] for k, s in en_sik_20],
            },
            "olasilik": {
                "emin_orani": round(emin_orani, 4),
                "kararsiz_orani": round(kararsiz_orani, 4),
            },
            "roc": {
                "auc": round(roc_auc_val, 4),
                "en_iyi_esik": round(en_iyi_esik, 2),
                "en_iyi_esik_accuracy": round(float(max(esik_acc)), 4),
            },
            "kelimeler": {"en_olumsuz": en_olumsuz, "en_olumlu": en_olumlu},
            "cumleler": cumle_sonuclari,
        },
    }

    with open(os.path.join(OUT_DIR, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)

    print("\n=== DENEY KARŞILAŞTIRMA TABLOSU ===")
    print(karsilastirma_df.to_string(index=False))
    print("\n=== ÖRNEK CÜMLE TAHMİNLERİ ===")
    for c in cumle_sonuclari:
        print(f"{c['olasilik']:.4f} ({c['tahmin']}) -> {c['cumle']}")


if __name__ == "__main__":
    main()
