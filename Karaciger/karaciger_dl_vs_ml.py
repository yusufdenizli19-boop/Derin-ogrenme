"""
Karaciğer Hastalığı Teşhisi: Derin Öğrenme (MLP) ile Makine Öğrenmesi Karşılaştırması
Veri Seti: Indian Liver Patient Dataset (UCI, 583 kayıt)
Öğrenci Seed: 26
"""

import os
import json
import random
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 26
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "indian_liver_patient.csv")
GRAPH_DIR = os.path.join(BASE_DIR, "grafikler")
OUT_DIR = os.path.join(BASE_DIR, "sonuclar")

os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def set_seeds(seed: int = SEED) -> None:
    """Tekrarlanabilirlik için tüm rastgelelik çekirdeklerini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def load_and_preprocess(csv_path: str):
    """Veri setini yükler, eksik değerleri doldurur ve modellemeye hazırlar."""
    df = pd.read_csv(csv_path)
    missing_before = df.isnull().sum().to_dict()
    duplicate_count = int(df.duplicated().sum())

    # Albumin_and_Globulin_Ratio sütunundaki eksik değerleri ortalama ile doldur
    df["Albumin_and_Globulin_Ratio"] = df["Albumin_and_Globulin_Ratio"].fillna(
        df["Albumin_and_Globulin_Ratio"].mean()
    )

    # Hedef sütunu yeniden adlandır ve 0/1 ikili formata çevir (1: Hasta, 0: Hasta değil)
    df = df.rename(columns={"Dataset": "target"})
    df["target_bin"] = (df["target"] == 1).astype(int)

    eda_info = {
        "satir_sayisi": int(len(df)),
        "sutun_sayisi": int(df.shape[1] - 1),
        "tekrar_eden_satir": duplicate_count,
        "eksik_degerler_once": {k: int(v) for k, v in missing_before.items() if v > 0},
        "sinif_dagilimi": {
            "Hasta (1)": int((df["target_bin"] == 1).sum()),
            "Hasta Degil (0)": int((df["target_bin"] == 0).sum()),
        },
        "cinsiyet_dagilimi": {k: int(v) for k, v in df["Gender"].value_counts().items()},
    }
    return df, eda_info


def generate_eda_plots(df: pd.DataFrame) -> None:
    """Veri keşfi (EDA) grafiklerini oluşturur ve kaydeder."""
    sns.set_style("whitegrid")

    # 1. Sınıf ve Cinsiyet Dağılımı
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sinif_etiket = df["target_bin"].map({1: "Karaciğer Hastası (1)", 0: "Sağlıklı (0)"})
    sns.countplot(x=sinif_etiket, hue=df["Gender"], ax=axes[0], palette="Set2")
    axes[0].set_title("Teşhis ve Cinsiyet Dağılımı")
    axes[0].set_xlabel("Sınıf")
    axes[0].set_ylabel("Kişi Sayısı")

    counts = df["target_bin"].value_counts().sort_index()
    axes[1].pie(
        [counts[1], counts[0]],
        labels=[f"Hasta ({counts[1]})", f"Sağlıklı ({counts[0]})"],
        autopct="%1.1f%%",
        colors=["#ef4444", "#3b82f6"],
        startangle=90,
    )
    axes[1].set_title("Sınıf Oranları")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "1_sinif_cinsiyet_dagilimi.png"), dpi=160)
    plt.close()

    # 2. Sayısal Korelasyon Matrisi
    df_num = pd.get_dummies(df.drop(columns=["target"]), columns=["Gender"], dtype=int)
    corr = df_num.corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.4)
    plt.title("Özellikler Arası Korelasyon Matrisi")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "2_korelasyon_matrisi.png"), dpi=160)
    plt.close()

    # 3. Kutu Grafikleri (Sınıflara göre özellik dağılımı)
    num_cols = [c for c in df.columns if c not in ("Gender", "target", "target_bin")]
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for ax, col in zip(axes.flatten(), num_cols):
        sns.boxplot(x="target_bin", y=col, data=df, ax=ax, palette="pastel")
        ax.set_xticklabels(["Sağlıklı (0)", "Hasta (1)"])
        ax.set_xlabel("")
        ax.set_title(col)
    plt.suptitle("Özelliklerin Sınıflara Göre Dağılımı (Boxplot)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(os.path.join(GRAPH_DIR, "3_ozellik_kutu_grafikleri.png"), dpi=160)
    plt.close()


def build_mlp(n_features: int, seed: int = SEED) -> keras.Model:
    """Tablo verisi için sınıf ağırlıklı ikili sınıflandırma MLP modeli kurar."""
    keras.backend.clear_session()
    set_seeds(seed)
    model = keras.Sequential(
        [
            layers.Input(shape=(n_features,)),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(16, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Tahmin olasılıklarından değerlendirme metriklerini hesaplar."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(specificity),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "CM": cm.tolist(),
    }


def main() -> None:
    set_seeds(SEED)
    df, eda_info = load_and_preprocess(DATA_PATH)
    generate_eda_plots(df)

    # Özellik ve hedef matrisleri
    df_encoded = pd.get_dummies(df.drop(columns=["target"]), columns=["Gender"], drop_first=True, dtype=int)
    X = df_encoded.drop(columns=["target_bin"])
    y = df_encoded["target_bin"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    # Klasik Makine Öğrenmesi Modelleri
    ml_models = {
        "Lojistik Regresyon": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED
        ),
    }

    results = {}
    probas = {}
    predictions = {}

    for name, clf in ml_models.items():
        clf.fit(X_train_s, y_train)
        prob = clf.predict_proba(X_test_s)[:, 1]
        probas[name] = prob
        predictions[name] = (prob >= 0.5).astype(int)
        results[name] = compute_metrics(y_test, prob)

    # Random Forest Özellik Önemleri
    rf_model = ml_models["Random Forest"]
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)
    plt.figure(figsize=(9, 5))
    importances.plot(kind="barh", color="#0d9488")
    plt.title("Random Forest – Özellik Önem Dereceleri")
    plt.xlabel("Önem Skoru")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "8_rf_ozellik_onemi.png"), dpi=160)
    plt.close()

    # Derin Öğrenme (MLP)
    mlp = build_mlp(X_train_s.shape[1], seed=SEED)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=20, restore_best_weights=True
    )
    history = mlp.fit(
        X_train_s,
        y_train.values,
        validation_split=0.20,
        epochs=300,
        batch_size=16,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=0,
    )
    mlp_prob = mlp.predict(X_test_s, verbose=0).ravel()
    probas["MLP (Derin Öğrenme)"] = mlp_prob
    predictions["MLP (Derin Öğrenme)"] = (mlp_prob >= 0.5).astype(int)
    results["MLP (Derin Öğrenme)"] = compute_metrics(y_test, mlp_prob)
    mlp_epochs = len(history.history["loss"])

    # MLP Eğitim Eğrileri
    hist_df = pd.DataFrame(history.history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, metric, title in zip(
        axes, ["loss", "accuracy", "auc"], ["Kayıp (Loss)", "Doğruluk (Accuracy)", "ROC-AUC"]
    ):
        ax.plot(hist_df[metric], label="Eğitim", linewidth=2)
        ax.plot(hist_df["val_" + metric], label="Doğrulama", linewidth=2)
        ax.set_title(f"MLP – {title}")
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "4_mlp_egitim_egrileri.png"), dpi=160)
    plt.close()

    # Karışıklık Matrisleri
    fig, axes = plt.subplots(1, len(predictions), figsize=(4.5 * len(predictions), 4.2))
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["Sağlıklı", "Hasta"], cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(name, fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "5_karisiklik_matrisleri.png"), dpi=160)
    plt.close()

    # ROC Eğrileri
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, prob in probas.items():
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Rastgele Tahmin (AUC = 0.50)")
    ax.set_title("Test Kümesi ROC Eğrileri")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "6_roc_egrileri.png"), dpi=160)
    plt.close()

    # Test Sonuçları Tablosu ve Grafiği
    metric_cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC"]
    test_df = pd.DataFrame(
        {name: {m: round(vals[m], 4) for m in metric_cols} for name, vals in results.items()}
    ).T
    test_df.to_csv(os.path.join(OUT_DIR, "test_sonuclari.csv"), encoding="utf-8-sig")

    ax = test_df[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].plot(
        kind="bar", figsize=(11, 5.2), rot=10
    )
    ax.set_ylim(0, 1.08)
    ax.set_title("Test Kümesi Model Performans Karşılaştırması")
    ax.set_ylabel("Skor")
    ax.legend(loc="lower right", ncol=5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "7_model_karsilastirma.png"), dpi=160)
    plt.close()

    # 5-Katlı Stratified K-Fold Çapraz Doğrulama
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1", "ROC-AUC": "roc_auc"}
    cv_rows = []

    for name, clf in ml_models.items():
        pipe = make_pipeline(StandardScaler(), clf)
        scores = cross_validate(pipe, X, y, cv=skf, scoring=scoring)
        for fold in range(5):
            cv_rows.append(
                {"Model": name, "Fold": fold + 1, **{m: float(scores[f"test_{m}"][fold]) for m in scoring}}
            )

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        cw_vals = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
        cw = {0: float(cw_vals[0]), 1: float(cw_vals[1])}

        fold_mlp = build_mlp(X_tr_s.shape[1], seed=SEED + fold)
        fold_mlp.fit(
            X_tr_s,
            y_tr.values,
            validation_split=0.20,
            epochs=300,
            batch_size=16,
            class_weight=cw,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)],
            verbose=0,
        )
        prob = fold_mlp.predict(X_te_s, verbose=0).ravel()
        pred = (prob >= 0.5).astype(int)
        cv_rows.append(
            {
                "Model": "MLP (Derin Öğrenme)",
                "Fold": fold,
                "Accuracy": float(accuracy_score(y_te, pred)),
                "Precision": float(precision_score(y_te, pred, zero_division=0)),
                "Recall": float(recall_score(y_te, pred, zero_division=0)),
                "F1": float(f1_score(y_te, pred, zero_division=0)),
                "ROC-AUC": float(roc_auc_score(y_te, prob)),
            }
        )

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(os.path.join(OUT_DIR, "cv_sonuclari.csv"), index=False, encoding="utf-8-sig")

    cv_summary = cv_df.groupby("Model")[list(scoring.keys())].agg(["mean", "std"]).round(4)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, m in zip(axes, ["Accuracy", "F1", "ROC-AUC"]):
        sns.boxplot(data=cv_df, x="Model", y=m, ax=ax, palette="Set3")
        sns.stripplot(data=cv_df, x="Model", y=m, color="black", size=4.5, ax=ax)
        ax.set_title(f"5-Katlı Çapraz Doğrulama – {m}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "9_capraz_dogrulama.png"), dpi=160)
    plt.close()

    # JSON Özet Kaydet
    cv_dict = {}
    for model_name in cv_summary.index:
        cv_dict[model_name] = {
            metric: {
                "mean": float(cv_summary.loc[model_name, (metric, "mean")]),
                "std": float(cv_summary.loc[model_name, (metric, "std")]),
            }
            for metric in scoring
        }

    ozet = {
        "seed": SEED,
        "eda": eda_info,
        "split": {"train": int(len(X_train)), "test": int(len(X_test)), "features": list(X.columns)},
        "class_weight": class_weight,
        "mlp_durdugu_epoch": int(mlp_epochs),
        "mlp_parametre_sayisi": int(mlp.count_params()),
        "test_sonuclari": results,
        "cv_ozet": cv_dict,
    }
    with open(os.path.join(OUT_DIR, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)

    print("=== TEST KÜMESİ SONUÇLARI ===")
    print(test_df.to_string())
    print("\n=== 5-KATLI ÇAPRAZ DOĞRULAMA ORTALAMA ± STD ===")
    for model_name, metrics in cv_dict.items():
        line = f"{model_name:<22} | " + " | ".join(
            f"{m}: {v['mean']:.4f} ± {v['std']:.4f}" for m, v in metrics.items()
        )
        print(line)


if __name__ == "__main__":
    main()
