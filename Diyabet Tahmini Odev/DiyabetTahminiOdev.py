import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, f1_score, roc_auc_score,
    precision_score, recall_score
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def generate_synthetic_diabetes(n_samples=5000, seed=42):
    rng = np.random.default_rng(seed)

    pregnancies = rng.integers(0, 12, size=n_samples)
    glucose = np.clip(rng.normal(122, 32, size=n_samples), 60, 220)
    blood_pressure = np.clip(rng.normal(72, 13, size=n_samples), 40, 120)
    skin_thickness = np.clip(rng.normal(24, 10, size=n_samples), 5, 60)
    insulin = np.clip(rng.exponential(95, size=n_samples) + 15, 15, 450)
    bmi = np.clip(rng.normal(31.5, 7.2, size=n_samples), 16, 55)
    age = rng.integers(20, 75, size=n_samples)

    smoking_status = rng.choice(["Never", "Former", "Current"], size=n_samples, p=[0.5, 0.3, 0.2])
    physical_activity = rng.choice(["Low", "Medium", "High"], size=n_samples, p=[0.35, 0.45, 0.20])

    cat_effect = np.zeros(n_samples)
    cat_effect += np.where(smoking_status == "Current", 0.35, np.where(smoking_status == "Former", 0.15, 0.0))
    cat_effect += np.where(physical_activity == "Low", 0.45, np.where(physical_activity == "High", -0.40, 0.0))

    logits = (
        -7.5
        + 0.032 * glucose
        + 0.055 * bmi
        + 0.025 * age
        + 0.05 * pregnancies
        + 0.003 * insulin
        + cat_effect
        + rng.normal(0, 0.6, size=n_samples)
    )
    probs = 1 / (1 + np.exp(-logits))
    outcome = (rng.random(n_samples) < probs).astype(int)

    return pd.DataFrame({
        "Pregnancies": pregnancies,
        "Glucose": np.round(glucose, 1),
        "BloodPressure": np.round(blood_pressure, 1),
        "SkinThickness": np.round(skin_thickness, 1),
        "Insulin": np.round(insulin, 1),
        "BMI": np.round(bmi, 1),
        "Age": age,
        "SmokingStatus": smoking_status,
        "PhysicalActivity": physical_activity,
        "Outcome": outcome
    })


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)

    return {
        "CM": cm,
        "F1": f1,
        "AUC": auc,
        "Precision": precision,
        "Specificity": specificity,
        "Recall": recall
    }


def prepare_features(df_raw, df_encoded="drop_first"):
    X_df = df_raw.drop(columns=["Outcome"]).copy()
    y = df_raw["Outcome"].values

    if df_encoded == "drop_first":
        X = pd.get_dummies(X_df, drop_first=True).astype(np.float32).values
    elif df_encoded is False:
        for col in X_df.select_dtypes(include=["object", "category"]).columns:
            X_df[col] = X_df[col].astype("category").cat.codes
        X = X_df.astype(np.float32).values
    else:
        raise ValueError("Geçersiz df_encoded seçeneği.")

    return X, y


def build_dnn_model(input_dim, activation="sigmoid", loss="binary_crossentropy", lr=1e-3):
    tf.keras.backend.clear_session()
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    target_size = 1 if activation == "sigmoid" else 2
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(target_size, activation=activation)
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=["accuracy"]
    )
    return model


def fit_and_predict(X_tr, y_tr, X_te, activation="sigmoid", loss="binary_crossentropy", epochs=25, batch_size=64):
    if activation == "sigmoid":
        y_tr_target = y_tr.astype(np.float32)
    else:
        y_tr_target = keras.utils.to_categorical(y_tr, num_classes=2).astype(np.float32)

    model = build_dnn_model(X_tr.shape[1], activation=activation, loss=loss)
    model.fit(X_tr, y_tr_target, epochs=epochs, batch_size=batch_size, verbose=0)
    preds = model.predict(X_te, verbose=0)
    return preds.ravel() if activation == "sigmoid" else preds[:, 1]


def run_experiment(name, df_raw, df_encoded="drop_first", split_mode="split_0.2",
                   use_scaler=True, activation="sigmoid", loss="binary_crossentropy"):
    X, y = prepare_features(df_raw, df_encoded=df_encoded)

    if split_mode == "split_0.2":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=y
        )
        if use_scaler:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        y_prob = fit_and_predict(X_train, y_train, X_test, activation=activation, loss=loss)
        metrics = compute_metrics(y_test, y_prob)

    elif split_mode == "kfold_5":
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        y_true_all, y_prob_all = [], []

        for tr_idx, va_idx in skf.split(X, y):
            X_tr, X_va = X[tr_idx], X[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]

            if use_scaler:
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_va = scaler.transform(X_va)

            prob_fold = fit_and_predict(X_tr, y_tr, X_va, activation=activation, loss=loss)
            y_true_all.append(y_va)
            y_prob_all.append(prob_fold)

        metrics = compute_metrics(np.concatenate(y_true_all), np.concatenate(y_prob_all))
    else:
        raise ValueError("Geçersiz split_mode seçeneği.")

    metrics["Config"] = name
    return metrics


def plot_results(results, out_path="dnn_diabetes_large_test.png"):
    metrics_cols = ["F1", "AUC", "Precision", "Specificity", "Recall"]
    labels = [f"M{i}: {r['Config'].split(':', 1)[-1].strip()}" for i, r in enumerate(results)]
    short_ticks = [f"M{i}" for i in range(len(results))]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1.0, 1.0], hspace=0.45, wspace=0.32)

    ax_m = fig.add_subplot(gs[0, :2])
    x = np.arange(len(results))
    width = 0.15
    palette = ["#2563EB", "#0D9488", "#D97706", "#7C3AED", "#DC2626"]

    for i, col in enumerate(metrics_cols):
        vals = [r[col] for r in results]
        bars = ax_m.bar(x + (i - 2) * width, vals, width, label=col, color=palette[i], alpha=0.92)
        for bar in bars:
            h = bar.get_height()
            ax_m.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                      ha="center", va="bottom", fontsize=7.5, rotation=90, color="#111827")

    ax_m.set_title("Diyabet Tahmini DNN Varyasyonları (N=5000, Test=1000) — Metrik Karşılaştırması", fontsize=11.5, fontweight="bold")
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax_m.set_ylim(0, 1.18)
    ax_m.set_ylabel("Skor")
    ax_m.legend(loc="upper right", fontsize=8.5, ncol=5)

    ax_sr = fig.add_subplot(gs[0, 2])
    ax_sr.bar(x - 0.17, [r["Specificity"] for r in results], 0.34, label="Specificity", color="#7C3AED", alpha=0.88)
    ax_sr.bar(x + 0.17, [r["Recall"] for r in results], 0.34, label="Recall", color="#DC2626", alpha=0.88)
    ax_sr.set_title("Specificity vs. Recall Dengesi", fontsize=12, fontweight="bold")
    ax_sr.set_xticks(x)
    ax_sr.set_xticklabels(short_ticks, fontsize=9)
    ax_sr.set_ylim(0, 1.12)
    ax_sr.set_ylabel("Oran")
    ax_sr.legend(loc="upper right", fontsize=8.5)

    cm_positions = [
        gs[1, 0], gs[1, 1], gs[1, 2],
        gs[2, 0], gs[2, 1], gs[2, 2]
    ]
    for idx, (pos, r) in enumerate(zip(cm_positions, results)):
        ax_cm = fig.add_subplot(pos)
        sns.heatmap(
            r["CM"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_cm,
            xticklabels=["Pred: 0", "Pred: 1"], yticklabels=["True: 0", "True: 1"],
            annot_kws={"size": 11, "weight": "bold"}
        )
        ax_cm.set_title(f"M{idx} Confusion Matrix (F1={r['F1']:.2f}, AUC={r['AUC']:.2f})", fontsize=9.5, fontweight="bold")

    fig.suptitle("Ödev 2: Genişletilmiş Test Seti (N=5000 / Test=1000) DNN Analizi", fontsize=14, fontweight="bold", y=0.98)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    df = generate_synthetic_diabetes(n_samples=5000, seed=SEED)

    experiments = [
        ("M0: Baz (drop_first, 0.2 split, Scaler, Sigmoid, BCE)",
         dict(df_encoded="drop_first", split_mode="split_0.2", use_scaler=True, activation="sigmoid", loss="binary_crossentropy")),
        ("M1: df_encoded=False",
         dict(df_encoded=False, split_mode="split_0.2", use_scaler=True, activation="sigmoid", loss="binary_crossentropy")),
        ("M2: 5 K-Fold",
         dict(df_encoded="drop_first", split_mode="kfold_5", use_scaler=True, activation="sigmoid", loss="binary_crossentropy")),
        ("M3: No Scaler",
         dict(df_encoded="drop_first", split_mode="split_0.2", use_scaler=False, activation="sigmoid", loss="binary_crossentropy")),
        ("M4: Softmax (target_size=2)",
         dict(df_encoded="drop_first", split_mode="split_0.2", use_scaler=True, activation="softmax", loss="binary_crossentropy")),
        ("M5: Loss=MSE",
         dict(df_encoded="drop_first", split_mode="split_0.2", use_scaler=True, activation="sigmoid", loss="MSE")),
    ]

    results = [run_experiment(name, df, **cfg) for name, cfg in experiments]
    summary_df = pd.DataFrame([{k: v for k, v in r.items() if k != "CM"} for r in results])
    print(summary_df[["Config", "F1", "AUC", "Precision", "Specificity", "Recall"]].round(4).to_string(index=False))

    plot_results(results)