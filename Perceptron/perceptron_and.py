"""
Perceptron Öğrenme Kuralı ile AND Kapısı Uygulaması
Girişler: (0,0), (0,1), (1,0), (1,1) -> Hedef: [0, 0, 0, 1]
Öğrenci Seed / Başlangıç Ayarı
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def step_activation(z: float) -> int:
    """Basamak (step) aktivasyon fonksiyonu."""
    return 1 if z > 0 else 0


def train_and_perceptron(lr: float = 0.1, max_epochs: int = 100):
    """Perceptron algoritmasıyla AND mantık kapısını eğitir."""
    X = [(0, 0), (0, 1), (1, 0), (1, 1)]
    y = [0, 0, 0, 1]

    w = [0.25, -0.45]
    b = 0.20

    for epoch in range(1, max_epochs + 1):
        dw = [0.0, 0.0]
        db = 0.0
        toplam_hata = 0

        for (x1, x2), hedef in zip(X, y):
            net = w[0] * x1 + w[1] * x2 + b
            tahmin = step_activation(net)
            hata = hedef - tahmin
            dw[0] += lr * hata * x1
            dw[1] += lr * hata * x2
            db += lr * hata
            toplam_hata += abs(hata)

        w[0] += dw[0]
        w[1] += dw[1]
        b += db

        if toplam_hata == 0:
            return w, b, epoch, X, y

    return w, b, max_epochs, X, y


def plot_decision_boundary(w, b, X, y, out_path: str) -> None:
    """AND kapısı veri noktalarını ve öğrenilen karar sınırını çizer."""
    plt.figure(figsize=(6, 5))
    for (x1, x2), t in zip(X, y):
        renk = "#16a34a" if t == 1 else "#dc2626"
        isaret = "o" if t == 1 else "x"
        etiket = f"Sınıf {t}" if (x1, x2) in [(0, 0), (1, 1)] else None
        plt.scatter(x1, x2, c=renk, marker=isaret, s=130, linewidths=2.5, label=etiket)

    x_vals = np.linspace(-0.3, 1.3, 100)
    if abs(w[1]) > 1e-8:
        y_vals = -(w[0] * x_vals + b) / w[1]
        plt.plot(x_vals, y_vals, "b--", linewidth=2, label="Karar Sınırı")

    plt.xlim(-0.3, 1.3)
    plt.ylim(-0.3, 1.3)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Perceptron – AND Kapısı Karar Sınırı")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    w, b, epoch, X, y = train_and_perceptron()
    print(f"Eğitim {epoch}. epoch sonunda yakınsadı.")
    print(f"Öğrenilen ağırlıklar: w1={w[0]:.4f}, w2={w[1]:.4f}, bias={b:.4f}\n")
    print("Doğrulama Çıktıları:")
    for (x1, x2), t in zip(X, y):
        tahmin = step_activation(w[0] * x1 + w[1] * x2 + b)
        print(f"  Giriş: ({x1}, {x2}) | Gerçek: {t} | Tahmin: {tahmin}")

    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perceptron_and_sinir.png")
    plot_decision_boundary(w, b, X, y, out_png)
