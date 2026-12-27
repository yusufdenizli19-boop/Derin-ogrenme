# Perceptron ile AND Kapısı Uygulaması

Bu çalışma, tek katmanlı Perceptron algoritmasının doğrusal olarak ayrılabilen **AND** mantık kapısını öğrenmesini ve karar sınırını görselleştirmesini içerir.

## Çalıştırma

```bash
python perceptron_and.py
```

## Çıktılar

- Eğitim `12. epoch` sonunda sıfır hata ile yakınsamıştır (`w1 = 0.1500`, `w2 = 0.1500`, `bias = -0.2000`).
- Doğrulama: `(0,0) -> 0`, `(0,1) -> 0`, `(1,0) -> 0`, `(1,1) -> 1`.

![Perceptron AND Karar Sınırı](perceptron_and_sinir.png)
