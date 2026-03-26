# Subclinical Inflammation Wave AI

Bu proje, alt klinik (belirti vermeyen) enflamasyon dalgalarını analiz ederek bu dalgaların klinik bir semptoma dönüşme olasılığını tahmin eden bir yapay zeka prototipidir.

> **Önemli Not:** Bu bir tıbbi tanı aracı değildir. Sadece dalga analizi ve olasılık tahmini üzerine bir çalışmadır.

## Proje Amacı
Enflamasyon bazen dalgalar halinde ilerler. Bu AI modeli, dalganın mevcut durumunu (fazını) ve frekans bileşenlerini analiz ederek şu uyarıyı yapmayı hedefler:
**“Bu dalga klinik belirtiye dönüşebilir.”**

## Kullanılan Teknikler
- **Wavelet Analysis (Dalgacık Analizi):** Zaman-frekans düzleminde enflamasyon dalgalarının karakteristiğini belirlemek için `PyWavelets` kullanılmıştır.
- **Phase Detection (Faz Tespiti):** Hilbert dönüşümü kullanılarak dalganın yükseliş veya düşüş fazında olup olmadığı tespit edilir.
- **Temporal Transformer:** PyTorch ile geliştirilen Transformer mimarisi, zaman serisi verilerindeki uzun dönemli bağımlılıkları öğrenerek gelecekteki "klinik sıçramaları" tahmin eder.

## Proje Yapısı
- `src/preprocessing/`: Wavelet ve Faz analizi modülleri.
- `src/models/`: Temporal Transformer model mimarisi.
- `src/utils/`: Veri simülasyonu ve yardımcı araçlar.
- `main.py`: Örnek bir veri üzerinde analiz ve tahmin yürüten ana dosya.

## Kurulum
1. Bağımlılıkları yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
2. Modeli eğitin (Sentetik veri üretilir ve eğitilir):
   ```bash
   python src/train.py
   ```
3. Analizi çalıştırın:
   ```bash
   python main.py
   ```

## Örnek Çıktı
```text
------------------------------
Subclinical Inflammation Wave Analysis
------------------------------
Phase Status: Rising Phase
Clinical Progression Probability: 72.45%

AI WARNING: "Bu dalga klinik belirtiye dönüşebilir."
------------------------------
```

---
*Junior AI Engineer Portfolio Project*
