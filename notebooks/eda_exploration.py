import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Ana dizini path'e ekle (src modüllerini import edebilmek için)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.data_simulator import generate_inflammation_wave
from src.preprocessing.wave_analysis import WaveletProcessor

def plot_inflammation_analysis(seed=42):
    t, signal, is_clinical = generate_inflammation_wave(seed=seed)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # 1. Zaman Serisi Grafiği
    ax1.plot(t, signal, label='Enflamasyon Sinyali', color='blue')
    ax1.axvline(x=20, color='red', linestyle='--', label='Kritik Eşik (Gün 20)')
    ax1.set_title(f"Enflamasyon Dalga Analizi (Tohum: {seed}, Sonuç: {'Klinik' if is_clinical else 'Alt-Klinik'})")
    ax1.set_xlabel("Gün")
    ax1.set_ylabel("Enflamasyon Seviyesi")
    ax1.legend()
    ax1.grid(True)
    
    # 2. Wavelet Analizi (Sadece ilk 10 gün - Modelin baktığı yer)
    wp = WaveletProcessor()
    sub_signal = signal[:240] # İlk 10 gün (24 saat * 10)
    coeffs, freqs = wp.transform(sub_signal)
    
    im = ax2.imshow(np.abs(coeffs), extent=[0, 10, 1, 128], cmap='jet', aspect='auto')
    ax2.set_title("Wavelet Scalogram (Zaman-Frekans Karakteristiği)")
    ax2.set_xlabel("Gün")
    ax2.set_ylabel("Frekans Ölçeği")
    fig.colorbar(im, ax=ax2, label='Genlik')
    
    plt.tight_layout()
    print(f"Grafik oluşturuldu: Seed {seed}")
    # plt.show() # Terminal ortamında hata verebilir, kaydedelim
    output_dir = os.path.join(os.path.dirname(__file__), 'plots')
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'analysis_seed_{seed}.png'))
    print(f"Grafik kaydedildi: notebooks/plots/analysis_seed_{seed}.png")

if __name__ == "__main__":
    # Hem klinik hem alt-klinik örneği görselleştir
    print("Analizler yapılıyor...")
    plot_inflammation_analysis(seed=0)  # Genelde Alt-Klinik
    plot_inflammation_analysis(seed=12) # Genelde Klinik
