import numpy as np
import pandas as pd
import os

def generate_inflammation_wave(duration_days=30, sampling_rate_per_day=24, seed=42):
    """
    Simulates subclinical inflammation waves.
    Some waves progress to clinical symptoms, others remain subclinical.
    """
    np.random.seed(seed)
    t = np.linspace(0, duration_days, duration_days * sampling_rate_per_day)
    
    # Base inflammation level (noise)
    base = 0.5 + 0.1 * np.random.randn(len(t))
    
    # Subclinical waves (low frequency, low amplitude)
    wave_freq = 0.2  # 1 cycle every 5 days
    
    # Random event: does it turn clinical?
    is_clinical = np.random.choice([0, 1])
    
    # If clinical, wave amplitude is slightly higher and frequency is slightly more variable
    if is_clinical:
        wave_amp = 0.5 + 0.1 * np.random.rand()
        wave_freq += 0.05 * np.random.rand()
    else:
        wave_amp = 0.2 + 0.1 * np.random.rand()

    subclinical_wave = wave_amp * np.sin(2 * np.pi * wave_freq * t)
    
    clinical_event = np.zeros_like(t)
    if is_clinical:
        # Clinical symptom starts after day 20
        start_idx = int(20 * sampling_rate_per_day)
        # Exponential growth of inflammation
        clinical_event[start_idx:] = 2.0 * (1 - np.exp(-(t[start_idx:] - 20) / 2))
    
    # Total signal
    signal = base + subclinical_wave + clinical_event
    
    return t, signal, is_clinical

def create_dataset(n_samples=200, output_path='data/inflammation_data.csv'):
    all_data = []
    labels = []
    
    for i in range(n_samples):
        t, signal, is_clinical = generate_inflammation_wave(seed=i)
        all_data.append(signal)
        labels.append(is_clinical)
    
    df = pd.DataFrame(all_data)
    df['label'] = labels
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset created with {n_samples} samples at {output_path}")

if __name__ == "__main__":
    create_dataset()
