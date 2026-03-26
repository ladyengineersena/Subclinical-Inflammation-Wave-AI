import torch
import numpy as np
import matplotlib.pyplot as plt
from src.models.transformer import TemporalTransformer
from src.preprocessing.wave_analysis import WaveletProcessor, PhaseDetector
from src.utils.data_simulator import generate_inflammation_wave
import os

def run_inference(sample_seed=12):
    # 1. Generate new data (subclinical part)
    # Mixed seeds: 0, 2 (Subclinical), 1, 12 (Clinical)
    seeds = [0, 2, 1, 12] 
    
    # Load Model
    model = TemporalTransformer(input_dim=1)
    model_path = 'src/models/transformer_model.pth'
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}. Please run src/train.py first.")
        return
        
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    
    print("=" * 45)
    print("SUBCLINICAL INFLAMMATION WAVE ANALYSIS SYSTEM")
    print("=" * 45)
    
    for seed in seeds:
        t, signal, is_clinical = generate_inflammation_wave(seed=seed)
        # We only see the first 10 days (240 hours) for prediction
        subclinical_signal = signal[:240]
        
        # Wavelet Analysis
        wp = WaveletProcessor()
        coeffs, freqs = wp.transform(subclinical_signal)
        
        # Phase Detection (on the last known point)
        pd = PhaseDetector()
        current_phase = pd.get_instantaneous_phase(subclinical_signal)[-1]
        phase_status = pd.get_phase_status(current_phase)
        
        # Temporal Transformer Prediction
        with torch.no_grad():
            # Input shape: (seq_len, batch, input_dim) -> (240, 1, 1)
            input_tensor = torch.tensor(subclinical_signal, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)
            prediction_prob = model(input_tensor).item()
        
        print(f"\n[Sample Seed: {seed}]")
        print(f"Current Phase: {phase_status}")
        print(f"Progression Probability: {prediction_prob:.2%}")
        
        if prediction_prob > 0.6:
            print("AI ALERT: \"Bu dalga klinik belirtiye dönüşebilir.\"")
        else:
            print("AI STATUS: Wave remains subclinical.")
        
        print(f"Actual Outcome: {'CLINICAL' if is_clinical else 'SUBCLINICAL'}")
        print("-" * 45)
    
    print("\nDisclaimer: This system is for research purposes and does not provide medical diagnosis.")
    print("=" * 45)

if __name__ == "__main__":
    run_inference()
