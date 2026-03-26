import pywt
import numpy as np
from scipy.signal import hilbert

class WaveletProcessor:
    def __init__(self, wavelet='cmor1.5-1.0'):
        self.wavelet = wavelet
    
    def transform(self, signal, scales=np.arange(1, 128)):
        """
        Continuous Wavelet Transform (CWT)
        """
        coefficients, frequencies = pywt.cwt(signal, scales, self.wavelet)
        return coefficients, frequencies

class PhaseDetector:
    @staticmethod
    def get_instantaneous_phase(signal):
        """
        Detects phase of the wave using Hilbert transform.
        """
        analytic_signal = hilbert(signal)
        phase = np.angle(analytic_signal)
        return phase

    @staticmethod
    def get_phase_status(phase):
        """
        Identify where we are in the cycle.
        """
        # phase is in [-pi, pi]
        # pi/2 is peak, -pi/2 is trough
        if phase > 0:
            return "Rising Phase"
        else:
            return "Falling Phase"
