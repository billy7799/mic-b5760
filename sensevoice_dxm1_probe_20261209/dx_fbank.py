"""Numpy fbank front end for the OpenVoiceOS SenseVoiceSmall export."""
from pathlib import Path

import numpy as np

NUM_FRAMES = 384
FRAME = 400
HOP = 160
FFT = 512
SAMPLES = FRAME + (NUM_FRAMES - 1) * HOP
RATE = 16000


class ReferenceFbank:
    def __init__(self, coefficients):
        with np.load(Path(coefficients)) as data:
            self.window = data["window"]
            self.mel = data["mel"]

    def features(self, pcm):
        if pcm.ndim != 1 or len(pcm) != SAMPLES:
            raise ValueError(f"Expected {SAMPLES} mono samples, got {pcm.shape}")
        frames = np.lib.stride_tricks.sliding_window_view(pcm.astype(np.float32), FRAME)[::HOP].copy()
        frames -= frames.mean(axis=1, keepdims=True)
        frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
        frames[:, 0] *= 0.03
        frames *= self.window
        spectrum = np.square(np.abs(np.fft.rfft(frames, n=FFT)).astype(np.float32))
        return np.log(np.maximum(spectrum @ self.mel, np.finfo(np.float32).eps))[None]
