"""Speech-like test audio generated at test time: never a recording.

`speechlike(path, snr_db)` writes 16 kHz PCM16: a noise floor at `noise_dbfs` over the whole file, and bursts of
a voiced signal (a 140 Hz harmonic complex with vibrato and a breathy component) 1.5 s on / 1.5 s off, aligned
to 30 ms frames, scaled so that burst power / noise power is exactly `snr_db`.
"""
import numpy as np
import soundfile as sf

SR = 16000


def _voiced(rng, n):
    t = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(140 + 15 * np.sin(2 * np.pi * 0.7 * t)) / SR
    s = sum(np.sin(k * ph) / k for k in range(1, 30))
    return s + 0.3 * rng.standard_normal(n) * np.sin(2 * np.pi * 3 * t) ** 2


def speechlike(path, snr_db, noise_dbfs=-45.0, dur_s=12.0, seed=0, clip=False):
    rng = np.random.default_rng(seed)
    n = int(dur_s * SR)
    noise = rng.standard_normal(n)
    noise *= 10 ** (noise_dbfs / 20) / np.sqrt(np.mean(noise ** 2))
    sig, on = np.zeros(n), np.zeros(n, bool)
    for start in np.arange(1.5, dur_s - 1.5, 3.0):
        a = int(start * SR) // 480 * 480
        b = a + int(1.5 * SR) // 480 * 480
        sig[a:b], on[a:b] = _voiced(rng, b - a), True
    sig *= np.sqrt(np.mean(noise ** 2) * 10 ** (snr_db / 10) / np.mean(sig[on] ** 2))
    x = sig + noise
    if clip:
        x *= 3 / np.abs(x).max()  # the loudest peaks go three times past full scale
    sf.write(path, np.clip(x * 32768, -32768, 32767).astype(np.int16), SR, subtype="PCM_16")
    return path


def empty(path, sr=SR):
    sf.write(path, np.zeros(0, np.int16), sr, subtype="PCM_16")
    return path


def quiet(path, dur_s=3.0, noise_dbfs=-70.0, seed=0):
    """Only a faint noise floor: no speech for the VAD to find."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(dur_s * SR)) * 10 ** (noise_dbfs / 20)
    sf.write(path, np.clip(x * 32768, -32768, 32767).astype(np.int16), SR, subtype="PCM_16")
    return path
