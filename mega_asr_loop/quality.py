"""Per-file audio quality, measured from the samples. Needs the `quality` extra.

Method `q1` (audio-mining's, run on 15,007 files):
  level     peak dBFS and whole-file RMS dBFS on the int16 samples.
  clipping  samples at |x| >= 32767 (clip_n), and runs of >= 3 consecutive samples at >= 0.998 FS (clip_runs).
  VAD       WebRTC VAD, mode 3, 30 ms frames at 16 kHz.
  speech    active speech level: mean power of the VAD speech frames (speech_dbfs).
  noise     mean power of the non-speech frames at least 2 frames (60 ms) from any speech frame
            (noise_method "vad"); with fewer than 10 such frames, the 10th percentile of all frame powers ("p10").
  SNR       10*log10((P_speech - P_noise) / P_noise).
  bandwidth the long-term spectrum of the speech frames (512-point FFT, Hann): hf_db is the energy at 4-8 kHz
            relative to 0-8 kHz; bw_edge_hz is the highest frequency whose long-term power is within 50 dB of the
            spectral peak.
  reverb    SRMR (Falk et al. 2010, srmrpy, 23 gammatone bands) on the span from the first to the last speech
            frame, capped at 30 s; lower means more reverberant or more distant. Only when speech >= 1 s.
The file must be 16 kHz PCM; a multi-channel file is measured on its first channel. A file that cannot be read,
has another rate, or is shorter than one frame gives a row whose `error` says why, never an exception.
"""
import math
import sys
from multiprocessing import get_context

METHOD = "q1"
SR = 16000
FR = 480  # 30 ms at 16 kHz
KEYS = ("peak_dbfs", "rms_dbfs", "clip_n", "clip_runs", "speech_s", "speech_frac", "speech_dbfs", "noise_dbfs",
        "noise_method", "snr_db", "bw_edge_hz", "hf_db", "srmr", "srmr_error", "error")


def _db(p):
    return round(10 * math.log10(p), 2) if p > 0 else None


def missing():
    """The first module of the `quality` extra that is not installed, or None."""
    import importlib
    for m in ("numpy", "soundfile", "webrtcvad", "srmrpy"):
        try:
            importlib.import_module(m)
        except ImportError:
            return m
    return None


def measure(path):
    """The quality table for one file: every key of KEYS (None where not measured) and `method`."""
    out = dict.fromkeys(KEYS)
    out["method"] = METHOD
    try:
        return _measure(path, out)
    except Exception as e:  # one bad file never stops a batch
        out["error"] = f"{type(e).__name__}: {e}"[:200]
        return out


def _measure(path, out):
    import numpy as np
    import soundfile as sf
    import webrtcvad

    if not path:
        out["error"] = "no audio file"
        return out
    try:
        x, sr = sf.read(path, dtype="int16", always_2d=True)
    except Exception as e:
        out["error"] = f"unreadable: {type(e).__name__}: {e}"[:200]
        return out
    x = x[:, 0]
    n = len(x)
    if sr != SR:
        out["error"] = f"sample rate {sr}, need {SR}"
        return out
    if n < FR:
        out["error"] = f"too short: {n} samples"
        return out
    f = x.astype(np.float64) / 32768.0
    a = np.abs(x.astype(np.int32))
    out["peak_dbfs"] = _db(float(a.max() / 32768.0) ** 2) if a.max() else None
    out["rms_dbfs"] = _db(float(np.mean(f * f)))
    out["clip_n"] = int((a >= 32767).sum())
    hot = (a >= int(0.998 * 32768)).astype(np.int8)
    if hot.any():
        d = np.diff(np.concatenate(([0], hot, [0])))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        out["clip_runs"] = int(((ends - starts) >= 3).sum())
    else:
        out["clip_runs"] = 0
    nf = n // FR
    frames = x[: nf * FR].reshape(nf, FR)
    fp = ((frames.astype(np.float64) / 32768.0) ** 2).mean(axis=1)
    vad = webrtcvad.Vad(3)
    sp = np.array([vad.is_speech(fr.tobytes(), SR) for fr in frames], dtype=bool)
    out["speech_s"] = round(sp.sum() * 0.03, 2)
    out["speech_frac"] = round(float(sp.mean()), 3)
    near = np.convolve(sp.astype(int), np.ones(5, int), mode="same") > 0  # within 2 frames of speech
    quiet = ~near
    if quiet.sum() >= 10:
        pn, out["noise_method"] = float(fp[quiet].mean()), "vad"
    else:
        pn, out["noise_method"] = float(np.percentile(fp, 10)), "p10"
    out["noise_dbfs"] = _db(pn)
    if sp.sum() >= 5:
        ps = float(fp[sp].mean())
        out["speech_dbfs"] = _db(ps)
        out["snr_db"] = _db(max(ps - pn, 1e-12) / pn) if pn > 0 else None
        spec = np.abs(np.fft.rfft(frames[sp][:, :480].astype(np.float64) * np.hanning(480), 512, axis=1)) ** 2
        lt = spec.mean(axis=0)
        freqs = np.fft.rfftfreq(512, 1 / SR)
        tot = lt.sum()
        if tot > 0:
            out["hf_db"] = _db(lt[freqs >= 4000].sum() / tot)
            above = np.where(lt >= lt.max() * 1e-5)[0]  # within 50 dB of the spectral peak
            out["bw_edge_hz"] = int(freqs[above[-1]])
    if sp.sum() * 0.03 >= 1.0:
        from srmrpy import srmr
        idx = np.where(sp)[0]
        s0, s1 = idx[0] * FR, min((idx[-1] + 1) * FR, idx[0] * FR + 30 * SR)
        try:
            out["srmr"] = round(float(srmr(f[s0:s1], SR, fast=True)[0]), 3)
        except Exception as e:
            out["srmr_error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def measure_many(paths, workers=1, progress=None):
    """measure() over `paths`, results in input order. The same rows for any worker count."""
    paths = list(paths)
    if workers <= 1 or len(paths) <= 1:
        return [_tick(measure(p), i, len(paths), progress) for i, p in enumerate(paths)]
    with get_context("spawn").Pool(workers) as pool:
        return [_tick(r, i, len(paths), progress)
                for i, r in enumerate(pool.imap(measure, paths, chunksize=max(1, min(8, len(paths) // workers))))]


def _tick(row, i, n, progress):
    if progress and (i + 1) % 1000 == 0:
        print(f"quality: {i + 1}/{n}", file=progress, flush=True)
    return row


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        print(json.dumps({"path": p, **measure(p)}, ensure_ascii=False))
