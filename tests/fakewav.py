"""Synthetic WAVs for tests, generated at test time. Each carries a LIST/INFO ICMT tag, so no WAV a test reads is
real speech."""
import array
import math
import struct
import sys

TAG = b"mega-asr-loop synthetic\0"


def write_wav(path, seconds, sr=16000, channels=1, freq=220.0, amp=0.3):
    """A PCM16 sine tone (amp 0 gives silence) with the synthetic tag."""
    n = int(round(seconds * sr))
    pcm = array.array("h", (int(amp * 32767 * math.sin(2 * math.pi * freq * i / sr)) for i in range(n)
                            for _ in range(channels)))
    if sys.byteorder == "big":
        pcm.byteswap()
    data = pcm.tobytes()
    info = b"INFO" + b"ICMT" + struct.pack("<I", len(TAG)) + TAG
    fmt = struct.pack("<HHIIHH", 1, channels, sr, sr * channels * 2, channels * 2, 16)
    body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"LIST" + struct.pack("<I", len(info)) + info
            + b"data" + struct.pack("<I", len(data)) + data)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path
