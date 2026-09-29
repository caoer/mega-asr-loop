"""The segment fixture's takes: speech-free signals built from integers only, so every machine writes the same bytes.

"Speech" is noise from a 32-bit LCG under a per-block amplitude that wanders between 2,000 and 9,000; "quiet" is the
same noise at amplitude 40. The plans below give the runtime's cutter each edge it has at the default constants
(whole 60 s, pause 1.9 s, max 30 s): a whole take trimmed at both ends, a take of exactly 60 s (still whole), and a
long take with a pause cut, a forced cut and a tail.
"""
import struct
from pathlib import Path

SR = 16000
BLOCK = 320  # 20 ms, the chunker's block
TAG = b"mega-asr-loop synthetic\0"

# (seconds, kind) runs per take; kind "s" speech, "q" quiet
PLANS = {
    "whole-trimmed": [(1.5, "q"), (4.0, "s"), (0.6, "q"), (3.0, "s"), (2.0, "q")],
    "whole-60s": [(0.4, "q"), (29.0, "s"), (1.0, "q"), (29.2, "s"), (0.4, "q")],
    "long-pause-max-tail": [(0.5, "q"), (6.0, "s"), (2.5, "q"), (41.0, "s"), (0.8, "q"), (6.0, "s"), (3.0, "q"),
                            (5.0, "s"), (1.2, "q"), (8.0, "s"), (1.0, "q")],
}


def samples(plan, seed=12345):
    x = seed
    out = []
    block = 0
    for secs, kind in plan:
        n = round(secs * SR)
        for i in range(n):
            if i % BLOCK == 0:
                block += 1
                amp = 40 if kind == "q" else 2000 + (block * 7919) % 7001
            x = (1103515245 * x + 12345) & 0x7FFFFFFF
            out.append(((x >> 8) % (2 * amp + 1)) - amp)
    return out


def write(path, plan):
    data = struct.pack(f"<{len(s := samples(plan))}h", *s)
    info = b"INFO" + b"ICMT" + struct.pack("<I", len(TAG)) + TAG
    fmt = struct.pack("<HHIIHH", 1, 1, SR, SR * 2, 2, 16)
    body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"LIST" + struct.pack("<I", len(info)) + info
            + b"data" + struct.pack("<I", len(data)) + data)
    Path(path).write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def write_all(d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    return {name: write(d / f"{name}.wav", plan) for name, plan in PLANS.items()}
