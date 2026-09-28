#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["sherpa-onnx==1.13.8", "onnxruntime==1.30.0", "numpy", "soundfile"]
# ///
"""Split recordings into you alone (single) and anyone else audible (multi).

  uv run recipes/funasr-nano/speakers.py fetch
  uv run recipes/funasr-nano/speakers.py scan ROWS.jsonl OUT.jsonl [--workers N]
  uv run recipes/funasr-nano/speakers.py voice SCAN.jsonl --ids IDS.txt [--ids IDS2.txt] --out VOICE.npy
  uv run recipes/funasr-nano/speakers.py split SCAN.jsonl --voice VOICE.npy --out SPEAKERS.jsonl
  uv run recipes/funasr-nano/speakers.py measure SCAN.jsonl --voice VOICE.npy --truth KNOWN.jsonl

A dictation model should learn your voice only; a meeting model wants the
other kind. Both come from one pass over the material:

  fetch    downloads the two public ONNX models (sha256-checked) to
           $MEGA_ASR_TRAIN/speaker-models (default $XDG_DATA_HOME/mega-asr-loop/train):
           pyannote segmentation-3.0 (k2-fsa export, MIT) and 3D-Speaker CAM++
           zh+en (Apache-2.0).
  scan     reads rows {id, wav} (16 kHz mono; prepare.py's segments.jsonl
           works) and writes one row per recording: speech and overlapped
           seconds, and speaker embeddings. Segmentation finds up to three local
           speakers in each 10 s window (5 s step); each local speaker with at
           least 1 s of speech to itself gets a CAM++ embedding, and so does all
           the speech together. Resumable; CPU only.
  voice    your voiceprint: the mean embedding of recordings you know are you
           alone (e.g. some megavoice takes), given by id. Each --ids file
           gives one centroid, and a recording scores its best centroid: one
           microphone moves every score, so enroll each set-up you recorded on
           (e.g. megavoice takes, and the old recordings that already score
           >= 0.5 on the first centroid).
  split    scores every embedding by cosine against the voiceprint and writes
           {id, class, method, score, whole, speech, overlap}:
             multi   a local speaker scores below --lo (someone else speaks);
             single  every local speaker scores at least --hi and all the speech
                     together at least --whole;
             unsure  anything else: no speech, too little to judge, or a score
                     between --lo and --hi. It goes to neither set.
           score is the lowest local-speaker cosine, the deciding number.
           clean.py --speakers SPEAKERS.jsonl keeps one class.
  measure  how each class catches recordings whose answer you know, per set:
           rows {id, truth: me|other|multi, set, role} scanned into SCAN.
           Rows with role "enroll" are left out (they built the voiceprint).

The defaults were chosen on a dev half of known-answer sets and reported on the
other half: a voice at -20 dB under yours is mostly not caught, a speaker
taking turns with you is.
"""
import argparse, base64, hashlib, json, os, sys, tarfile, time, urllib.request
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

T = Path(os.environ.get("MEGA_ASR_TRAIN") or Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "mega-asr-loop/train").expanduser()
MODELS = T / "speaker-models"
REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
FILES = {  # name: (url, sha256)
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2": (
        f"{REL}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"),
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx": (
        f"{REL}/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "aa3cfc16963a10586a9393f5035d6d6b57e98d358b347f80c2a30bf4f00ceba2"),
}
SEG = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
EMB = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
METHOD = "pyannote-seg-3.0 local speakers + CAM++ zh/en cosine to voiceprint"
SR, WIN, STEP = 16000, 160000, 80000
MAP = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], np.int8)  # powerset
MIN_TURN = 1.0


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_fetch(a):
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, (url, want) in FILES.items():
        p = MODELS / name
        if not p.exists():
            urllib.request.urlretrieve(url, p)
        if sha256(p) != want:
            sys.exit(f"speakers: {name}: sha256 mismatch")
        if name.endswith(".tar.bz2"):
            with tarfile.open(p) as t:
                t.extractall(MODELS, filter="data")
    print(f"speakers: models in {MODELS}", file=sys.stderr)


_seg = _ex = None


def _init(models):
    global _seg, _ex
    import onnxruntime as ort, sherpa_onnx as so
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    _seg = ort.InferenceSession(str(Path(models) / SEG), o, providers=["CPUExecutionProvider"])
    _ex = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=str(Path(models) / EMB), num_threads=1))


def _emb(x):
    s = _ex.create_stream(); s.accept_waveform(SR, x); s.input_finished()
    v = np.asarray(_ex.compute(s), np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def enc(v):
    return base64.b64encode(v.astype(np.float16).tobytes()).decode()


def dec(s):
    return np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32)


def _scan(row):
    import soundfile as sf
    x, sr = sf.read(row["wav"], dtype="float32", always_2d=True)
    x, n = x[:, 0], len(x)
    if sr != SR:
        return {"id": row["id"], "error": f"sample rate {sr}"}
    starts = list(range(0, max(n - WIN, 0) + 1, STEP))
    if n > WIN and starts[-1] + WIN < n:
        starts.append(n - WIN)
    chunks = np.stack([np.pad(x[s:s + WIN], (0, WIN - len(x[s:s + WIN]))) for s in starts])
    lab = MAP[_seg.run(None, {"x": chunks[:, None, :]})[0].argmax(-1)]  # (windows, frames, 3)
    nf = lab.shape[1]
    edges = (np.arange(nf + 1) / nf * WIN).astype(int)
    act = np.zeros(n, np.int8); ovl = np.zeros(n, np.int8); turns = []
    for c, s0 in enumerate(starts):
        cnt = lab[c].sum(-1)
        for f in np.flatnonzero(cnt >= 1):
            a, b = s0 + edges[f], min(n, s0 + edges[f + 1])
            if a < n:
                act[a:b] = 1
                ovl[a:b] |= cnt[f] >= 2
        for k in range(3):
            idx = np.flatnonzero((lab[c][:, k] == 1) & (cnt == 1))
            if not len(idx):
                continue
            pieces = []
            for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                a, b = s0 + edges[r[0]], min(n, s0 + edges[r[-1] + 1])
                if b > a:
                    pieces.append(x[a:b])
            dur = sum(len(p) for p in pieces) / SR
            turns.append([c, k, round(dur, 2), enc(_emb(np.concatenate(pieces))) if dur >= MIN_TURN else None])
    sp = x[act == 1]
    return {"id": row["id"], "dur": round(n / SR, 2), "speech": round(act.sum() / SR, 2),
            "overlap": round(ovl.sum() / SR, 2), "whole": enc(_emb(sp)) if len(sp) >= SR // 2 else None,
            "turns": turns}


def cmd_scan(a):
    rows = [json.loads(l) for l in open(a.rows) if l.strip()]
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [{"id": r["id"], "wav": r.get("wav") or r["audio"]} for r in rows if r["id"] not in done]
    print(f"speakers: scan {len(todo)} to do, {len(done)} done", file=sys.stderr)
    t = time.time()
    with open(a.out, "a") as f, Pool(a.workers, initializer=_init, initargs=(str(a.models),)) as p:
        for i, o in enumerate(p.imap_unordered(_scan, todo, chunksize=4), 1):
            f.write(json.dumps(o) + "\n")
            if i % 500 == 0:
                f.flush(); print(f"speakers: scan {i}/{len(todo)} {time.time() - t:.0f}s", file=sys.stderr)


def read_scan(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if "error" not in r}


def cmd_voice(a):
    scan = read_scan(a.scan)
    cents = []
    for f in a.ids:
        ids = [l.strip() for l in open(f) if l.strip()]
        e = [dec(scan[i]["whole"]) for i in ids if i in scan and scan[i]["whole"]]
        if not e:
            sys.exit(f"speakers: none of the ids in {f} has speech in the scan")
        v = np.mean(e, 0)
        cents.append(v / np.linalg.norm(v))
        print(f"speakers: centroid {len(cents)} from {len(e)} of {len(ids)} recordings", file=sys.stderr)
    np.save(a.out, np.stack(cents))
    print(f"speakers: voiceprint -> {a.out}", file=sys.stderr)


def classify(r, v, hi, lo, whole_min):
    v = v.reshape(-1, v.shape[-1])  # centroids; a recording scores its best one
    w = float((v @ dec(r["whole"])).max()) if r.get("whole") else None
    tc = [float((v @ dec(t[3])).max()) for t in r["turns"] if t[3]]
    score = min(tc) if tc else None
    if w is None or score is None:
        c = "unsure"
    elif score < lo:
        c = "multi"
    elif score >= hi and w >= whole_min:
        c = "single"
    else:
        c = "unsure"
    return {"id": r["id"], "class": c, "method": METHOD, "score": None if score is None else round(score, 3),
            "whole": None if w is None else round(w, 3), "speech": r["speech"], "overlap": r["overlap"]}


def cmd_split(a):
    v = np.load(a.voice)
    n = Counter()
    with open(a.out, "w") as f:
        for r in read_scan(a.scan).values():
            c = classify(r, v, a.hi, a.lo, a.whole)
            n[c["class"]] += 1
            f.write(json.dumps(c) + "\n")
    print("speakers: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + f" -> {a.out}", file=sys.stderr)


def cmd_measure(a):
    v = np.load(a.voice)
    scan = read_scan(a.scan)
    truth = [json.loads(l) for l in open(a.truth)]
    by = defaultdict(Counter)
    for t in truth:
        if t.get("role") == "enroll" or t["id"] not in scan or (a.role and t.get("role") != a.role):
            continue
        c = classify(scan[t["id"]], v, a.hi, a.lo, a.whole)["class"]
        by[(t["set"], t["truth"])][c] += 1
        by[("all", t["truth"])][c] += 1
    print("set\ttruth\tn\tsingle\tmulti\tunsure")
    for (s, tr), c in sorted(by.items()):
        print(f"{s}\t{tr}\t{sum(c.values())}\t{c['single']}\t{c['multi']}\t{c['unsure']}")
    for tr, want in (("me", "single"), ("other", "single"), ("multi", "single"), ("multi", "multi"), ("me", "multi")):
        c = by[("all", tr)]
        print(f"truth {tr} -> {want}: {c[want]}/{sum(c.values())}")
    print("Precision depends on how often each case occurs in your material; weigh these rates by it.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    p = sub.add_parser("scan"); p.add_argument("rows"); p.add_argument("out")
    p.add_argument("--workers", type=int, default=4); p.add_argument("--models", type=Path, default=MODELS)
    p = sub.add_parser("voice"); p.add_argument("scan"); p.add_argument("--ids", required=True, action="append")
    p.add_argument("--out", required=True)
    for name in ("split", "measure"):
        p = sub.add_parser(name); p.add_argument("scan"); p.add_argument("--voice", required=True)
        p.add_argument("--hi", type=float, default=0.55, help="every local speaker at least this: single")
        p.add_argument("--lo", type=float, default=0.3, help="any local speaker below this: multi")
        p.add_argument("--whole", type=float, default=0.5, help="all the speech together at least this: single")
        if name == "split":
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--truth", required=True); p.add_argument("--role", help="only rows of this role")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "scan": cmd_scan, "voice": cmd_voice, "split": cmd_split, "measure": cmd_measure}[a.cmd](a)


if __name__ == "__main__":
    main()
