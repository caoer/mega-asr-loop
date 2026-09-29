#!/usr/bin/env python3
"""Recordings with labels -> training segments, labels realigned.

  python3 recipes/funasr-nano/prepare.py --takes DIR --out DATA --root FUNASR_ROOT [--asrbench BIN|MEGA_ASR]
                                         [--segments FILE]
  python3 recipes/funasr-nano/prepare.py --spokenly MANIFEST.jsonl --out DATA --root FUNASR_ROOT

Sources (either or both, repeatable):
  --takes DIR      a folder of <name>.wav + <name>.txt (megavoice's utterances/
                   folder, or any recordings you labelled yourself). The day of a
                   take is the YYYYMMDD prefix of its name, else the file's mtime.
  --spokenly FILE  a Spokenly manifest (mega_asr_loop/sources/spokenly_extract.py); usable
                   rows only, label = `text` (the verbatim model output).

Every clip is converted to 16 kHz mono PCM under DATA/seg/. A clip of --whole
seconds or less (default 60) stays whole, as megavoice decodes a take of up to
`take.whole_max` (1 m) as one window. A longer clip is cut by megavoice's own
live chunker (`asrbench split`, pause 1.9 s, max --max = 30 s: the windows the
model sees on a long take). Every segment is
transcribed by today's model (bin/llama-funasr-cli --serve, no hotwords), and a
long clip's label is cut where the model's text of each chunk ends: label and
model text are matched token by token (CJK characters, Latin words) and the
chunk boundaries carried over to the label. Output rows in DATA/segments.jsonl:

  {id, clip, source, date, wav, dur_s, text, hyp, ref_tokens, errors, cut}

`errors` is the token edit distance between the label slice and the model's
text of the segment; clean.py uses it to drop misaligned or truncated labels.
A rerun skips clips already in segments.jsonl.

--segments FILE (the loop's bundle writes it) gives a clip's segments as the
loop's store holds them, already cut by megavoice's chunker: JSONL {clip,
segments: [{id, n, category, wav, text?, label?}]}. Such a clip is not cut
here: its segment WAVs are copied and decoded (a `whole` segment as one
window), a segment's `text` is its label when every segment has one, and each
row also carries `segment` (the store's id), `category`, `label` (the label
row the text came from) and `slice` (how: whole, segment, hyp-align).

Needs ffmpeg and a FunASR root at --root: megavoice's bin/llama-funasr-cli and
models/ (default $MEGAVOICE_MEGA_ASR). A clip longer than --whole also needs
mega-asr's asrbench for its chunker: --asrbench names the binary, or a mega-asr
checkout to build it from with go (default $MEGA_ASR_ASRBENCH, else asrbench on
PATH). Clips of --whole or less need neither.
"""
import argparse, difflib, json, os, re, shutil, subprocess, sys, threading, time, wave
from datetime import datetime
from pathlib import Path

FILLERS = {"嗯", "呃", "um", "uh", "uhm", "erm", "hmm", "mm", "mhm"}  # as asrbench score
PUNCT_LEAD = "，。、；：？！,.;:?!…·~～-—)）]】」』\"'”’ "


def units(text):
    """Tokens (lowercased) with their character spans: a Han/kana/hangul
    character is one token, a run of letters or digits is one word; fillers
    are left out."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if is_cjk(c):
            out.append((c, i, i + 1))
            i += 1
        elif c.isalnum():
            j = i + 1
            while j < n and (text[j].isalnum() and not is_cjk(text[j])
                             or text[j] == "'" and text[j - 1].isalpha() and j + 1 < n and text[j + 1].isalpha()):
                j += 1
            out.append((text[i:j].lower(), i, j))
            i = j
        else:
            i += 1
    return [u for u in out if u[0] not in FILLERS]


def is_cjk(c):
    o = ord(c)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x3040 <= o <= 0x30FF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j - 1] + (a[i - 1] != b[j - 1]), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def map_cut(h, blocks):
    """Reference token index for hypothesis token index h, from SequenceMatcher
    matching blocks: exact inside a match, proportional inside a gap."""
    pa = pb = 0
    for a, b, size in blocks:
        if b <= h < b + size:
            return a + h - b
        if h < b:
            return pa if b == pb else pa + round((h - pb) * (a - pa) / (b - pb))
        pa, pb = a + size, b + size
    return pa


def cut_label(text, hyps):
    """Split label `text` into len(hyps) slices matching the chunk texts."""
    ref = units(text)
    rt = [t for t, _, _ in ref]
    ht, bounds = [], []
    for h in hyps:
        ht += [t for t, _, _ in units(h)]
        bounds.append(len(ht))
    blocks = difflib.SequenceMatcher(None, rt, ht, autojunk=False).get_matching_blocks()
    cuts, last = [], 0
    for b in bounds[:-1]:
        last = max(last, map_cut(b, blocks))
        cuts.append(last)
    cuts.append(len(rt))
    offs = [0] + [ref[k][1] if k < len(ref) else len(text) for k in cuts[:-1]] + [len(text)]
    slices, starts = [], [0] + cuts[:-1]
    for i in range(len(hyps)):
        s = text[offs[i]:offs[i + 1]].strip().lstrip(PUNCT_LEAD).strip()
        slices.append((s, rt[starts[i]:cuts[i]]))
    return slices


class Serve:
    """One `llama-funasr-cli --serve` (runtime/funasr-cli-serve.patch): a
    request line "<wav>\\t" (no hotwords), plus "\\twhole" for a whole
    segment (one window, no VAD, as megavoice decodes a take of up to
    take.whole_max), one reply line of text."""

    def __init__(self, root, gpu=True):
        m = lambda f: str(Path(root) / "models" / f)
        args = [str(Path(root) / "bin/llama-funasr-cli"), "--enc", m("funasr-encoder-f16.gguf"),
                "-m", m("qwen3-0.6b-q8_0.gguf"), "--vad", m("fsmn-vad.gguf"), "--serve"]
        if gpu:
            args += ["--vad-gpu", "--gpu", "99", "--enc-gpu"]
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1)
        for line in self.p.stderr:
            if line.startswith("[ready]"):
                break
        else:
            sys.exit("prepare: llama-funasr-cli exited before [ready]")
        # drain stderr in the background so the process never blocks on it
        threading.Thread(target=lambda: [None for _ in self.p.stderr], daemon=True).start()

    def __call__(self, wav, whole=False):
        self.p.stdin.write(f"{wav}\t" + ("\twhole" if whole else "") + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            sys.exit(f"prepare: llama-funasr-cli died on {wav}")
        return " ".join(line.replace("/sil", " ").split())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def to_pcm(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_s16le", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", str(dst)],
                   check=True)


def asrbench(spec, out):
    """mega-asr's asrbench: spec is the binary, or a mega-asr checkout built into OUT/asrbench with go."""
    spec = spec or os.environ.get("MEGA_ASR_ASRBENCH") or shutil.which("asrbench")
    if not spec:
        sys.exit("prepare: a clip is longer than --whole; cutting it needs mega-asr's asrbench (--asrbench: the "
                 "binary, or a mega-asr checkout to build it from)")
    p = Path(spec).expanduser()
    if not p.is_dir():
        return p
    bench = out / "asrbench"
    if not bench.exists():
        subprocess.run(["go", "build", "-o", str(bench), "./cmd/asrbench"], cwd=p, check=True)
    return bench


def wav_seconds(p):
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def store_segments(path):
    """{clip: [segment]} from --segments."""
    if not path:
        return {}
    rows = [json.loads(l) for l in open(Path(path).expanduser()) if l.strip()]
    return {r["clip"]: r for r in rows}


def clips(args):
    for d in args.takes or []:
        for wav in sorted(Path(d).expanduser().glob("*.wav")):
            txt = wav.with_suffix(".txt")
            if not txt.exists() or not txt.read_text().strip():
                continue
            m = re.match(r"(\d{4})(\d{2})(\d{2})", wav.stem)
            day = "-".join(m.groups()) if m else datetime.fromtimestamp(wav.stat().st_mtime).strftime("%Y-%m-%d")
            yield {"clip": wav.stem, "source": "takes", "date": day, "audio": str(wav), "text": txt.read_text().strip()}
    for f in args.spokenly or []:
        for line in open(Path(f).expanduser()):
            r = json.loads(line)
            if r.get("usable") and r.get("text", "").strip():
                yield {"clip": r["id"], "source": "spokenly", "date": r["date"], "audio": r["audio"], "text": r["text"].strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--takes", action="append", help="folder of <name>.wav + <name>.txt")
    ap.add_argument("--spokenly", action="append", help="Spokenly manifest (jsonl)")
    ap.add_argument("--out", required=True, help="data folder (segments.jsonl, seg/)")
    ap.add_argument("--root", default=os.environ.get("MEGAVOICE_MEGA_ASR"),
                    help="FunASR root: bin/llama-funasr-cli and models/ (default $MEGAVOICE_MEGA_ASR)")
    ap.add_argument("--asrbench", help="for clips longer than --whole: mega-asr's asrbench binary, or a mega-asr "
                    "checkout to build it from (default $MEGA_ASR_ASRBENCH, else asrbench on PATH)")
    ap.add_argument("--whole", type=float, default=60, help="a clip this long or shorter stays one segment, s "
                    "(megavoice take.whole_max)")
    ap.add_argument("--max", type=float, default=30, help="longest chunk of a longer clip, s (megavoice's chunker)")
    ap.add_argument("--pause", type=int, default=1900, help="quiet run that ends a chunk, ms (megavoice: 1900)")
    ap.add_argument("--segments", help="the loop's store segments per clip, JSONL {clip, segments}: those clips "
                    "are not cut here")
    ap.add_argument("--limit", type=int, default=0, help="stop after N clips")
    ap.add_argument("--cpu", action="store_true", help="run the model on the CPU only")
    args = ap.parse_args()
    if not (args.takes or args.spokenly):
        ap.error("give --takes and/or --spokenly")
    if not args.root:
        ap.error("name the FunASR root: --root (bin/llama-funasr-cli, models/), or set $MEGAVOICE_MEGA_ASR")
    out = Path(args.out).expanduser()
    (out / "seg").mkdir(parents=True, exist_ok=True)
    bench = None
    store = store_segments(args.segments)
    seg_file = out / "segments.jsonl"
    done = set()
    if seg_file.exists():
        done = {json.loads(l)["clip"] for l in open(seg_file)}
    todo = [c for c in clips(args) if c["clip"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"prepare: {len(todo)} clips to do, {len(done)} already in {seg_file}", file=sys.stderr)
    if not todo:
        return
    asr = Serve(args.root, gpu=not args.cpu)
    t0, audio_s = time.time(), 0.0
    with open(seg_file, "a") as f:
        for n, c in enumerate(todo, 1):
            st = (store.get(c["clip"]) or {}).get("segments")
            whole = out / "seg" / f"{c['clip']}.wav"
            if st:  # the store's own cut: copied, never cut again
                is_whole = len(st) == 1 and st[0]["category"] == "whole"
                d = out / "seg" / c["clip"]
                parts = []
                for sg in st:
                    dst = whole if is_whole else d / f"chunk-{sg['n']:03d}.wav"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(sg["wav"], dst)
                    parts.append((dst, wav_seconds(dst)))
                audio_s += sum(x for _, x in parts)
            else:
                to_pcm(c["audio"], whole)
                dur = wav_seconds(whole)
                audio_s += dur
                is_whole = dur <= args.whole
                if is_whole:
                    parts = [(whole, dur)]
                else:
                    d = out / "seg" / c["clip"]
                    bench = bench or asrbench(args.asrbench, out)
                    subprocess.run([str(bench), "split", "-pause", str(args.pause), "-max", str(args.max), "-min", "3",
                                    "-margin", "8", str(d), str(whole)], check=True, capture_output=True)
                    whole.unlink()
                    parts = [(p, wav_seconds(p)) for p in sorted(d.glob("chunk-*.wav"))]
            hyps = [asr(str(p), whole=is_whole) for p, _ in parts]
            if st and all(sg.get("text") for sg in st):
                slices, how = [(sg["text"], [t for t, _, _ in units(sg["text"])]) for sg in st], "segment"
            elif len(parts) == 1:
                slices, how = [(c["text"], [t for t, _, _ in units(c["text"])])], "whole"
            else:
                slices, how = cut_label(c["text"], hyps), "hyp-align"
            rows = []
            for i, ((p, d_s), h, (s, rt)) in enumerate(zip(parts, hyps, slices)):
                ht = [t for t, _, _ in units(h)]
                n = st[i]["n"] if st else i + 1
                row = {"id": c["clip"] if len(parts) == 1 else f"{c['clip']}-{n:03d}", "clip": c["clip"],
                       "source": c["source"], "date": c["date"], "wav": str(p), "dur_s": round(d_s, 2),
                       "text": s, "hyp": h, "ref_tokens": len(rt), "errors": edit_distance(rt, ht),
                       "cut": len(parts) > 1}
                if st:
                    row.update(segment=st[i]["id"], category=st[i]["category"], slice=how,
                               label=st[i].get("label") or store[c["clip"]].get("label"))
                rows.append(row)
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            f.flush()
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"prepare: {n}/{len(todo)} clips, {audio_s / 3600:.2f} h audio in {el / 60:.1f} min "
                      f"(x{audio_s / max(el, 1e-9):.1f} realtime)", file=sys.stderr)
    asr.close()


if __name__ == "__main__":
    main()
