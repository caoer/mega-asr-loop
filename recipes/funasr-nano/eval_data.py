#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow==25.0.1"]
# ///
"""The public regression sets, as asrbench manifests.

  uv run recipes/funasr-nano/eval_data.py --out EVAL [--sets ascend,aishell1,librispeech] [--limit N]

Writes EVAL/<set>/wav/*.wav (16 kHz mono PCM), EVAL/<set>/refs.jsonl and
EVAL/<set>/manifest.jsonl with rows {id, wav, ref, lang, dur_s, source}, the
schema `asrbench score` reads. Rows are in sha256(id) order, so the first N
rows (`asrbench hyp -limit N`) are a fixed random sample. --limit N keeps only
those N per set: ASCEND and LibriSpeech then convert only them (AISHELL-1 is
still streamed whole).

  ascend       ASCEND test, 1,315 zh/en/mixed code-switched utterances
               (HF CAiRE/ASCEND, CC BY-SA 4.0, 106 MB)
  aishell1     AISHELL-1 test, 7,176 Mandarin utterances (openslr 33; the
               15.6 GB archive is streamed and only the 20 test speakers kept)
  librispeech  LibriSpeech test-clean, 2,620 English utterances (openslr 12, 346 MB)

A set whose refs.jsonl exists is not downloaded again; its manifest is
rewritten with this machine's paths, so EVAL can be copied between machines
and the command rerun. Needs curl, tar and ffmpeg.
"""
import argparse, hashlib, io, json, subprocess, sys, tarfile, tempfile, wave
from pathlib import Path

ASCEND = "https://huggingface.co/datasets/CAiRE/ASCEND/resolve/737e9800ae31be9932ba8464c80366559bd28424/main/test-00000-of-00001.parquet"
AISHELL = "https://www.openslr.org/resources/33/data_aishell.tgz"
LIBRI = "https://www.openslr.org/resources/12/test-clean.tar.gz"


def pcm(src, dst, data=None):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", "pipe:0" if data else str(src),
           "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-map_metadata", "-1", str(dst)]
    subprocess.run(cmd, input=data, check=True)


def seconds(p):
    with wave.open(str(p)) as w:
        return round(w.getnframes() / w.getframerate(), 2)


def first(ids, limit):
    """The first `limit` ids in sha256 order, every id when limit is 0: the sample the manifest's order gives."""
    ids = sorted(ids, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    return set(ids[:limit] if limit else ids)


def ascend(d, limit=0):
    import pyarrow.parquet as pq
    with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
        subprocess.run(["curl", "-fsSL", "-o", f.name, ASCEND], check=True)
        t = pq.read_table(f.name).to_pylist()
    keep = first([f"ascend-{r['id']}" for r in t], limit)
    for r in t:
        w = d / "wav" / f"ascend-{r['id']}.wav"
        if w.stem not in keep:
            continue
        pcm(None, w, r["audio"]["bytes"])
        yield {"id": w.stem, "wav": w.name, "ref": r["transcription"], "lang": r["language"], "dur_s": seconds(w)}


def aishell1(d, limit=0):  # the archive is one stream: main() cuts the rows
    refs = {}
    curl = subprocess.Popen(["curl", "-fsSL", AISHELL], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=curl.stdout, mode="r|gz") as outer:
        for m in outer:
            name = m.name
            if name.endswith("aishell_transcript_v0.8.txt"):
                for line in outer.extractfile(m).read().decode().splitlines():
                    k, _, v = line.partition(" ")
                    refs[k] = v.strip()
            elif name.startswith("data_aishell/wav/") and name.endswith(".tar.gz"):
                with tarfile.open(fileobj=io.BytesIO(outer.extractfile(m).read()), mode="r:gz") as spk:
                    for w in spk:
                        if w.isfile() and w.name.endswith(".wav") and "test" in Path(w.name).parts:
                            out = d / "wav" / Path(w.name).name
                            out.write_bytes(spk.extractfile(w).read())
    curl.wait()
    if curl.returncode:
        sys.exit(f"eval_data: curl {AISHELL} failed ({curl.returncode})")
    for w in sorted((d / "wav").glob("*.wav")):
        if w.stem in refs:
            yield {"id": w.stem, "wav": w.name, "ref": refs[w.stem], "lang": "zh", "dur_s": seconds(w)}


def librispeech(d, limit=0):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(f"curl -fsSL {LIBRI} | tar xz -C {tmp}", shell=True, check=True)
        rows = [(k, text, trans.parent / f"{k}.flac")
                for trans in sorted(Path(tmp).glob("LibriSpeech/test-clean/*/*/*.trans.txt"))
                for k, _, text in (line.partition(" ") for line in trans.read_text().splitlines())]
        keep = first([k for k, _, _ in rows], limit)
        for k, text, flac in rows:
            if k in keep:
                w = d / "wav" / f"{k}.wav"
                pcm(flac, w)
                yield {"id": k, "wav": w.name, "ref": text, "lang": "en", "dur_s": seconds(w)}


SETS = {"ascend": ascend, "aishell1": aishell1, "librispeech": librispeech}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--limit", type=int, default=0, help="keep the first N utterances of each set in sha256(id) order "
                    "(default: all)")
    a = ap.parse_args()
    for name in a.sets.split(","):
        d = a.out.expanduser().resolve() / name
        refs = d / "refs.jsonl"
        if not refs.exists():
            (d / "wav").mkdir(parents=True, exist_ok=True)
            rows = list(SETS[name](d, a.limit))
            rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
            rows = rows[:a.limit] if a.limit else rows
            refs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        rows = [json.loads(l) for l in open(refs)]
        with open(d / "manifest.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({**r, "wav": str(d / "wav" / r["wav"]), "source": name}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} utterances, {sum(r['dur_s'] for r in rows) / 3600:.2f} h -> {d / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
