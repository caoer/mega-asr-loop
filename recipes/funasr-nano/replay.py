#!/usr/bin/env python3
"""Replay of public speech, mixed into your training rows so the fine-tune
keeps the base model's general Chinese and English.

  python recipes/funasr-nano/replay.py fetch --set aishell1|librispeech --out REPLAY [--archive URL|FILE] [--per-speaker N]
  python recipes/funasr-nano/replay.py label REPLAY [--model DIR] [--batch 1] [--limit N]
  python recipes/funasr-nano/replay.py mix DATA OUT --replay REPLAY=FRAC [--replay REPLAY2=FRAC2]

Run it on the GPU machine with the training venv's python
($MEGA_ASR_TRAIN/venv/bin/python, from setup.sh).

  fetch  streams a public corpus and keeps --per-speaker utterances of each
         *training* speaker, never dev or test (those are eval sets):
           aishell1     AISHELL-1 train, 340 Mandarin speakers (openslr 33,
                        Apache 2.0, 15.6 GB streamed); default 30 per speaker
           librispeech  LibriSpeech train-clean-100, 251 English speakers
                        (openslr 12, CC BY 4.0, 6.3 GB); default 8 per speaker
         Writes REPLAY/wav/*, REPLAY/refs.jsonl {id, wav, ref, speaker, dur_s}.
  label  transcribes every utterance with the base model, prompt "语音转写："
         (what megavoice sends without hotwords), into REPLAY/hyp.jsonl;
         resumable. Clips go in hash order, so the first --limit of them are a
         sample across all speakers. One clip per decode by default: funasr's batched decode
         left-pads, and that changed a word on a clip that decoded alone
         correctly.
  mix    keeps the utterances whose base transcript equals the reference once
         punctuation, case and spaces are ignored, and uses the base
         transcript as the label. The public references carry no punctuation
         (AISHELL also spells numbers in characters); the base's own text keeps
         the model's punctuation and formatting, so replay teaches it nothing
         new and only holds it where it was. Each REPLAY=FRAC adds such
         utterances, in hash order, until they are FRAC of the hours of the
         result, in train.jsonl and valid.jsonl alike (valid replay from other
         speakers than train replay). Writes OUT/train.jsonl, OUT/valid.jsonl
         with absolute audio paths, and OUT/mix-report.json. Then:
         recipes/funasr-nano/finetune.sh OUT RUN.
"""
import argparse, hashlib, io, json, os, sys, tarfile, unicodedata, urllib.request, wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean import prompt, tokenizer  # noqa: E402

AISHELL = "https://www.openslr.org/resources/33/data_aishell.tgz"
LIBRI = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"
T = Path(os.environ.get("MEGA_ASR_TRAIN") or Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "mega-asr-loop/train").expanduser()


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) / 2 ** 256


def jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if Path(path).exists() else []


def aishell1(src, out, per_speaker):
    refs, rows = {}, []
    with tarfile.open(fileobj=src, mode="r|gz") as outer:
        for m in outer:
            if m.name.endswith("aishell_transcript_v0.8.txt"):
                for line in outer.extractfile(m).read().decode().splitlines():
                    k, _, v = line.partition(" ")
                    refs[k] = v.strip()
            elif m.name.startswith("data_aishell/wav/") and m.name.endswith(".tar.gz"):
                with tarfile.open(fileobj=io.BytesIO(outer.extractfile(m).read()), mode="r:gz") as spk:
                    wavs = [w for w in spk.getmembers()
                            if w.isfile() and w.name.endswith(".wav") and "train" in Path(w.name).parts]
                    wavs.sort(key=lambda w: h("mega-asr-replay-v1:" + Path(w.name).stem))
                    for w in wavs[:per_speaker]:
                        p = out / "wav" / Path(w.name).name
                        p.write_bytes(spk.extractfile(w).read())
                        rows.append({"id": p.stem, "wav": f"wav/{p.name}", "speaker": Path(w.name).parent.name})
                if wavs:
                    progress(rows)
    return [{**r, "ref": refs[r["id"]]} for r in rows if r["id"] in refs]


def librispeech(src, out, per_speaker):
    import soundfile
    rows, spk, flacs, refs = [], None, {}, {}

    def flush():  # one speaker's utterances seen: keep the first per_speaker by hash
        for k in sorted(flacs, key=lambda k: h("mega-asr-replay-v1:" + k))[:per_speaker]:
            if k in refs:
                p = out / "wav" / f"{k}.flac"
                p.write_bytes(flacs[k])
                rows.append({"id": k, "wav": f"wav/{p.name}", "speaker": spk, "ref": refs[k]})
        flacs.clear(); refs.clear()
        progress(rows)

    with tarfile.open(fileobj=src, mode="r|gz") as t:
        for m in t:
            parts = Path(m.name).parts
            if not m.isfile() or len(parts) < 5:
                continue
            if parts[2] != spk:
                if spk is not None:
                    flush()
                spk = parts[2]
            if m.name.endswith(".flac"):
                flacs[Path(m.name).stem] = t.extractfile(m).read()
            elif m.name.endswith(".trans.txt"):
                for line in t.extractfile(m).read().decode().splitlines():
                    k, _, v = line.partition(" ")
                    refs[k] = v.strip()
        flush()
    for r in rows:
        r["dur_s"] = round(soundfile.info(str(out / r["wav"])).duration, 2)
    return rows


SETS = {"aishell1": (aishell1, AISHELL, 30), "librispeech": (librispeech, LIBRI, 8)}


def progress(rows):
    n = len({r["speaker"] for r in rows})
    if n and n % 20 == 0:
        print(f"fetch: {n} speakers, {len(rows)} utterances", file=sys.stderr)


def fetch(a):
    out = a.out.expanduser().resolve()
    (out / "wav").mkdir(parents=True, exist_ok=True)
    fn, url, per = SETS[a.set]
    archive = a.archive or url
    src = urllib.request.urlopen(archive) if "://" in archive else open(archive, "rb")
    rows = fn(src, out, a.per_speaker or per)
    for r in rows:
        if "dur_s" not in r:
            with wave.open(str(out / r["wav"])) as f:
                r["dur_s"] = round(f.getnframes() / f.getframerate(), 2)
    with open(out / "refs.jsonl", "w") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"fetch: {len(rows)} utterances, {len({r['speaker'] for r in rows})} speakers, "
          f"{sum(r['dur_s'] for r in rows) / 3600:.2f} h -> {out / 'refs.jsonl'}", file=sys.stderr)


def label(a):
    from funasr import AutoModel
    rep = a.replay.expanduser().resolve()
    done = {r["id"] for r in jsonl(rep / "hyp.jsonl")}
    refs = sorted(jsonl(rep / "refs.jsonl"), key=lambda r: h("mega-asr-replay-v1:" + r["id"]))
    todo = [r for r in refs[:a.limit] if r["id"] not in done]
    model = AutoModel(model=str(a.model), trust_remote_code=True, device="cuda:0", disable_update=True)
    with open(rep / "hyp.jsonl", "a") as f:
        for i in range(0, len(todo), a.batch):
            batch = todo[i:i + a.batch]
            res = model.generate(input=[str(rep / r["wav"]) for r in batch], cache={}, batch_size=len(batch))
            by_key = {x["key"]: x["text"] for x in res}
            for r, x in zip(batch, res):
                f.write(json.dumps({"id": r["id"], "text": by_key.get(r["id"], x["text"])}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"label: {len(done) + i + len(batch)}/{len(done) + len(todo)}", file=sys.stderr)


HOMOPHONES = str.maketrans("她它地得", "他他的的")


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower().translate(HOMOPHONES)
    return "".join(c for c in s if unicodedata.category(c)[0] in "LN")


def dur(row):
    return ((row["speech_length"] - 1) * 10 + 25) / 1000


def replay_rows(rep):
    refs = {r["id"]: r for r in jsonl(rep / "refs.jsonl")}
    hyps = {r["id"]: r["text"] for r in jsonl(rep / "hyp.jsonl")}
    exact = [refs[i] | {"text": t} for i, t in hyps.items() if i in refs and t.strip() and norm(t) == norm(refs[i]["ref"])]
    exact.sort(key=lambda r: h("mega-asr-replay-v1:" + r["id"]))
    return exact, {"utterances": len(refs), "labelled": len(hyps), "exact": len(exact),
                   "exact_hours": round(sum(r["dur_s"] for r in exact) / 3600, 2)}


def mix(a):
    data, out = a.data.expanduser().resolve(), a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    reps = []
    for spec in a.replay:
        d, _, f = spec.rpartition("=")
        rep = Path(d).expanduser().resolve()
        reps.append((rep, float(f), *replay_rows(rep)))
    total = sum(f for _, f, _, _ in reps)
    tok = tokenizer(out)
    valid_spk = lambda s: h("mega-asr-replay-valid-v1:" + s) < 0.1
    report = {"replay": {str(rep): {"frac": f, **st} for rep, f, _, st in reps}}
    for part in ("train", "valid"):
        own = jsonl(data / f"{part}.jsonl")
        for r in own:  # clean.py's paths are relative to DATA
            u = r["messages"][1]
            head, sep, wav = u["content"].partition("<|startofspeech|>!")
            if not wav.startswith("/"):
                u["content"] = f"{head}{sep}{data}/{wav}"
        own_h = sum(dur(r) for r in own) / 3600
        rows, report[part] = [], {"own_rows": len(own), "own_hours": round(own_h, 2)}
        for rep, f, exact, _ in reps:
            want, got, n = own_h * f / (1 - total), 0.0, 0
            for r in exact:
                if got >= want:
                    break
                if valid_spk(r["speaker"]) != (part == "valid"):
                    continue
                rows.append({"key": f"{rep.name}-{r['id']}", "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": f"{prompt([])}<|startofspeech|>!{rep / r['wav']}<|endofspeech|>"},
                    {"role": "assistant", "content": r["text"]}],
                    "speech_length": int((r["dur_s"] * 1000 - 25) // 10 + 1),
                    "text_length": len(tok.encode(r["text"], add_special_tokens=False).ids)})
                got += r["dur_s"] / 3600; n += 1
            if got < want - 0.01:
                print(f"mix: {rep.name} has {got:.2f} of {want:.2f} h exact-match {part} replay; fetch more", file=sys.stderr)
            report[part][rep.name] = {"rows": n, "hours": round(got, 2)}
        all_h = own_h + sum(v["hours"] for k, v in report[part].items() if isinstance(v, dict))
        report[part]["replay_share"] = round(1 - own_h / all_h, 3) if all_h else 0
        with open(out / f"{part}.jsonl", "w") as fo:
            fo.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in own + rows))
        print(f"mix {part}: {json.dumps(report[part])}", file=sys.stderr)
    (out / "mix-report.json").write_text(json.dumps(report, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--set", required=True, choices=SETS)
    f.add_argument("--out", required=True, type=Path)
    f.add_argument("--archive", help="the corpus archive: URL or a downloaded file (default: openslr)")
    f.add_argument("--per-speaker", type=int, help="default 30 (aishell1), 8 (librispeech)")
    l = sub.add_parser("label")
    l.add_argument("replay", type=Path)
    l.add_argument("--model", type=Path, default=T / "Fun-ASR-Nano-2512")
    l.add_argument("--batch", type=int, default=1)
    l.add_argument("--limit", type=int, help="label only the first N clips (hash order)")
    m = sub.add_parser("mix")
    m.add_argument("data", type=Path, help="clean.py's folder (train.jsonl, valid.jsonl, seg/)")
    m.add_argument("out", type=Path)
    m.add_argument("--replay", action="append", required=True, metavar="REPLAY=FRAC",
                   help="a fetched and labelled folder and its share of the result's hours")
    a = ap.parse_args()
    {"fetch": fetch, "label": label, "mix": mix}[a.cmd](a)


if __name__ == "__main__":
    main()
