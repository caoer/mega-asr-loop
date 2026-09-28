#!/usr/bin/env python3
"""Turn a Spokenly History folder into a JSONL manifest with frozen splits.

    python3 scripts/spokenly/extract.py [--history DIR] [--out DIR]
    python3 scripts/spokenly/extract.py --stats MANIFEST

Python 3 stdlib only. See scripts/spokenly/README.md for the row schema and
the split rules.
"""
import argparse
import array
import datetime
import hashlib
import json
import math
import os
import re
import sys
import wave
from collections import Counter

DEFAULT_HISTORY = "~/Library/Application Support/Spokenly/History"
DEFAULT_OUT = "~/.local/share/mega-asr/corpora/spokenly"

# Split constants. Changing any of them moves clips across splits: bump the
# salt's version and treat the result as a new corpus.
SPLIT_SALT = "spokenly-split-v1"
TEST_FRACTION = 0.20
EVAL_SALT = "spokenly-eval-v1"
# Share of each test stratum (language, length bucket) sampled into eval-subset.
EVAL_RATE = {
    "zh": {"short": 1.0, "medium": 1.0, "long": 1.0, "xlong": 1.0},
    "en": {"short": 1.0, "medium": 0.5, "long": 0.3, "xlong": 0.6},
    "mixed": {"short": 1.0, "medium": 0.45, "long": 0.35, "xlong": 1.0},
}
EVAL_MAX_S = 600.0
LENGTH_BUCKETS = [(8.0, "short"), (30.0, "medium"), (120.0, "long"), (math.inf, "xlong")]

# Transcript rate sanity (han characters + latin words per second).
RATE_MAX = 12.0
RATE_MIN = 0.15
RATE_MIN_DURATION = 20.0

APPLE_EPOCH = datetime.datetime(2001, 1, 1, tzinfo=datetime.timezone.utc)
HAN = re.compile(r"[㐀-鿿豈-﫿]")
LATIN_WORD = re.compile(r"[A-Za-z]+")


def unit_hash(salt, key):
    h = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def length_bucket(seconds):
    for limit, name in LENGTH_BUCKETS:
        if seconds < limit:
            return name


def language(text):
    han = len(HAN.findall(text))
    lat = len(LATIN_WORD.findall(text))
    if han and lat:
        return "mixed"
    if han:
        return "zh"
    if lat:
        return "en"
    return "none"


def text_units(text):
    return len(HAN.findall(text)) + len(LATIN_WORD.findall(text))


def join_segments(segments):
    out = ""
    for seg in segments:
        t = seg.get("text", "")
        if out and t and out[-1].isascii() and out[-1].isalnum() and t[0].isascii() and t[0].isalnum():
            out += " "
        out += t
    return out.strip()


def wav_info(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def voiced_seconds(path, threshold_dbfs=-40.0, frame_ms=30):
    """Seconds of 30 ms frames above threshold_dbfs (16-bit mono WAV)."""
    with wave.open(path) as w:
        rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
        if width != 2 or channels != 1:
            return None
        pcm = array.array("h", w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        pcm.byteswap()
    n = rate * frame_ms // 1000
    floor = (32768.0**2) * 10 ** (threshold_dbfs / 10)
    active = sum(1 for i in range(0, len(pcm) - n + 1, n) if sum(x * x for x in pcm[i : i + n]) / n > floor)
    return round(active * frame_ms / 1000, 2)


def local_iso(apple_seconds):
    return (APPLE_EPOCH + datetime.timedelta(seconds=apple_seconds)).astimezone().isoformat(timespec="seconds")


def dictation_row(date, rec, wav_path):
    success = rec["content"]["dictation"]["_0"]["success"]["_0"]
    result = success["result"]
    data = result["transcriptionData"]
    stages = success.get("stages", [])
    text = join_segments(data.get("segments", []))
    claimed = result.get("audioFile", {}).get("duration")
    row = {
        "id": rec["id"],
        "kind": "dictation",
        "date": date,
        "created": local_iso(rec["creationDate"]),
        "audio": wav_path,
        "duration_s": None,
        "model": data.get("modelId"),
        "text": text,
        "text_post": None,
        "post_stages": [s["kind"] for s in stages],
        "lang": language(text),
        "usable": False,
        "reason": None,
        "split": None,
        "eval_subset": False,
    }
    if not os.path.exists(wav_path):
        row["reason"] = "audio_missing"
        return row
    try:
        row["duration_s"] = round(wav_info(wav_path), 3)
    except (wave.Error, EOFError) as e:
        row["reason"] = f"audio_unreadable: {e}"
        return row
    if claimed is not None and abs(claimed - row["duration_s"]) > 1.0:
        row["duration_claimed_s"] = claimed
    if stages and stages[-1]["text"].strip() != text:
        row["text_post"] = stages[-1]["text"].strip()
    if not text:
        # A recording that never reached the model carries no stages and no
        # transcriptionDuration: Spokenly logs these as cancelRecording
        # (cancel shortcut, cancel button, silent mic, too short).
        ran = bool(stages) or result.get("transcriptionDuration") is not None
        row["reason"] = "empty_transcript" if ran else "cancelled"
        row["voiced_s"] = voiced_seconds(wav_path)
        return row
    rate = text_units(text) / max(row["duration_s"], 0.1)
    if rate > RATE_MAX:
        row["reason"] = f"rate_high: {rate:.1f} units/s"
    elif row["duration_s"] >= RATE_MIN_DURATION and rate < RATE_MIN:
        row["reason"] = f"rate_low: {rate:.2f} units/s"
    else:
        row["usable"], row["reason"] = True, "ok"
    return row


def file_row(date, rec):
    ft = rec["content"]["fileTranscription"]["_0"]
    state = ft.get("state", {})
    done = state.get("completed", {}).get("_0", {})
    url = ft.get("audioFile", {}).get("fileBookmark", {}).get("url", "")
    audio = None
    if url.startswith("file://"):
        from urllib.parse import unquote, urlparse

        audio = unquote(urlparse(url).path)
    text = join_segments(done.get("segments", []))
    return {
        "id": rec["id"],
        "kind": "file",
        "date": date,
        "created": local_iso(rec["creationDate"]),
        "audio": audio,
        "duration_s": ft.get("audioFile", {}).get("duration"),
        "model": done.get("modelId"),
        "text": text,
        "text_post": None,
        "post_stages": [],
        "lang": language(text),
        "usable": False,
        "reason": "file_transcription" if done else "file_transcription_failed",
        "split": None,
        "eval_subset": False,
        "meeting": bool(ft.get("isMeetingRecording")),
        "speakers": len({s.get("speakerId") for s in done.get("segments", []) if s.get("speakerId") is not None}),
    }


def assign_splits(row):
    if row["kind"] != "dictation":
        return
    # The whole calendar day goes to one side, so a re-dictation minutes after
    # a cancelled or bad take cannot straddle train and test.
    row["split"] = "test" if unit_hash(SPLIT_SALT, row["date"]) < TEST_FRACTION else "train"
    if row["split"] == "test" and row["usable"] and row["lang"] in EVAL_RATE and row["duration_s"] < EVAL_MAX_S:
        rate = EVAL_RATE[row["lang"]][length_bucket(row["duration_s"])]
        row["eval_subset"] = unit_hash(EVAL_SALT, row["id"]) < rate


def extract(history):
    rows = []
    for date in sorted(os.listdir(history)):
        day = os.path.join(history, date)
        if not os.path.isdir(day):
            continue
        for name in sorted(os.listdir(day)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(day, name)
            with open(path) as f:
                rec = json.load(f)
            content = rec.get("content", {})
            if "dictation" in content:
                row = dictation_row(date, rec, path[:-5] + ".wav")
            elif "fileTranscription" in content:
                row = file_row(date, rec)
            else:
                continue
            assign_splits(row)
            rows.append(row)
    return rows


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(p * (len(s) - 1)))], 1)


def inventory(rows):
    dic = [r for r in rows if r["kind"] == "dictation"]
    use = [r for r in dic if r["usable"]]
    hours = lambda rs: round(sum(r["duration_s"] or 0 for r in rs) / 3600, 2)
    durs = [r["duration_s"] for r in use]
    inv = {
        "clips": len(rows),
        "dictations": len(dic),
        "file_transcriptions": len(rows) - len(dic),
        "dictation_hours": hours(dic),
        "dictation_hours_claimed": round(sum(r.get("duration_claimed_s", r["duration_s"] or 0) for r in dic) / 3600, 2),
        "duration_outliers": sorted(
            ({"id": r["id"], "claimed_s": r["duration_claimed_s"], "wav_s": r["duration_s"]} for r in dic if "duration_claimed_s" in r),
            key=lambda x: -x["claimed_s"],
        ),
        "date_range": [min(r["date"] for r in rows), max(r["date"] for r in rows)] if rows else None,
        "days": len({r["date"] for r in dic}),
        "reasons": dict(Counter(r["reason"].split(":")[0] for r in dic).most_common()),
        "usable": len(use),
        "usable_hours": hours(use),
        "usable_lang": dict(Counter(r["lang"] for r in use).most_common()),
        "usable_duration_pcts": {p: pct(durs, p / 100) for p in (10, 25, 50, 75, 90, 99)},
        "usable_length_buckets": dict(Counter(length_bucket(d) for d in durs)),
        "models": {m: {"clips": n, "usable": sum(1 for r in use if r["model"] == m), "hours": hours([r for r in dic if r["model"] == m])}
                   for m, n in Counter(r["model"] for r in dic).most_common()},
        "empty": {
            "by_reason": dict(Counter(r["reason"] for r in dic if r["reason"] in ("cancelled", "empty_transcript"))),
            "voiced": dict(Counter(
                ("silent <0.3s" if r["voiced_s"] < 0.3 else "brief 0.3-1.5s" if r["voiced_s"] < 1.5 else "speech >=1.5s")
                for r in dic if r.get("voiced_s") is not None)),
        },
        "splits": {},
    }
    for name, sel in (("train", lambda r: r["split"] == "train"), ("test", lambda r: r["split"] == "test"), ("eval-subset", lambda r: r["eval_subset"])):
        rs = [r for r in use if sel(r)]
        inv["splits"][name] = {
            "clips": len(rs),
            "hours": hours(rs),
            "days": len({r["date"] for r in rs}),
            "by_lang": {l: {"clips": len(g), "hours": hours(g)} for l in ("zh", "en", "mixed", "none") if (g := [r for r in rs if r["lang"] == l])},
        }
    ev = [r for r in use if r["eval_subset"]]
    inv["splits"]["eval-subset"]["strata"] = {f"{l}/{b}": n for (l, b), n in sorted(Counter((r["lang"], length_bucket(r["duration_s"])) for r in ev).items())}
    return inv


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", default=DEFAULT_HISTORY, help=f"Spokenly History dir (default {DEFAULT_HISTORY})")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"output dir (default {DEFAULT_OUT})")
    ap.add_argument("--stats", metavar="MANIFEST", help="print the inventory of an existing manifest.jsonl and exit")
    args = ap.parse_args()

    if args.stats:
        with open(os.path.expanduser(args.stats)) as f:
            rows = [json.loads(line) for line in f]
        print(json.dumps(inventory(rows), indent=2, ensure_ascii=False))
        return

    history, out = os.path.expanduser(args.history), os.path.expanduser(args.out)
    rows = extract(history)
    os.makedirs(out, mode=0o700, exist_ok=True)
    write_jsonl(os.path.join(out, "manifest.jsonl"), rows)
    use = [r for r in rows if r["usable"]]
    write_jsonl(os.path.join(out, "train.jsonl"), [r for r in use if r["split"] == "train"])
    write_jsonl(os.path.join(out, "test.jsonl"), [r for r in use if r["split"] == "test"])
    write_jsonl(os.path.join(out, "eval-subset.jsonl"), [r for r in use if r["eval_subset"]])
    inv = inventory(rows)
    with open(os.path.join(out, "inventory.json"), "w") as f:
        json.dump(inv, f, indent=2, ensure_ascii=False)
    s = inv["splits"]
    print(f"{inv['clips']} clips ({inv['usable']} usable, {inv['usable_hours']} h) -> {out}")
    print(f"train {s['train']['clips']} / test {s['test']['clips']} / eval-subset {s['eval-subset']['clips']}")


if __name__ == "__main__":
    main()
