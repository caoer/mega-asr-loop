"""Spokenly's History folder, read by spokenly_extract.py (mega-asr's scripts/spokenly/extract.py, verbatim).

One row per dictation, `sp:<uuid>`; file and meeting transcriptions are skipped. The History label is a recorded
output keyed by its `modelId`. Spokenly writes no device record, so the device is unknown. Its JSON duration can be
off by hours, so the duration comes from the WAV header and a mismatch is flagged. `created` is when the clip
ended, so the start is `created - dur_s`. A clip with empty text that never reached a model is `cancelled`.
"""
import datetime
import os

from . import audio_facts
from . import spokenly_extract as X

FLAG = {"cancelled": "cancelled", "empty_transcript": "empty", "rate_high": "rate-high", "rate_low": "rate-low"}


def rows(src, cfg, known, labels_are_truth=False, workers=None):
    hist = src["history"]
    if not os.path.isdir(hist):
        return [], [f"history not found: {hist}"]
    out, skipped = [], 0
    for r in X.extract(hist):
        if r["kind"] != "dictation":
            skipped += 1
            continue
        rid = f"sp:{r['id']}"
        wav = r["audio"] if os.path.isfile(r["audio"]) else None
        audio = audio_facts(wav, known.get(rid)) if wav else {"error": f"audio missing: {r['audio']}"}
        reason = (r["reason"] or "").split(":")[0]
        flags = [FLAG[reason]] if reason in FLAG else []
        if "duration_claimed_s" in r:
            flags.append("duration-mismatch")
        start = None
        if r["created"] and audio.get("dur_s") is not None:
            end = datetime.datetime.fromisoformat(r["created"])
            start = (end - datetime.timedelta(seconds=audio["dur_s"])).isoformat(timespec="seconds")
        source = {"kind": "spokenly", "wav": wav, "day": r["date"], "recorded_at": start, "created": r["created"],
                  "files": {"wav": r["audio"], "json": r["audio"][:-4] + ".json"},
                  "usable": r["usable"], "reason": r["reason"], "text_post": r["text_post"],
                  "post_stages": r["post_stages"]}
        for k in ("duration_claimed_s", "voiced_s"):
            if k in r:
                source[k] = r[k]
        row = {"id": rid, "source": source, "audio": audio, "device": {"known": False}, "flags": flags}
        if reason != "cancelled" and r["model"]:
            row["outputs"] = [{"engine": "spokenly", "model": r["model"], "kind": "recorded", "path": None,
                               "config_sha": None, "text": r["text"], "text_raw": r["text"]}]
        out.append(row)
    return out, ([f"{skipped} file or meeting transcription(s) skipped"] if skipped else [])
