"""A plain folder: `<name>.wav` (or FLAC, M4A, MP3) with an optional `<name>.txt`, read recursively.

The id is `dir:<name>`, the path under the folder without its extension. A `YYYYMMDD` name prefix (optionally
`-HHMMSS`) is the day and the start time; without one both are unknown. A file that is not 16 kHz mono PCM16 WAV
is converted with ffmpeg into `<data>/audio/dir/`, metadata dropped and bit-exact, and the copy is what the loop
measures and decodes. The text, when `text = true`, is a recorded output by the user; with labels_are_truth it is
also the reference, tier `label`.
"""
import datetime
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import audio_facts, wav_info

AUDIO_EXT = (".wav", ".flac", ".m4a", ".mp3")
DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})(?:[-_T ]?(\d{2})(\d{2})(\d{2}))?(?!\d)")


def when(name):
    """(day, recorded_at) from a YYYYMMDD[-HHMMSS] prefix of the file name, else (None, None)."""
    m = DATE_RE.match(name)
    if not m:
        return None, None
    y, mo, d, hh, mm, ss = m.groups()
    try:
        day = datetime.date(int(y), int(mo), int(d))
        if hh is None:
            return day.isoformat(), None
        t = datetime.datetime(int(y), int(mo), int(d), int(hh), int(mm), int(ss)).astimezone()
    except ValueError:
        return None, None
    return day.isoformat(), t.isoformat(timespec="seconds")


def _is_canonical(path):
    try:
        i = wav_info(path)
    except (OSError, ValueError):
        return False
    return (i["sr"], i["channels"], i["bits"]) == (16000, 1, 16)


def to_16k(src, dst):
    """Convert to 16 kHz mono PCM16 WAV with no metadata, reusing a copy newer than its source. Returns an error
    string, or None."""
    if os.path.isfile(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        return None
    if not shutil.which("ffmpeg"):
        return "ffmpeg is not installed; it converts non-16 kHz-mono audio"
    os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
    tmp = dst + ".part.wav"
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", "-map_metadata", "-1", "-bitexact", tmp], capture_output=True, text=True)
    if p.returncode:
        if os.path.exists(tmp):
            os.unlink(tmp)
        return f"ffmpeg failed: {p.stderr.strip()[-200:]}"
    os.chmod(tmp, 0o600)
    os.replace(tmp, dst)
    return None


def rows(src, cfg, known, labels_are_truth=False, workers=None):
    root = Path(src["path"])
    if not root.is_dir():
        return [], [f"folder not found: {root}"]
    out, notes = [], []
    conv_root = Path(cfg["profile"]["data"]) / "audio" / "dir"
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith(".") or not fn.lower().endswith(AUDIO_EXT):
                continue
            f = Path(dirpath) / fn
            name = f.relative_to(root).with_suffix("").as_posix()
            rid = f"dir:{name}"
            row = {"id": rid, "device": {"known": False}, "flags": []}
            wav = str(f)
            if not _is_canonical(f):
                wav = str(conv_root / (name + ".wav"))
                err = to_16k(str(f), wav)
                if err:
                    notes.append(f"{rid}: {err}")
                    row["audio"] = {"error": err}
                    wav = None
            if wav:
                row["audio"] = audio_facts(wav, known.get(rid))
            day, at = when(f.name)
            files_ = {"audio": str(f)}
            txt = f.with_suffix(".txt")
            if src["text"] and txt.is_file():
                files_["txt"] = str(txt)
                text = txt.read_text(encoding="utf-8", errors="replace").strip()
                row["outputs"] = [{"engine": "user", "model": None, "kind": "recorded", "path": None,
                                   "config_sha": None, "text": text, "text_raw": text, "convention": "user"}]
                if labels_are_truth and text:
                    row["reference"] = {"text": text, "uncertain": [], "tier": "label", "convention": "user",
                                        "batch": None, "reviewed": False, "agreement": None}
            row["source"] = {"kind": "folder", "wav": wav, "day": day, "recorded_at": at, "files": files_}
            out.append(row)
    return out, notes
