"""Export what a tune step consumes, from `dev` takes only: held-out takes never leave for training.

Two formats:
  manifest  train.jsonl and valid.jsonl, asrbench rows {id, wav, ref, lang, dur_s, source} plus `convention`;
  folder    train/ and valid/ holding <name>.wav (a link) and <name>.txt, the takes folder
            recipes/funasr-nano/prepare.py reads, with labels.jsonl giving each file's id and convention.
The label is the take's reference at or above a tier (`--label reference --tier reviewed`, uncertain spans
`[?a|b]` resolved to their best guess), or one engine's output (`--label <engine>`), since a training label may be
a recognizer's text; every label carries its `convention`, who wrote it and how. A take is exported when it is in
`dev`, not excluded by `select`, not flagged cancelled, has readable audio and a label, and, when the speakers step
measured it, is `single`. `train` and `valid` are drawn inside `dev` by whole days (by take when undated).
"""
import json
import os
import re
from collections import Counter
from pathlib import Path

from . import record as R
from . import report as P
from .score import TIERS, best_guess  # TIERS weakest first
from .split import natural, unit_hash


class ExportError(Exception):
    pass


def label_of(row, label, tier):
    """(text, convention) or (None, why)."""
    if label == "reference":
        ref = row.get("reference") or {}
        if not (ref.get("text") or "").strip():
            return None, "no reference"
        if ref.get("tier") not in TIERS or TIERS.index(ref["tier"]) < TIERS.index(tier):
            return None, f"reference below {tier}"
        return best_guess(ref["text"]).strip(), ref.get("convention") or f"reference/{ref['tier']}"
    outs = [o for o in row.get("outputs") or [] if o.get("engine") == label and not o.get("error")
            and (o.get("text") or "").strip()]
    if not outs:
        return None, f"no {label} output"
    o = outs[-1]
    conv = o.get("convention") or "/".join(x for x in (o["engine"], o.get("model"), o.get("kind"),
                                                       o.get("config_sha")) if x)
    return o["text"].strip(), conv


def why_not(row, speakers):
    """Why a take is not exported, or None."""
    if (row.get("split") or {}).get("tag") != "dev":
        return "held out" if (row.get("split") or {}).get("tag") == "heldout" else "no split"
    if (row.get("selection") or {}).get("tag") == "exclude":
        return "excluded by select"
    if "cancelled" in (row.get("flags") or []):
        return "cancelled"
    if not (row.get("source") or {}).get("wav") or (row.get("audio") or {}).get("error"):
        return "no readable audio"
    cls = (row.get("speaker") or {}).get("class")
    if speakers == "single" and cls and cls != "single":
        return f"speaker {cls}"
    return None


def file_name(row):
    """<YYYYMMDD>-<id>, safe for a file name; the day prefix is what prepare.py reads."""
    n = re.sub(r"[^A-Za-z0-9._-]+", "_", natural(row["id"])).strip("_")
    day = ((row.get("source") or {}).get("day") or "").replace("-", "")
    return n if not day or n.startswith(day) else f"{day}-{row['id'].split(':', 1)[0]}-{n}"


def export(cfg, fmt="manifest", label="reference", tier="reviewed", valid=0.1, out=None, speakers="single"):
    if fmt not in ("manifest", "folder"):
        raise ExportError(f"format must be manifest or folder: {fmt!r}")
    if tier not in TIERS:
        raise ExportError(f"tier must be one of {', '.join(TIERS)}: {tier!r}")
    data = Path(cfg["profile"]["data"])
    out = Path(out) if out else data / "exports" / (f"{label}-{tier}" if label == "reference" else label)
    if out.exists() and any(out.iterdir()):
        raise ExportError(f"{out} is not empty; name another --out")
    salt = cfg["split"]["salt"]
    rows, skipped = [], Counter()
    for row in R.load(data).values():
        why = why_not(row, speakers)
        text, conv = (None, why) if why else label_of(row, label, tier)
        if text is None:
            skipped[conv] += 1
            continue
        key = (row.get("source") or {}).get("day") or natural(row["id"])
        part = "valid" if unit_hash(f"{salt}:valid", key) < valid else "train"
        assert (row.get("split") or {}).get("tag") == "dev"  # held-out never leaves
        rows.append((row, text, conv, part))
    out.mkdir(parents=True, mode=0o700, exist_ok=True)
    if fmt == "manifest":
        files = {p: open(out / f"{p}.jsonl", "w", encoding="utf-8") for p in ("train", "valid")}
        for row, text, conv, part in rows:
            files[part].write(json.dumps({"id": row["id"], "wav": row["source"]["wav"], "ref": text,
                                          "lang": (row.get("lang") or {}).get("tag"), "dur_s": P.dur(row),
                                          "source": P.kind(row), "convention": conv}, ensure_ascii=False) + "\n")
        for f in files.values():
            f.close()
    else:
        with open(out / "labels.jsonl", "w", encoding="utf-8") as lab:
            for row, text, conv, part in rows:
                d = out / part
                d.mkdir(exist_ok=True, mode=0o700)
                name = file_name(row)
                os.symlink(os.path.abspath(row["source"]["wav"]), d / f"{name}.wav")
                (d / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
                lab.write(json.dumps({"name": name, "id": row["id"], "split": part, "convention": conv},
                                     ensure_ascii=False) + "\n")
    parts = Counter(p for *_, p in rows)
    summary = {"format": fmt, "label": label, "tier": tier if label == "reference" else None, "valid": valid,
               "salt": salt, "out": str(out), "train": parts["train"], "valid_takes": parts["valid"],
               "hours": round(P.hours([r for r, *_ in rows]), 3),
               "conventions": dict(Counter(c for _, _, c, _ in rows)), "skipped": dict(skipped)}
    (out / "export.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    for p in out.rglob("*"):
        if p.is_file() and not p.is_symlink():
            os.chmod(p, 0o600)
    return summary
