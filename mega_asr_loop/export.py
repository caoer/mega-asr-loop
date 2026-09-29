"""Export what a tune step consumes, from `dev` takes only: held-out takes never leave for training.

Two formats:
  manifest  train.jsonl and valid.jsonl, asrbench rows {id, wav, ref, lang, dur_s, source} plus `convention` and
            `label` (the label row's id);
  folder    train/ and valid/ holding <name>.wav (a link) and <name>.txt, the takes folder
            recipes/funasr-nano/prepare.py reads, with labels.jsonl giving each file's id, convention, label id and
            the take's store segments.
The label is read from labels.jsonl (docs/dataset.md § Resolve): `--label reference --tier T` walks each take's
labels from its strongest at or above T (`engine` included) through the passes the run names (`--pass`, none by
default: the plain label); `--label <engine>` names that engine's newest output as the training label, stored as an
`engine` label row first. `--family F` names the family of the model the export trains: a `consensus` label that
family wrote is left out, so a model never trains on its own agreement. Uncertain spans `[?a|b]` are resolved to
their best guess. The run's decisions (those of its passes) apply: a take a decision drops is left out, and so is
a dropped segment.

A take's store segments (live, of its current audio) ride along in the folder export, each with its own label when
one exists: a derived row of a listed pass that derives from the take's label (a relabelled slice), or a segment's
own root label. When a take has any segment label or dropped segment, it goes by segments: the ones with a label
are exported with it, the rest are left out and counted per category (`segments_left_out`), and a take left with
none is skipped. Otherwise the recipe slices the take's text over all its segments.

A take is exported when it is in `dev`, not excluded by `select`, not flagged cancelled, has readable audio and a
label, and, when the speakers step measured it, is `single`. `train` and `valid` are drawn inside `dev` by whole
days (by take when undated). export.json lists every label id and decision id the export used.
"""
import json
import os
import re
from collections import Counter
from pathlib import Path

from . import labels as L
from . import record as R
from . import report as P
from .score import best_guess
from .split import natural, unit_hash


class ExportError(Exception):
    pass


def own_consensus(lab, family):
    """Is this a `consensus` label written from an output of `family`?"""
    return bool(family) and lab.get("tier") == "consensus" and (lab.get("provenance") or {}).get("family") == family


def take_label(row, rows, label, tier, passes, family=None):
    """(label row, None) or (None, why) for one take; `rows` are its take-unit labels."""
    rows = [r for r in rows if not own_consensus(r, family)]
    if label != "reference":
        lab = L.output_label(row, label)
        if lab is None:
            return None, f"no {label} output"
        same = [r for r in rows if r["tier"] == "engine" and not r.get("derived_from") and r["text"] == lab["text"]
                and (r.get("provenance") or {}).get("engine") == label]  # the source already recorded it as a label
        return (max(same, key=lambda r: (r.get("at") or "", r["id"])) if same else lab), None
    lab = L.resolve(rows, tier, passes)
    if lab is not None and lab["text"].strip():
        return lab, None
    return None, "no reference" if not any((r.get("text") or "").strip() for r in rows) else f"reference below {tier}"


def convention(lab):
    return lab.get("convention") or f"reference/{lab['tier']}"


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


def live_segments(segments, takes):
    """{take id: its live segments of its current audio, in order}."""
    out = {}
    for sg in segments.values():
        t = takes.get(sg["take"])
        sha = ((t or {}).get("audio") or {}).get("sha256") or ""
        if t and not sg.get("superseded") and sg["id"].rsplit("#", 3)[2] == sha[:8]:
            out.setdefault(sg["take"], []).append(sg)
    return {k: sorted(v, key=lambda x: x["n"]) for k, v in out.items()}


def export(cfg, fmt="manifest", label="reference", tier="reviewed", valid=0.1, out=None, speakers="single",
           passes=(), family=None):
    if fmt not in ("manifest", "folder"):
        raise ExportError(f"format must be manifest or folder: {fmt!r}")
    if tier not in R.LABEL_TIERS:
        raise ExportError(f"tier must be one of {', '.join(R.LABEL_TIERS)}: {tier!r}")
    passes = list(dict.fromkeys(passes))
    data = Path(cfg["profile"]["data"])
    out = Path(out) if out else data / "exports" / (f"{label}-{tier}" if label == "reference" else label)
    if out.exists() and any(out.iterdir()):
        raise ExportError(f"{out} is not empty; name another --out")
    salt = cfg["split"]["salt"]
    takes, labels = R.load(data), R.load_labels(data)
    by_take, by_seg = L.by_target(labels, unit="take"), L.by_target(labels, unit="segment")
    drops = {}
    for d in R.load_decisions(data).values():
        if d["pass"] in passes and d["kind"] == "drop":
            drops.setdefault(d["target"], d)
    live = live_segments(R.load_segments(data), takes)
    rows, skipped, new_labels, used_dec = [], Counter(), [], []
    kept_cat, left_out = Counter(), Counter()
    for row in takes.values():
        why = why_not(row, speakers)
        lab = None
        if not why:
            lab, why = take_label(row, by_take.get(row["id"], []), label, tier, passes, family)
        if not why and row["id"] in drops:
            why = f"dropped by {drops[row['id']]['pass']}"
            used_dec.append(drops[row["id"]]["id"])
        segs, gone = [], Counter()
        if not why:
            ch = L.chain(labels, lab)
            own = {sg["id"]: (None if sg["id"] in drops else
                              L.segment_label(by_seg.get(sg["id"], []), ch, tier, passes))
                   for sg in live.get(row["id"], [])}
            by_segments = any(v is not None for v in own.values()) or any(i in drops for i in own)
            for sg in live.get(row["id"], []):
                if sg["id"] in drops:
                    used_dec.append(drops[sg["id"]]["id"])
                    gone[f"{sg['category']}: dropped"] += 1
                    continue
                sl = own[sg["id"]]
                if by_segments and sl is None:
                    gone[f"{sg['category']}: no label at {tier}"] += 1
                    continue
                segs.append({"id": sg["id"], "n": sg["n"], "category": sg["category"], "start_s": sg["start_s"],
                             "end_s": sg["end_s"], "wav": sg["wav"],
                             **({"label": sl["id"], "text": best_guess(sl["text"]).strip()} if sl else {})})
            if by_segments and not segs:
                why = "no segment left"
        if why:
            skipped[why] += 1
            continue
        left_out.update(gone)
        kept_cat.update(sg["category"] for sg in segs)
        if lab["id"] not in labels:
            new_labels.append(lab)
        text = best_guess(lab["text"]).strip()
        if len(segs) == 1 and segs[0]["category"] == "whole" and segs[0].get("text"):
            text = segs[0]["text"]  # the whole take's own label: a relabel of the take is its text
        key = (row.get("source") or {}).get("day") or natural(row["id"])
        part = "valid" if unit_hash(f"{salt}:valid", key) < valid else "train"
        assert (row.get("split") or {}).get("tag") == "dev"  # held-out never leaves
        rows.append((row, text, lab, segs, part))
    if new_labels:
        R.append_labels(data, new_labels)
    out.mkdir(parents=True, mode=0o700, exist_ok=True)
    if fmt == "manifest":
        files = {p: open(out / f"{p}.jsonl", "w", encoding="utf-8") for p in ("train", "valid")}
        for row, text, lab, segs, part in rows:
            files[part].write(json.dumps({"id": row["id"], "wav": row["source"]["wav"], "ref": text,
                                          "lang": (row.get("lang") or {}).get("tag"), "dur_s": P.dur(row),
                                          "source": P.kind(row), "convention": convention(lab), "label": lab["id"]},
                                         ensure_ascii=False) + "\n")
        for f in files.values():
            f.close()
    else:
        with open(out / "labels.jsonl", "w", encoding="utf-8") as fh:
            for row, text, lab, segs, part in rows:
                d = out / part
                d.mkdir(exist_ok=True, mode=0o700)
                name = file_name(row)
                os.symlink(os.path.abspath(row["source"]["wav"]), d / f"{name}.wav")
                (d / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
                fh.write(json.dumps({"name": name, "id": row["id"], "split": part, "convention": convention(lab),
                                     "label": lab["id"], "segments": segs}, ensure_ascii=False) + "\n")
    parts = Counter(p for *_, p in rows)
    ids = [lab["id"] for _, _, lab, _, _ in rows] + [sg["label"] for *_, segs, _ in rows for sg in segs
                                                    if sg.get("label")]
    summary = {"format": fmt, "label": label, "tier": tier if label == "reference" else None, "passes": passes,
               "family": family,
               "valid": valid, "salt": salt, "out": str(out), "train": parts["train"],
               "valid_takes": parts["valid"], "hours": round(P.hours([r for r, *_ in rows]), 3),
               "conventions": dict(Counter(convention(lab) for _, _, lab, _, _ in rows)), "skipped": dict(skipped),
               "segments": dict(kept_cat), "segments_left_out": dict(left_out),
               "labels": list(dict.fromkeys(ids)), "decisions": list(dict.fromkeys(used_dec))}
    (out / "export.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    for p in out.rglob("*"):
        if p.is_file() and not p.is_symlink():
            os.chmod(p, 0o600)
    return summary
