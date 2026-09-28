"""The conversation link: which agent-transcript turn a take's delivered text went into, and whether the user edited
it before sending (a pre-send edit is evidence of what was meant, tier `edit`).

It reads Claude Code transcripts (`**/*.jsonl` under each directory the profile names), human turns only: a main-chain
user turn whose origin is human or whose prompt was typed, and queue enqueues, never a tool result, a sidechain,
a meta turn or a `<...>` command. A take matches the turn that holds its normalized text (exact), or failing that
the turn whose best contiguous span covers it at 0.9 (under 20 characters) or 0.8 (fuzzy, which means edited),
from the take's start to three hours after it (ten minutes for a take of six characters or fewer).
"""
import datetime
import difflib
import json
import os
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WINDOW = datetime.timedelta(hours=3)
SHORT_WINDOW = datetime.timedelta(minutes=10)
PREV_TAIL = 600


def norm(s):
    return "".join(ch for ch in unicodedata.normalize("NFKC", s or "").lower() if ch.isalnum())


def norm_map(s):
    """The normalized text and, for each of its characters, the index of the original character it came from."""
    chars, idx = [], []
    for i, ch in enumerate(s or ""):
        for c in unicodedata.normalize("NFKC", ch).lower():
            if c.isalnum():
                chars.append(c)
                idx.append(i)
    return "".join(chars), idx


def cover(a, b):
    """Similarity of a to its best contiguous span in b (a span at most 1.3x a), and that span."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    bl = [x for x in sm.get_matching_blocks() if x.size]
    best = (0.0, (0, 0))
    for k in range(len(bl)):
        lo = bl[k].b
        m, hi = 0, lo
        for x in bl[k:]:
            if x.b + x.size - lo > 1.3 * len(a) + 4:
                break
            m += x.size
            hi = x.b + x.size
        sc = 2 * m / (len(a) + (hi - lo))
        if sc > best[0]:
            best = (sc, (lo, hi))
    return best


def _utc(ts):
    return datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _text_of(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
            return None
        t = [b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(t) if t else None
    return None


def scan(args):
    """Human turns in one transcript file between lo and hi (ISO UTC strings)."""
    path, root, lo, hi = args
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"type":"user"' not in line and '"operation":"enqueue"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                ts = d.get("timestamp") or ""
                if not (lo <= ts <= hi):
                    continue
                rel = os.path.relpath(path, root)
                if d.get("type") == "queue-operation":
                    c = d.get("content")
                    if d.get("operation") == "enqueue" and isinstance(c, str) and not c.lstrip().startswith("<"):
                        out.append({"file": rel, "root": root, "uuid": None, "ts": ts, "text": c,
                                    "prompt_source": "enqueue", "human": True})
                    continue
                if d.get("type") != "user" or d.get("isSidechain") or d.get("isMeta"):
                    continue
                t = _text_of((d.get("message") or {}).get("content"))
                if not t or t.lstrip().startswith("<"):
                    continue
                o = d.get("origin") if isinstance(d.get("origin"), dict) else {}
                human = o.get("kind") == "human" or d.get("promptSource") == "typed"
                if human:
                    out.append({"file": rel, "root": root, "uuid": d.get("uuid"), "ts": ts, "text": t,
                                "prompt_source": d.get("promptSource"), "human": True})
    except OSError:
        pass
    return out


def turns(dirs, lo, hi, workers=None):
    """Every human turn in the transcripts under `dirs` between the aware datetimes lo and hi, sorted by time."""
    lo_s = lo.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    hi_s = (hi + datetime.timedelta(seconds=1)).astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    jobs = []
    for d in dirs:
        for p in Path(d).rglob("*.jsonl"):
            if p.stat().st_mtime >= lo.timestamp():  # a file last written before the first take holds no later turn
                jobs.append((str(p), d, lo_s, hi_s))
    workers = workers or min(8, os.cpu_count() or 1)
    if workers > 1 and len(jobs) > 64:
        with ProcessPoolExecutor(workers) as ex:
            found = [t for rows in ex.map(scan, jobs, chunksize=16) for t in rows]
    else:
        found = [t for j in jobs for t in scan(j)]
    for t in found:
        t["at"] = _utc(t["ts"])
        t["n"] = norm(t["text"])
    found.sort(key=lambda t: t["at"])
    return found


def _prev_assistant(path, before_ts):
    """The last main-chain assistant text before a turn, in the same file."""
    prev = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"type":"assistant"' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") != "assistant" or d.get("isSidechain"):
                continue
            ts = d.get("timestamp") or ""
            c = (d.get("message") or {}).get("content")
            if isinstance(c, list) and ts < before_ts:
                tx = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text").strip()
                if tx and (prev is None or ts >= prev[0]):
                    prev = (ts, tx)
    return prev[1] if prev else None


def match(text, start, dur_s, found):
    """The link for one take: {status, ...}; status is matched, unmatched or no-text."""
    a = norm(text)
    if not a:
        return {"status": "no-text"}
    short = len(a) <= 6
    hi = start + datetime.timedelta(seconds=dur_s) + (SHORT_WINDOW if short else WINDOW)
    best = None
    for t in found:
        if t["at"] < start:
            continue
        if t["at"] > hi:
            break
        if not t["n"]:
            continue
        if a in t["n"]:
            if short and len(t["n"]) > 3 * len(a):
                continue
            sc, kind = 1.0, "exact"
        else:
            if short or len(set(a) & set(t["n"])) < 0.6 * len(set(a)):
                continue
            sc, _ = cover(a, t["n"])
            kind = "fuzzy"
            if sc < (0.9 if len(a) < 20 else 0.8):
                continue
        key = (sc, -t["at"].timestamp())
        if best is None or key > best[0]:
            best = (key, t, kind)
    if not best:
        return {"status": "unmatched"}
    (sc, _), t, kind = best
    tn, idx = norm_map(t["text"])
    b0 = tn.find(a) if kind == "exact" else -1
    if b0 >= 0:
        b1 = b0 + len(a)
    else:
        _, (b0, b1) = cover(a, tn)
    whole = a == tn
    span = t["text"].strip() if whole or b1 <= b0 else t["text"][idx[b0]:idx[b1 - 1] + 1]
    return {"status": "matched", "kind": kind, "score": round(sc, 3), "file": t["file"], "uuid": t["uuid"],
            "turn_ts": t["ts"], "prompt_source": t["prompt_source"],
            "lag_s": round((t["at"] - start).total_seconds() - dur_s, 1),
            "whole_turn": whole, "edited": kind == "fuzzy", "sent_text": t["text"], "sent_span": span,
            "_path": os.path.join(t["root"], t["file"])}


def link(takes, dirs, workers=None):
    """{take id: link} for takes [(id, delivered text, aware start, dur_s)]."""
    takes = [t for t in takes if t[2] is not None]
    if not takes or not dirs:
        return {}
    lo = min(t[2] for t in takes)
    hi = max(t[2] + datetime.timedelta(seconds=t[3] or 0) for t in takes) + WINDOW
    found = turns(dirs, lo, hi, workers)
    out = {tid: match(text, start, dur or 0, found) for tid, text, start, dur in takes}
    for r in out.values():
        if r["status"] == "matched":
            prev = _prev_assistant(r.pop("_path"), r["turn_ts"])
            r["prev_turn"] = prev[-PREV_TAIL:] if prev else None
    return out
