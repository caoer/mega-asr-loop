"""megavoice's utterance store (contract I1 in docs/megavoice.md).

Per take `<ts>.wav` with `<ts>.txt` (delivered text), `<ts>.raw.txt` (the engine's text before corrections),
`<ts>.input.json` (the capture device, every take since mega-asr 6ee558a) and, in compare mode, `<ts>.compare.json`
(every engine's answer). Beside the store, `labels.jsonl` holds the compare panel's labels; a take's last row is
its label. The serve log gives each take's target app (`session: recording <id>[ from <dev>]; target locked:
<app>`) and the engine in force (`serve: asr doubao|funasr ...`, the last serve start before the take; a start,
`serve: pid ...`, that names no engine is a build from before megavoice logged one, when FunASR was its only
engine; a take before any start in the log has an unknown engine). The
device is the take's `.input.json` as written; without one, the log's `from <dev>` (megavoice wrote the device
there before it wrote `.input.json`) gives `{name, record: "serve log"}`; a take with neither is unknown, never
guessed.
"""
import datetime
import json
import os
import re
from pathlib import Path

from . import audio_facts
from . import link as L

STAMP_RE = re.compile(r"^(\d{8}-\d{6})(?:-\d+)?$")
LOG_RE = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)(?:\.\d+)? (.*)$")
TAKE = r"(\d{8}-\d{6}(?:-\d+)?)"
REC_RE = re.compile(rf"^session: recording {TAKE}(?: from (.+?))?(?:; target locked: (.*))?$")
EVENT_RE = re.compile(rf"^session: (cancelled|recovered) {TAKE}\b")
LLM_RE = re.compile(r"\(llm ([^,)]+)")


def read_log(path):
    """({take stamp: {target, cancelled, recovered}}, timeline [[naive local time, engine, funasr llm]])."""
    takes, timeline = {}, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LOG_RE.match(line.rstrip("\n"))
            if not m:
                continue
            t = datetime.datetime.strptime(m.group(1), "%Y/%m/%d %H:%M:%S")
            msg = m.group(2)
            if msg.startswith("serve: pid "):
                timeline.append([t, "funasr", None])  # superseded by this start's own `serve: asr` line, if any
            elif msg.startswith("serve: asr doubao"):
                timeline.append([t, "doubao", None])
            elif msg.startswith(("serve: asr funasr", "serve: asr resident")):
                lm = LLM_RE.search(msg)
                llm = os.path.basename(lm.group(1).strip()) if lm else None
                last = timeline[-1] if timeline else None
                if last and last[1] == "doubao" and last[2] is None and t - last[0] <= datetime.timedelta(minutes=1):
                    last[2] = llm  # the same serve start: funasr is doubao's stand-in
                else:
                    timeline.append([t, "funasr", llm])
            elif (r := REC_RE.match(msg)):
                takes.setdefault(r.group(1), {})["target"] = r.group(3)
                if r.group(2):
                    takes[r.group(1)]["device"] = r.group(2)
            elif (e := EVENT_RE.match(msg)):
                takes.setdefault(e.group(2), {})[e.group(1)] = True
    return takes, timeline


def in_force(timeline, start):
    """(engine, funasr llm) of the last serve start at or before `start`; (None, None) before any."""
    eng = (None, None)
    for t, e, llm in timeline:
        if t > start:
            break
        eng = (e, llm)
    return eng


def read_labels(path):
    """{take stamp: its last label row}."""
    out = {}
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("id"):
                    out[r["id"]] = r
    return out


def _read(p):
    try:
        return p.read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None


def _outputs(comp, txt, raw, eng, llm, recovered):
    def model(e):
        return llm if e == "funasr" else None

    outs = []
    if comp:
        for name, res in (comp.get("engines") or {}).items():
            outs.append({"engine": name, "model": model(name), "kind": "recorded", "path": None, "config_sha": None,
                         "text": res.get("text"), "text_raw": res.get("raw") or None,
                         "latency_ms": res.get("latency_ms"), "error": res.get("error") or None,
                         "at": comp.get("stopped"), "delivered": name == comp.get("delivered_by")})
    if not any(o["delivered"] for o in outs) and (txt is not None or raw is not None):
        e = (comp or {}).get("delivered_by") or ("funasr" if recovered else eng) or "unknown"
        outs.append({"engine": e, "model": model(e), "kind": "recorded", "path": None, "config_sha": None,
                     "text": txt, "text_raw": raw, "delivered": True})
    return outs


def rows(src, cfg, known, labels_are_truth=False, workers=None):
    store = Path(src["store"])
    if not store.is_dir():
        return [], [f"store not found: {store}"]
    notes = []
    logt, timeline = {}, []
    if src["log"]:
        if os.path.isfile(src["log"]):
            logt, timeline = read_log(src["log"])
        else:
            notes.append(f"log not found: {src['log']}")
    labels_path = src["labels"] or str(store.parent / "labels.jsonl")
    labels = read_labels(labels_path)

    out, linkable = [], []
    for wav in sorted(store.glob("*.wav")):
        stamp = wav.name[:-4]
        m = STAMP_RE.match(stamp)
        if not m:
            continue
        rid = f"mv:{stamp}"
        base = store / stamp
        start = datetime.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
        files = {"wav": str(wav)}
        for k, ext in (("txt", ".txt"), ("raw", ".raw.txt"), ("input", ".input.json"), ("compare", ".compare.json")):
            if os.path.isfile(str(base) + ext):
                files[k] = str(base) + ext
        device = {"known": False}
        if "input" in files:
            try:
                device = {**json.loads(Path(files["input"]).read_text(encoding="utf-8")), "known": True}
            except ValueError as e:
                device = {"known": False, "error": f"unreadable .input.json: {e}"}
        comp = None
        if "compare" in files:
            try:
                comp = json.loads(Path(files["compare"]).read_text(encoding="utf-8"))
            except ValueError as e:
                notes.append(f"{rid}: unreadable compare record: {e}")
        txt, raw = _read(Path(str(base) + ".txt")), _read(Path(str(base) + ".raw.txt"))
        lg = logt.get(stamp, {})
        if "input" not in files and lg.get("device"):
            device = {"name": lg["device"], "record": "serve log", "known": True}
        eng, llm = in_force(timeline, start)
        flags = [k for k in ("cancelled", "recovered") if lg.get(k)]
        if txt == "":
            flags.append("empty")
        aware = start.astimezone()
        row = {"id": rid, "audio": audio_facts(str(wav), known.get(rid)), "device": device, "flags": flags,
               "source": {"kind": "megavoice", "wav": str(wav), "day": start.date().isoformat(),
                          "recorded_at": aware.isoformat(timespec="seconds"), "files": files},
               "outputs": _outputs(comp, txt, raw, eng, llm, lg.get("recovered")),
               "context": {"target": lg.get("target")}}
        lab = labels.get(stamp)
        if lab and lab.get("label_source") != "cleared":
            if lab.get("ref"):
                row["reference"] = {"text": lab["ref"], "uncertain": [], "tier": "label", "convention": "user",
                                    "batch": None, "reviewed": False, "agreement": None,
                                    "labeled_at": lab.get("labeled_at"), "label_source": lab.get("label_source"),
                                    "correct": lab.get("correct") or []}
            if lab.get("note"):
                row["source"]["label_note"] = lab["note"]
        out.append(row)
        linkable.append((rid, txt, aware, row["audio"].get("dur_s")))

    if src["transcripts"]:
        dirs = [d for d in src["transcripts"] if os.path.isdir(d)]
        missing = [d for d in src["transcripts"] if d not in dirs]
        notes += [f"transcripts not found: {d}" for d in missing]
        links = L.link(linkable, dirs, workers) if dirs else {}
        for row in out:
            lk = links.get(row["id"])
            if lk is None:
                row["context"]["link"] = {"status": "unavailable", "reason": "no transcripts readable"}
                continue
            ctx = row["context"]
            ctx["link"] = {k: lk[k] for k in ("status", "kind", "score", "file", "uuid", "turn_ts", "prompt_source",
                                              "lag_s", "whole_turn") if k in lk}
            if lk["status"] == "matched":
                ctx.update(sent_text=lk["sent_text"], edited=lk["edited"], prev_turn=lk["prev_turn"])
                if lk["edited"] and "reference" not in row:
                    row["reference"] = {"text": lk["sent_span"], "uncertain": [], "tier": "edit",
                                        "convention": "user-edit", "batch": None, "reviewed": False, "agreement": None}
    return out, notes
