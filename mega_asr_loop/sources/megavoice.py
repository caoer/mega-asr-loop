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

A take recorded since mega-asr wrote records has `<ts>.events.jsonl`, its record: one JSON object per line,
`{"v":1,"at":…,"ev":…}` and the ev's fields. The record comes first: the reader writes every event into
`context.events` (the whole file each run, since a stored list is replaced, not merged), the take's present state
into `context.outcome`, and the flags it gives. Each `retranscribe` line is a further recorded output, `path`
`retranscribe` (`retranscribe <n>` from the second on), so it never meets the delivered output under one identity.
A take without a record reads from the log alone.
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
LOCKED_RE = re.compile(rf"^session: {TAKE}: target locked: (.*), -?\d+ ms after the tap$")
EVENT_RE = re.compile(rf"^session: (cancelled|recovered) {TAKE}\b")
EVENTS = ".events.jsonl"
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
            elif (lk := LOCKED_RE.match(msg)):  # since the record: the target on a line of its own
                takes.setdefault(lk.group(1), {})["target"] = lk.group(2)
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


def read_events(path):
    """(events in file order, unreadable lines) of a take's record; (None, 0) without one. A line that does not parse
    as an event, such as one torn by a crash, is skipped, as megavoice's own reader does."""
    try:
        data = Path(path).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None, 0
    evs, bad = [], 0
    for line in data.split("\n"):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            e = None
        if isinstance(e, dict) and isinstance(e.get("ev"), str) and e["ev"]:
            evs.append(e)
        else:
            bad += 1
    return evs, bad


def outcome(evs):
    """The take's present state from its record, as megavoice derives it (store.State): `stop` the stop line's kind,
    `delivered` true when its last hold or deliver line left the text delivered, `held` why it is held otherwise
    (cancelled, empty, deliver_failed, asr_failed, interrupted, incomplete), `resends` the deliveries after its own.
    A take still recording or transcribing is neither delivered nor held."""
    stop, state, resends = None, None, 0
    cancelled = partial = False
    for e in evs:
        ev = e["ev"]
        if ev == "stop":
            stop = e.get("kind") or None
            cancelled = cancelled or stop == "cancel"
        elif ev == "text":
            partial = (e.get("failed_chunks") or 0) > 0
        elif ev == "hold":
            why = e.get("why") or None
            state = "cancelled" if why == "cancelled" or (why == "interrupted" and cancelled) else why
        elif ev == "deliver":
            own = (e.get("via") or "auto") == "auto"
            resends += not own
            if not e.get("ok"):
                state = "deliver_failed"
            elif partial and own:
                state = "incomplete"
            else:
                state = "delivered"
    return {"stop": stop, "delivered": state == "delivered",
            "held": state if state not in (None, "delivered") else None, "resends": resends}


def record_flags(evs):
    """Flags from a take's record; history, so they only accumulate: `cancelled` the user pressed cancel, `resent`
    a held take later delivered (held: a hold line, or its own delivery went out with failed chunks),
    `deliver-failed` a delivery that failed, `recovered` a take a restart cut."""
    flags, held, partial = [], False, False
    for e in evs:
        ev, f = e["ev"], None
        own = (e.get("via") or "auto") == "auto"
        if ev == "text":
            partial = (e.get("failed_chunks") or 0) > 0
        if (ev == "stop" and e.get("kind") == "cancel") or (ev == "hold" and e.get("why") == "cancelled"):
            f = "cancelled"
        elif ev == "recover" or (ev == "hold" and e.get("why") == "interrupted"):
            f = "recovered"
        elif ev == "deliver" and not e.get("ok"):
            f = "deliver-failed"
        elif ev == "deliver" and held:
            f = "resent"
        held = held or ev == "hold" or (ev == "deliver" and e.get("ok") and own and partial)
        if f and f not in flags:
            flags.append(f)
    return flags


def retranscribed(evs):
    """The recorded outputs of a take's `retranscribe` lines: engine and model from the line, never delivered."""
    outs = []
    for e in evs:
        if e["ev"] != "retranscribe":
            continue
        n = e.get("n") or 1
        outs.append({"engine": e.get("engine") or "unknown", "model": e.get("model") or None, "kind": "recorded",
                     "path": "retranscribe" if n == 1 else f"retranscribe {n}", "config_sha": None,
                     "text": e.get("text") or None, "text_raw": e.get("raw") or None,
                     "latency_ms": e.get("latency_ms"), "error": e.get("err") or None, "at": e.get("at"),
                     "delivered": False})
    return outs


def target_text(t):
    """A record's target as megavoice logs it (`target locked: …`)."""
    if not t:
        return None
    if t.get("kind") == "clipboard":
        return "剪贴板"
    if t.get("pane"):
        return "herdr pane " + t["pane"]
    return f"{t.get('app', '')} ({t.get('bundle_id', '')}) {json.dumps(t.get('title', ''), ensure_ascii=False)}"


def _read(p):
    try:
        return p.read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None


def _outputs(comp, txt, raw, eng, llm, recovered, engine=None):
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
        e = (comp or {}).get("delivered_by") or engine or ("funasr" if recovered else eng) or "unknown"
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
        for k, ext in (("txt", ".txt"), ("raw", ".raw.txt"), ("input", ".input.json"), ("compare", ".compare.json"),
                       ("events", EVENTS)):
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
        evs, bad = read_events(str(base) + EVENTS)
        if bad:
            notes.append(f"{rid}: {bad} unreadable line(s) in its record, skipped")
        flags = [k for k in ("cancelled", "recovered") if lg.get(k)]
        context = {"target": lg.get("target")}
        engine = None
        if evs is not None:
            flags += [f for f in record_flags(evs) if f not in flags]
            first = next((e for e in evs if e["ev"] == "start"), {})
            engine = next((e.get("engine") for e in reversed(evs) if e["ev"] == "text" and e.get("engine")), None)
            if context["target"] is None:
                context["target"] = target_text(first.get("target"))
            context.update(events=evs, outcome=outcome(evs))
        if txt == "":
            flags.append("empty")
        aware = start.astimezone()
        row = {"id": rid, "audio": audio_facts(str(wav), known.get(rid)), "device": device, "flags": flags,
               "source": {"kind": "megavoice", "wav": str(wav), "day": start.date().isoformat(),
                          "recorded_at": aware.isoformat(timespec="seconds"), "files": files},
               "outputs": _outputs(comp, txt, raw, eng, llm, lg.get("recovered"), engine) + retranscribed(evs or []),
               "context": context}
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
