"""`migrate`: a schema-1 store to schema 2, and `--import-recipe`: a recipe dir's labels and decisions into it
(docs/dataset.md § Migration).

A migration reads every schema-1 row first and refuses on any field it cannot map, before it writes anything. It
then copies takes.jsonl to `backup/<date>/` (marked `started`), writes takes, segments, labels and decisions, and
writes dataset.json last: a migration cut short leaves no dataset.json, and the next `migrate` starts again from
the backup. Each take's reference becomes a label row (the take keeps the reference as its view, with the label's
id); each text a source recorded as a label (a Spokenly History label, a folder `.txt`) becomes an `engine` label.

A recipe dir (prepare.py's segments.jsonl, clean.py's train/valid.jsonl, decisions.jsonl and clean-report.json)
maps its clips to takes through the loop export its bundle names (clip name -> take id), or, for a recipe run
without the loop, through segments.jsonl's `source` (`spokenly` clip = `sp:<clip>`; `takes` clip = `mv:<clip>` or
`dir:<clip>`, whichever the store holds). A whole clip maps to the take's live `whole` segment, or to the take when
it has no segments yet; a cut clip to the live segment with its chunk index and cut times within 50 ms. Every kept
segment's training text becomes a derived label of pass `clean`, every decision a decision row; what does not map
is listed, never guessed.
"""
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from . import dataset as D
from . import labels as L
from . import record as R
from .score import TIERS, best_guess

REF_KEYS = ("text", "uncertain", "tier", "convention", "batch", "reviewed", "agreement", "source", "notes",
            "resolved", "correct", "label_source", "labeled_at")
LABEL_SOURCES = ("spokenly", "folder")  # source kinds whose recorded text is a label (tier engine)
KIND_OF_TIER = {"label": "user", "edit": "user", "reviewed": "annotator", "consensus": "consensus"}
CUT_TOLERANCE_S = 0.05


class MigrateError(Exception):
    pass


def unmapped(rows):
    """[(take id, field)] a schema-1 store holds that schema 2 has no slot for."""
    out = []
    for rid, row in rows.items():
        ref = row.get("reference")
        if ref is None:
            continue
        if not isinstance(ref, dict):
            out.append((rid, "reference"))
            continue
        out += [(rid, f"reference.{k}") for k in ref if k not in REF_KEYS]
        if ref.get("tier") is not None and ref["tier"] not in TIERS:
            out.append((rid, f"reference.tier={ref['tier']!r}"))
    return out


def reference_label(row, at):
    ref = row["reference"]
    tier = ref.get("tier")
    return L.label("take", row["id"], ref.get("text") or "", tier, convention=ref.get("convention"),
                   uncertain=ref.get("uncertain") or [],
                   provenance={"kind": KIND_OF_TIER.get(tier), "source": ref.get("source"), "notes": ref.get("notes"),
                               "batch": ref.get("batch")},
                   review={k: ref[k] for k in R.REVIEW_KEYS if k in ref},
                   meta={k: ref[k] for k in R.META_KEYS if k in ref}, at=ref.get("labeled_at") or at)


def recorded_labels(row, at):
    """`engine` labels for the texts a source recorded as its label (Spokenly, a folder's .txt)."""
    kind = (row.get("source") or {}).get("kind")
    if kind not in LABEL_SOURCES:
        return []
    out = []
    for o in row.get("outputs") or []:
        if o.get("kind") != "recorded" or o.get("error") or not (o.get("text") or "").strip():
            continue
        conv = o.get("convention") or "/".join(x for x in (o.get("engine"), o.get("model"), "recorded") if x)
        out.append(L.label("take", row["id"], o["text"], "engine", convention=conv,
                           provenance={"kind": "user" if o.get("engine") == "user" else "engine",
                                       "engine": o.get("engine"), "model": o.get("model"), "path": o.get("path"),
                                       "config_sha": o.get("config_sha"), "source": f"{kind} recorded"},
                           at=o.get("at") or at))
    return out


def other_stores(root):
    """Other schema-1 stores under the data root (a parity copy, …), never migrated by this run."""
    root = Path(root)
    return sorted(str(p.parent.relative_to(root)) for p in root.rglob(R.TAKES)
                  if p.parent != root and D.BACKUP not in p.relative_to(root).parts[:1])


def _new_backup(root, day):
    b = root / D.BACKUP
    for i in range(1, 1000):
        d = b / (day if i == 1 else f"{day}-{i}")
        if not d.exists():
            return d
    raise MigrateError(f"backup failed: {b}: no free name")


def _backup(root, at):
    d = _new_backup(root, at[:10])
    try:
        d.mkdir(parents=True, mode=0o700)
        dst = d / R.TAKES
        shutil.copy2(root / R.TAKES, dst)
        if L.file_sha(dst) != L.file_sha(root / R.TAKES):
            raise OSError("the copy differs from the store")
        (d / D.MARKER).write_text(json.dumps({"status": "started", "from": 1, "at": at}) + "\n", encoding="utf-8")
    except OSError as e:
        raise MigrateError(f"backup failed: {d}: {e}") from None
    return d


def _rules(takes):
    rules = {}
    for key, get in (("split", lambda r: (r.get("split") or {}).get("rule")),
                     ("select", lambda r: (r.get("selection") or {}).get("rule")),
                     ("quality", lambda r: (r.get("quality") or {}).get("method")),
                     ("lang", lambda r: (r.get("lang") or {}).get("rule"))):
        got = sorted({str(v) for v in map(get, takes.values()) if v is not None})
        if got:
            rules[key] = got
    return rules


def _counts(takes, segments, labels, decisions):
    return {"takes": len(takes), "segments": len(segments), "labels": len(labels), "decisions": len(decisions)}


def _add(store, rows):
    """Append rows to an in-memory store by id (a stored id is kept)."""
    n = 0
    for r in rows:
        if r["id"] not in store:
            store[r["id"]] = {**r, "v": R.V}
            n += 1
    return n


def migrate(data_root, cfg=None, import_dirs=(), at=None):
    """Migrate the data root to schema 2, then import `import_dirs`. Returns the summary dataset.json logs."""
    root = Path(data_root)
    at = at or D.now()
    try:
        state = D.state(root)
    except D.DatasetError as e:
        raise MigrateError(str(e)) from None
    for d in import_dirs:
        if not (Path(d) / "segments.jsonl").is_file():
            raise MigrateError(f"import-recipe: {d}: no segments.jsonl")
    if state == "fresh":
        raise MigrateError(f"{root}: no takes.jsonl; a fresh data root is schema {R.V} from its first write")
    if state == "v2":
        return {"already": True, "imports": [import_recipe(root, d, at=at) for d in import_dirs]}
    resume = D.started_backup(root) if state == "partial" else None
    if state == "partial" and resume is None:
        raise MigrateError(f"{root}: schema-2 store files without dataset.json and no started backup; restore "
                           f"takes.jsonl from backup/ or remove the stray files")
    try:
        v1 = R.read_store(resume or root, R.TAKES, schema=1)
    except R.RecordError as e:
        raise MigrateError(f"{e} (the store stays schema 1)") from None
    bad = unmapped(v1)
    if bad:
        raise MigrateError("unmapped field(s), nothing written (the store stays schema 1): "
                           + "; ".join(f"{i}: {f}" for i, f in bad[:20]) + (f"; … {len(bad)} in all" if len(bad) > 20
                                                                              else ""))
    backup = resume or _backup(root, at)

    takes, labels, untiered, ref_n, engine_n = {}, {}, [], 0, 0
    for rid, row in v1.items():
        new = dict(row)
        if isinstance(row.get("reference"), dict):
            lab = reference_label(row, at)
            ref_n += _add(labels, [lab])
            new["reference"] = {**row["reference"], "label": lab["id"]}
            if lab["tier"] is None:
                untiered.append(rid)
        engine_n += _add(labels, recorded_labels(row, at))
        new["v"] = R.V
        R.validate(new, stored=True)
        takes[rid] = new
    segments, decisions = {}, {}
    imports = [_import_into(Path(d), takes, segments, labels, decisions, at) for d in import_dirs]
    for name, rows in ((R.TAKES, takes), (R.SEGMENTS, segments), (R.LABELS, labels), (R.DECISIONS, decisions)):
        for r in rows.values():
            R.VALIDATORS[name](r, stored=True)
        R.write_store(root, name, rows)

    summary = {"at": at, "from": 1, "to": R.V, "backup": str(backup.relative_to(root)), "takes": len(takes),
               "labels": ref_n, "engine_labels": engine_n, "untiered": untiered,
               "other_v1_stores": other_stores(root), "imports": imports}
    ds = D.skeleton()
    ds["created"] = at
    if cfg:
        ds["salts"] = {k: v for k, v in cfg["split"].items() if k.startswith("salt") and v}
    ds["rules"] = _rules(takes)
    ds["sources"] = dict(Counter((r.get("source") or {}).get("kind") or "?" for r in takes.values()))
    ds["counts"] = _counts(takes, segments, labels, decisions)
    ds["migrations"] = [summary]
    D.write(root, ds)  # the commit marker
    (backup / D.MARKER).write_text(json.dumps({"status": "done", "from": 1, "at": at}) + "\n", encoding="utf-8")
    return summary


def import_recipe(data_root, recipe_dir, at=None):
    """Import one recipe dir into a schema-2 store; idempotent. Returns its summary, also logged in dataset.json."""
    at = at or D.now()
    d = Path(recipe_dir)
    if not (d / "segments.jsonl").is_file():
        raise MigrateError(f"import-recipe: {d}: no segments.jsonl")
    takes, segments = R.load(data_root), R.load_segments(data_root)
    labels, decisions = R.load_labels(data_root), R.load_decisions(data_root)
    before = (dict(labels), dict(decisions))
    s = _import_into(d, takes, segments, labels, decisions, at)
    R.append_labels(data_root, [r for i, r in labels.items() if i not in before[0]])
    R.append_decisions(data_root, [r for i, r in decisions.items() if i not in before[1]])
    ds = D.load(data_root) or D.skeleton()
    ds.setdefault("migrations", []).append({"at": at, "import": s})
    ds["counts"] = _counts(takes, segments, R.load_labels(data_root), R.load_decisions(data_root))
    D.write(data_root, ds)
    return s


def _jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def _export(d):
    """({clip name: take id}, {clip name: exported text}) from the loop export the recipe's bundle names, or
    (None, {}) for a recipe run without the loop."""
    for b in (d / "bundle.json", d.parent / "bundle.json"):
        if b.is_file():
            ldir = Path(json.loads(b.read_text(encoding="utf-8"))["labels"]["dir"])
            rows = _jsonl(ldir / "labels.jsonl")
            texts = {}
            for r in rows:
                t = ldir / r.get("split", "") / f"{r['name']}.txt"
                if t.is_file():
                    texts[r["name"]] = t.read_text(encoding="utf-8").strip()
            return {r["name"]: r["id"] for r in rows}, texts
    return None, {}


def _norm(text):
    return re.sub(r"[\W_]+", "", best_guess(text or "").lower())


def _cuts(seg_rows):
    """{recipe segment id: (start_s, end_s)} for one clip's chunks: asrbench's cuts.tsv beside them, else the
    running sum of their durations."""
    out, t = {}, 0.0
    for s in seg_rows:
        wav = Path(s["wav"])
        tsv = wav.parent / "cuts.tsv"
        got = None
        if tsv.is_file():
            for line in tsv.read_text(encoding="utf-8").splitlines()[1:]:
                f = line.split("\t")
                if f and f[0] == wav.name:
                    got = (float(f[1]), float(f[2]))
        out[s["id"]] = got or (round(t, 3), round(t + s["dur_s"], 3))
        t = out[s["id"]][1]
    return out


def _import_into(d, takes, segments, labels, decisions, at):
    """Add a recipe dir's derived labels and decisions to the in-memory stores. Returns the summary."""
    segs = _jsonl(d / "segments.jsonl")
    names, texts = _export(d)
    final = {}
    for part in ("train", "valid"):
        for r in _jsonl(d / f"{part}.jsonl"):
            if "#" not in r["key"]:  # a term-floor repeat is `<key>#r<n>`
                final[r["key"]] = r["messages"][-1]["content"]
    dec = {r["id"]: r for r in _jsonl(d / "decisions.jsonl")}
    report = json.loads((d / "clean-report.json").read_text(encoding="utf-8")) if (d / "clean-report.json").is_file() \
        else {}
    inputs = report.get("inputs") or {}
    files = {f: L.file_sha(d / f) for f in ("segments.jsonl", "train.jsonl", "valid.jsonl", "decisions.jsonl")
             if (d / f).is_file()}
    for k, v in inputs.items():
        for p in (v if isinstance(v, list) else [v]):
            if isinstance(p, str) and Path(p).expanduser().is_file():
                files[f"{k}:{Path(p).name}"] = L.file_sha(Path(p).expanduser())
    params = {"recipe": d.name, "inputs": inputs, "files": files}

    by_clip = {}
    for s in segs:
        by_clip.setdefault(s["clip"], []).append(s)
    live = {}
    for s in segments.values():
        if not s.get("superseded"):
            live.setdefault(s["take"], []).append(s)
    take_labels = L.by_target(labels, unit="take")
    lost, n_labels, n_dec, relabelled = [], 0, 0, 0
    for clip, rows in by_clip.items():
        src = rows[0].get("source")
        if names is not None:
            tid = names.get(clip)
        else:
            tid = next((c for c in {"spokenly": [f"sp:{clip}"], "takes": [f"mv:{clip}", f"dir:{clip}"]}.get(src, [])
                        if c in takes), None)
        if tid not in takes:
            lost += [(s["id"], "no take for its clip") for s in rows]
            continue
        clip_text = texts.get(clip) or " ".join(s.get("text") or "" for s in rows)
        parents = [r for r in take_labels.get(tid, []) if not r.get("derived_from")
                   and _norm(r["text"]) == _norm(clip_text)]
        parent = max(parents, key=lambda r: (L.rank(r.get("tier")), r.get("at") or "", r["id"])) if parents else None
        cut = any(s.get("cut") for s in rows)
        times = _cuts(rows) if cut else {}
        for s in rows:
            mine = live.get(tid, [])
            if not cut:
                whole = [x for x in mine if x["category"] == "whole"]
                unit, target = ("segment", whole[0]["id"]) if len(whole) == 1 else ("take", tid)
            else:
                n = int(s["id"].rsplit("-", 1)[1])
                a, b = times[s["id"]]
                hit = [x for x in mine if x["category"] != "whole" and x["n"] == n
                       and abs(x["start_s"] - a) <= CUT_TOLERANCE_S and abs(x["end_s"] - b) <= CUT_TOLERANCE_S]
                if len(hit) != 1:
                    lost.append((s["id"], "its cut times match no store segment" if mine else
                                 "its take has no store segments (run `segment` first)"))
                    continue
                unit, target = "segment", hit[0]["id"]
            dr = dec.get(s["id"])
            if dr is not None:
                why = dr["decision"]
                n_dec += _add(decisions, [{"id": f"{target}:clean:{L.digest(params)}:{L.digest(why)}", "unit": unit,
                                  "target": target, "kind": "keep" if why.split(":")[0] in ("train", "valid")
                                  else "drop", "pass": "clean", "params": params, "why": why, "at": at}])
            if s["id"] not in final:
                continue
            is_relabel = bool(dr and ("relabel" in dr or ":relabel" in dr["decision"]))
            relabelled += is_relabel
            tier = "engine" if is_relabel or parent is None or parent.get("tier") is None else parent["tier"]
            conv = "recipe-relabel" if is_relabel else (parent or {}).get("convention") or "recipe"
            p = {**params, **({"slice": "hyp-align"} if cut else {})}
            n_labels += _add(labels, [L.label(unit, target, final[s["id"]], tier, convention=conv,
                                  provenance={"kind": "derived", "source": f"{d}:{s['id']}"}, pass_="clean",
                                  params=p, parent=parent, at=at)])
    return {"dir": str(d), "segments": len(segs), "labels_added": n_labels, "decisions_added": n_dec, "relabelled": relabelled,
            "mapping": "export" if names is not None else "source", "unmapped": [f"{i}: {w}" for i, w in lost]}
