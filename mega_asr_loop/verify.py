"""Verify a sealed run: base and candidate through the gate's engine on the sealed takes, held against the gate and
the prediction.

The base is the engine as it is, with the snapshot's copies of the vocabulary files; the candidate is a variant
(settings and files, from `<data>/candidates/<name>/candidate.json` and the command line). Both decode into
`runs/<run>/hyps/`, cached and resumable. Every take is scored against the sealed reference. `result.md` holds the
gate table (base, candidate, delta, paired-bootstrap 95 % CI, rule, pass or fail), the prediction table (predicted,
measured, held?, why) and the measures no item gates. The run is `complete` only when nothing was edited after the
seal, every take decoded on both sides, every item was measured, and every prediction that missed has a why in
`why.toml`; otherwise it is `incomplete`, with the reasons.

`--dev` is the A/B a tune step picks with: the same tables on the dev takes, written to `runs/<run>/dev/`, leaving
the run's status alone. Held-out takes are never decoded for it, and once a candidate has been verified on
held-out, the run refuses any other: a candidate chosen on held-out is not a held-out number.
"""
import datetime
import json
import os
import socket
import tomllib
from pathlib import Path

from . import engines as E
from . import gate as G
from . import post
from . import predict as P
from . import record as R
from .engines.base import Variant, config_sha, file_sha, hours

CANDIDATES = "candidates"
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def candidate(cfg, run, name, sets=None, files=None):
    """(variant, identity) of candidate `name`: <data>/candidates/<name>/candidate.json ({"set": {...}, "files":
    {"hotwords": path, "corrections": path}}, paths relative to that dir) with the command line's settings and files
    on top. Files it does not replace are the snapshot's copies, as for the base."""
    if not name or name == "base" or not P.RUN_ID.fullmatch(name):
        raise P.RunError(f"name the candidate (letters, digits, '.', '_', '-'; not 'base'): {name!r}")
    d = Path(cfg["profile"]["data"]) / CANDIDATES / name
    spec = {}
    if (d / "candidate.json").is_file():
        try:
            spec = json.loads((d / "candidate.json").read_text(encoding="utf-8"))
        except ValueError as e:
            raise P.RunError(f"candidate {name}: {d / 'candidate.json'}: {e}") from None
    set_ = {**(spec.get("set") or {}), **(sets or {})}
    fl = {k: v if os.path.isabs(v) else str(d / v) for k, v in (spec.get("files") or {}).items()}
    fl.update({k: os.path.abspath(os.path.expanduser(v)) for k, v in (files or {}).items()})
    for k, v in fl.items():
        if k not in P.VOCAB:
            raise P.RunError(f"candidate {name}: a candidate replaces {' or '.join(P.VOCAB)}, not {k}")
        if not os.path.isfile(v):
            raise P.RunError(f"candidate {name}: no {k} file at {v}")
    if not set_ and not fl:
        raise P.RunError(f"candidate {name} changes nothing: give it settings (--set) or files (--hotwords, "
                         f"--corrections), or write {d / 'candidate.json'}")
    ident = {"name": name, "set": dict(sorted(set_.items())), "files": {k: file_sha(v) for k, v in sorted(fl.items())}}
    return Variant(name, set_, {**run.base_variant().files, **fl}), ident


def _whys(run):
    p = run.dir / "why.toml"
    if not p.exists():
        return {}
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise P.RunError(f"{p}: {e}") from None
    return {k: v.strip() for k, v in data.items() if isinstance(v, str) and v.strip()}


def _drift(cfg, run, gate, snap, eng, base, rows, refs):
    """Warnings: what moved between the seal and now. Decoding and scoring use the sealed copies regardless."""
    out = []
    live = P.live_vocabulary(cfg, eng)
    for k, v in snap["vocabulary"].items():
        path = os.path.expanduser(gate["gate"]["terms"]) if k == "terms" else live.get(k)
        now = file_sha(path) if path and os.path.isfile(path) else (None if k == "terms" else EMPTY_SHA)
        if now != v["sha"]:
            out.append(f"{P.VOCAB.get(k, 'terms')} differs from the snapshot ({path or 'now absent'}): decoded and "
                       f"scored with the snapshot's copy")
    moved = P._differs(snap["engine"]["decode"], P.decode_path(eng, base))
    if moved:
        out.append("the engine's decode path moved since the seal: " + "; ".join(moved))
    elif config_sha(eng.config(base)) != snap["engine"]["config_sha"]:
        out.append("the engine's config changed since the seal (its binary, model files or settings): the base "
                   "decodes as the engine is now")
    ref_moved = sum(1 for r in rows if ((r.get("reference") or {}).get("text") or "") != refs[r["id"]]["text"])
    if ref_moved:
        out.append(f"{ref_moved} reference(s) changed in the store since the seal: scored with the sealed ones")
    audio = sum(1 for r in rows if r["audio"]["sha256"] != refs[r["id"]]["audio_sha"])
    if audio:
        out.append(f"{audio} take(s) have different audio than at the seal")
    if snap["labels"].get("warning"):
        out.append("label convention: " + snap["labels"]["warning"])
    return out


def _stats(hyps, rows, refs, g, terms, table=None):
    """Per-take stats of one side; table is the corrections table the loop applies (post.py) for an engine that
    does not apply one itself."""
    out, failed = {}, []
    for r in rows:
        x = hyps.get(r["id"])
        o = (x or {}).get("output") or {}
        if not x or o.get("error") or x.get("audio_sha") != r["audio"]["sha256"] or o.get(g["field"]) is None:
            failed.append(r["id"])
            continue
        text = post.apply(table, o[g["field"]]) if table else o[g["field"]]
        out[r["id"]] = G.take_stats(refs[r["id"]]["text"], text, o.get("latency_ms"), g["mode"], terms,
                                    g["ordinary"])
    return out, failed


def verify(cfg, rid, cand, sets=None, files=None, dev=False, yes=False, workers=None):
    """Decode, score and write the result. Returns the summary result.json holds."""
    run = P.require_sealed(cfg, rid)
    gate, snap, meta = run.gate(), run.snapshot(), run.meta()
    g = gate["gate"]
    variant, ident = candidate(cfg, run, cand, sets, files)
    preds = P.parse_prediction((run.dir / "prediction.md").read_text(encoding="utf-8"),
                               [s["name"] for s in gate["sets"]])
    if dev:
        main, set_ids = run.ids("dev"), {}
        if not main:
            raise P.RunError(f"run {rid}: no dev take with a reference of tier {g['tier']} or above to A/B on")
        assert not set(main) & set(run.ids("heldout"))  # an A/B never reads held-out
    else:
        done = meta.get("verify")
        if done and done["candidate"] != ident:
            raise P.RunError(f"run {rid} verified candidate {done['candidate']['name']} on held-out; another "
                             f"candidate, or this one changed, is a new run (choose among candidates with --dev)")
        main = run.ids("heldout")
        set_ids = {s["name"]: run.ids(f"set-{s['name']}") for s in gate["sets"]}
    refs = run.refs()
    want = list(dict.fromkeys([*main, *(i for v in set_ids.values() for i in v)]))
    store = R.load(cfg["profile"]["data"])
    rows = [store[i] for i in want if i in store and (store[i].get("source") or {}).get("wav")
            and (store[i].get("audio") or {}).get("sha256") and not store[i]["audio"].get("error")]
    missing = [i for i in want if i not in {r["id"] for r in rows}]
    eng = P.engine_for(cfg, g["engine"])
    base = run.base_variant()
    warnings = _drift(cfg, run, gate, snap, eng, base, rows, refs)
    for b, v in (meta.get("lora") or {}).items():
        if not v.get("host_deleted"):
            warnings.append(f"bundle {b}: its deletion from the GPU host is not recorded (delete it there, then "
                            f"`mega-asr-loop tune lora-funasr-nano receive --run {rid} --name {b} --host-deleted`)")

    hyps_dir = run.dir / "hyps"
    # the loop applies the corrections table itself where the engine does not, so every engine is scored as the app
    # would deliver its text; a candidate that changes nothing the engine reads reuses the base's decode
    loop_post = g["field"] == "text" and not eng.describe(base)["applies_corrections"]
    same = config_sha(eng.config(base)) == config_sha(eng.config(variant))
    todo_b, cloud = E.pending(cfg, g["engine"], rows, base, hyps_dir=hyps_dir)
    todo_c = [] if same else E.pending(cfg, g["engine"], rows, variant, hyps_dir=hyps_dir)[0]
    if cloud:
        h = hours(todo_b) + hours(todo_c)
        spent = sum((meta.get("hours_sent") or {}).values())
        line = next((p for p in preds if p["metric"] == "cloud_hours"), None)
        if h > (cfg["engine"][g["engine"]]["ceiling_hours"] or 0) and (
                line is None or (line["hi"] is not None and spent + h > line["hi"] + G.EPS)):
            raise P.RunError(f"run {rid}: this verify sends {h:.2f} h to a cloud service ({spent:.2f} h already sent), "
                             f"over the engine's ceiling; the sealed prediction needs a cloud_hours row that covers "
                             f"it" + (f" (it says {line['predicted']})" if line else ""))
    sb = E.run(cfg, g["engine"], rows, base, yes=yes, workers=workers, hyps_dir=hyps_dir)
    sc = sb if same else E.run(cfg, g["engine"], rows, variant, yes=yes, workers=workers, hyps_dir=hyps_dir)
    sent = sb["hours_sent"] + (0 if same else sc["hours_sent"])
    if sent:
        hs = meta.get("hours_sent") or {}
        hs[g["engine"]] = round(hs.get(g["engine"], 0) + sent, 4)
        meta["hours_sent"] = hs

    terms = G.term_tokens(G.read_terms(run.dir / "vocab" / "terms.txt"), g["mode"]) if g["terms"] else []
    tables = [post.read(v.files.get("corrections")) if loop_post else None for v in (base, variant)]
    base_st, fail_b = _stats(E.Hyps(sb["hyps"]).load(), rows, refs, g, terms, tables[0])
    cand_st, fail_c = _stats(E.Hyps(sc["hyps"]).load(), rows, refs, g, terms, tables[1])
    mset = set(main)
    tmeta = {r["id"]: {"lang": refs[r["id"]]["lang"], "dur_s": refs[r["id"]]["dur_s"], "main": r["id"] in mset}
             for r in rows}
    res = g["resamples"]

    def measure(m):
        metric, scope = G.parse_measure(m, list(set_ids))
        return metric, G.compare(metric, base_st, cand_st, G.in_scope(scope, tmeta, set_ids), res)

    items = []
    for it in gate["items"]:
        metric, scope = G.parse_measure(it["measure"], [s["name"] for s in gate["sets"]])
        if dev and scope not in ("all", *G.LANGS, *G.LENGTHS):
            continue  # a public set is not part of an A/B on dev
        _, c = measure(it["measure"])
        items.append({**it, **c, "metric": metric, "rule_text": G.rule_text(it), "ok": G.rule_ok(it, c["base"],
                                                                                                  c["cand"])})
    verdict = "fail" if any(i["ok"] is False for i in items) else "pass" if all(i["ok"] for i in items) \
        else "unmeasured"
    summary = {"run": rid, "at": _now(), "host": socket.gethostname(), "dev": dev, "engine": g["engine"],
               "candidate": ident, "base_config_sha": sb["config_sha"], "cand_config_sha": sc["config_sha"],
               "post": "loop" if loop_post else "engine", "same_decode": same,
               "takes": len(want), "scored": len(set(base_st) & set(cand_st)), "missing": missing,
               "failed": {"base": fail_b, "candidate": fail_c}, "warnings": warnings, "items": items,
               "gate": verdict, "extras": extras(base_st, cand_st, tmeta, set_ids, res)}

    ran = {"at": summary["at"], "what": "verify dev" if dev else "verify held-out", "candidate": cand,
           "decoded": sb["decoded"] + (0 if same else sc["decoded"]), "hours_sent": round(sent, 4)}
    if dev:
        out = run.dir / "dev"
        out.mkdir(exist_ok=True, mode=0o700)
        P._write(out / f"{cand}.json", json.dumps(summary, ensure_ascii=False, indent=1, default=list) + "\n")
        P._write(out / f"{cand}.md", render(summary, snap, g))
        summary["result"] = str(out / f"{cand}.md")
        meta = {**run.meta(), "hours_sent": meta.get("hours_sent") or {}}
        meta["ran"] = meta.get("ran", []) + [ran]
        run.save(meta)
        return summary

    whys = _whys(run)
    costs = {"cloud_hours": sum((meta.get("hours_sent") or {}).values()), "gpu_minutes": meta.get("gpu_minutes")}
    pred_rows = []
    for p in preds:
        if p["metric"] in G.COSTS:
            got = costs[p["metric"]]
        else:
            _, c = measure(p["measure"])
            got = c["delta"] if p["delta"] else c["cand"]
        state = G.held(p["metric"], p["lo"], p["hi"], got)
        pred_rows.append({**p, "measured": got, "held": state, "why": whys.get(p["key"], "")})
    summary["predictions"] = pred_rows
    summary["whys_unused"] = sorted(set(whys) - {p["key"] for p in preds})
    edited = [e["file"] for e in run.meta().get("edited_after_seal", [])]
    reasons = []
    if edited:
        reasons.append(f"edited after the seal: {', '.join(edited)}")
    if missing:
        reasons.append(f"{len(missing)} sealed take(s) are gone from the store or unreadable")
    if fail_b or fail_c:
        reasons.append(f"decode failed on {len(fail_b)} base and {len(fail_c)} candidate take(s) (a rerun resumes "
                       f"them)")
    if any(i["ok"] is None for i in items):
        reasons.append("gate item(s) not measured: " + ", ".join(i["name"] for i in items if i["ok"] is None))
    unexplained = [p["key"] for p in pred_rows if p["held"] != "held" and not p["why"]]
    if unexplained:
        reasons.append(f"{len(unexplained)} missed prediction(s) without a why in why.toml: {', '.join(unexplained)}")
    summary["status"] = "incomplete" if reasons else "complete"
    summary["incomplete"] = reasons
    P._write(run.dir / "result.json", json.dumps(summary, ensure_ascii=False, indent=1, default=list) + "\n")
    P._write(run.dir / "result.md", render(summary, snap, g))
    summary["result"] = str(run.dir / "result.md")
    meta = {**run.meta(), "hours_sent": meta.get("hours_sent") or {}}
    meta["ran"] = meta.get("ran", []) + [ran]
    meta["status"] = summary["status"]
    meta["verify"] = {"at": summary["at"], "candidate": ident, "gate": verdict, "status": summary["status"],
                      "incomplete": reasons, "result": "result.md"}
    run.save(meta)
    return summary


def best(summaries):
    """A dev A/B's choice among candidates: the most gate items passed, then the lowest overall error rate."""
    def key(s):
        d = s["extras"]["lang"]["all"]["rate"]["delta"]
        return (-sum(1 for i in s["items"] if i["ok"]), d if d is not None else float("inf"))
    return min(summaries, key=key)


def extras(base, cand, tmeta, set_ids, res):
    """The measures no item gates, over the gate's own takes: per language, per length, terms, punctuation and
    fillers, latency; and per public set."""
    def cmp(metric, scope):
        return G.compare(metric, base, cand, G.in_scope(scope, tmeta, set_ids), res)
    out = {"lang": {s: {m: cmp(m, s) for m in ("rate", "verbatim")} for s in ("all", *G.LANGS)},
           "length": {s: {m: cmp(m, s) for m in ("rate", "content_deletions")} for s in G.LENGTHS},
           "terms": {m: cmp(m, "all") for m in ("terms", "names")},
           "punct": cmp("punct", "all"),
           "latency": {m: cmp(m, "all") for m in ("latency_p50", "latency_p90")},
           "sets": {s: cmp("rate", s) for s in set_ids}}
    ids = [i for i in G.in_scope("all", tmeta, set_ids) if i in base and i in cand]
    out["fillers"] = {side: {k: sum(st[i][k] for i in ids) for k in ("fill_del", "fill_ins", "fill_ref")}
                      for side, st in (("base", base), ("candidate", cand))}
    per = {}
    for side, st in (("base", base), ("candidate", cand)):
        for i in ids:
            for t, (h, r) in st[i]["terms"].items():
                cell = per.setdefault(t, {"base": [0, 0], "candidate": [0, 0]})[side]
                cell[0] += h
                cell[1] += r
    out["per_term"] = per
    return out


# --- result.md ------------------------------------------------------------------------------------------------------

def _val(metric, c, side):
    v = c[side]
    s = G.fmt(metric, v)
    if c.get("counts") and v is not None:
        n, d = c["counts"][0 if side == "base" else 1]
        s += f" ({n}/{d})"
    return s


def _ci(metric, c):
    if not c.get("ci"):
        return "—"
    lo, hi = c["ci"]
    return f"[{G.fmt(metric, lo, True)}, {G.fmt(metric, hi, True)}]"


def render(s, snap, g):
    cand = s["candidate"]
    what = ", ".join([*(f"{k}={v}" for k, v in cand["set"].items()), *(f"{k} {v[:8]}" for k, v in cand["files"].items())])
    where = "dev takes (an A/B: the run's status is not changed)" if s["dev"] else "held-out takes"
    out = [f"# {'A/B on dev' if s['dev'] else 'Result'}: run {s['run']}, candidate {cand['name']}", ""]
    if not s["dev"]:
        head = f"**Status: {s['status']}**"
        if s["incomplete"]:
            head += " — " + "; ".join(s["incomplete"])
        out += [head + ".", ""]
    passed = sum(1 for i in s["items"] if i["ok"])
    out += [f"**Gate: {s['gate']}** ({passed} of {len(s['items'])} items pass).", "",
            f"Candidate `{cand['name']}` ({what}) against the base, both through engine `{s['engine']}` on "
            f"{s['scored']} of {s['takes']} {where}, sealed {snap['at']}; scored in `{g['mode']}` mode on "
            f"`{g['field']}`" + (", with each side's corrections table applied by the loop (the engine applies none)"
                                if s["post"] == "loop" else "") + f". Base config `{s['base_config_sha']}`, candidate "
            f"`{s['cand_config_sha']}`" + (" (the same decode: the candidate changes only what is applied after it)"
                                           if s["same_decode"] else "") + ".", ""]
    if s["warnings"] or s["missing"] or s["failed"]["base"] or s["failed"]["candidate"]:
        out += ["**Warnings**", ""] + [f"- {w}" for w in s["warnings"]]
        if s["missing"]:
            out.append(f"- not in the store or unreadable: {', '.join(s['missing'])}")
        for side in ("base", "candidate"):
            if s["failed"][side]:
                out.append(f"- decode failed ({side}): {', '.join(s['failed'][side])}")
        out.append("")
    out += ["## Gate", "", "| # | item | measure | base | candidate | Δ | 95 % CI | rule | result |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, i in enumerate(s["items"], 1):
        res = "not measured" if i["ok"] is None else "pass" if i["ok"] else "**fail**"
        out.append(f"| {n} | {i['name']} | `{i['measure']}` | {_val(i['metric'], i, 'base')} | "
                   f"{_val(i['metric'], i, 'cand')} | {G.fmt(i['metric'], i['delta'], True)} | {_ci(i['metric'], i)} "
                   f"| {i['rule_text']} | {res} |")
    if not s["dev"]:
        out += ["", "## Predictions against measurements", "",
                "`measured` is the candidate's value, or its change against the base for a `delta` prediction. "
                "Every row that did not hold needs a why in `why.toml` (`<key> = \"...\"`) before the run is "
                "complete; rerun verify to fold them in.", "",
                "| key | measure | predicted | measured | held? | why |", "|---|---|---|---|---|---|"]
        for p in s["predictions"]:
            held = p["held"] if p["held"] == "held" else f"**{p['held']}**"
            why = p["why"] or ("" if p["held"] == "held" else "**missing**")
            out.append(f"| {p['key']} | `{p['measure']}` | {p['predicted']} | "
                       f"{G.fmt(p['metric'], p['measured'], p['delta'])} | {held} | {why} |")
        if s["whys_unused"]:
            out += ["", f"why.toml keys that name no prediction: {', '.join(s['whys_unused'])}."]
    x = s["extras"]
    out += ["", "## Not gated", "", "Per language (rate, verbatim in brackets; Δ with its 95 % CI):", "",
            "| scope | takes | base | candidate | Δ | 95 % CI |", "|---|---|---|---|---|---|"]
    for sc, m in x["lang"].items():
        r, v = m["rate"], m["verbatim"]
        if r["takes"]:
            out.append(f"| {sc} | {r['takes']} | {G.fmt('rate', r['base'])} [{G.fmt('rate', v['base'])}] | "
                       f"{G.fmt('rate', r['cand'])} [{G.fmt('rate', v['cand'])}] | {G.fmt('rate', r['delta'], True)} "
                       f"| {_ci('rate', r)} |")
    out += ["", "Per take length (seconds; content deletions base → candidate):", "",
            "| length | takes | base | candidate | Δ | content deletions |", "|---|---|---|---|---|---|"]
    for sc, m in x["length"].items():
        r, d = m["rate"], m["content_deletions"]
        if r["takes"]:
            out.append(f"| {sc} | {r['takes']} | {G.fmt('rate', r['base'])} | {G.fmt('rate', r['cand'])} | "
                       f"{G.fmt('rate', r['delta'], True)} | {G.fmt('content_deletions', d['base'])} → "
                       f"{G.fmt('content_deletions', d['cand'])} |")
    t, pu, f = x["terms"], x["punct"], x["fillers"]
    out += ["", "| measure | base | candidate | Δ |", "|---|---|---|---|"]
    for name, m, c in (("term hit rate", "terms", t["terms"]), ("names only", "names", t["names"]),
                       ("punctuation errors / marks (verbatim)", "punct", pu),
                       ("latency p50", "latency_p50", x["latency"]["latency_p50"]),
                       ("latency p90", "latency_p90", x["latency"]["latency_p90"])):
        out.append(f"| {name} | {_val(m, c, 'base')} | {_val(m, c, 'cand')} | {G.fmt(m, c['delta'], True)} |")
    out.append(f"| fillers deleted / reference · inserted (verbatim) | {f['base']['fill_del']} / "
               f"{f['base']['fill_ref']} · {f['base']['fill_ins']} | {f['candidate']['fill_del']} / "
               f"{f['candidate']['fill_ref']} · {f['candidate']['fill_ins']} | |")
    for name, c in x["sets"].items():
        out.append(f"| set {name}: rate ({c['takes']}) | {G.fmt('rate', c['base'])} | {G.fmt('rate', c['cand'])} | "
                   f"{G.fmt('rate', c['delta'], True)} |")
    if x["per_term"]:
        out += ["", "Per term (hits / occurrences):", "", "| term | base | candidate |", "|---|---|---|"]
        for term, v in sorted(x["per_term"].items(), key=lambda kv: -kv[1]["base"][1]):
            out.append(f"| {term} | {v['base'][0]}/{v['base'][1]} | {v['candidate'][0]}/{v['candidate'][1]} |")
    return "\n".join(out) + "\n"
