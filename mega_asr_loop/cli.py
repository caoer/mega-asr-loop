"""The mega-asr-loop command line."""
import argparse
import json
import os
import sys
from pathlib import Path

from . import config as C
from . import private


def _load(a):
    try:
        return C.load(C.config_path(a.config))
    except C.ConfigError as e:
        sys.exit(str(e))


def cmd_config(a):
    path = C.config_path(a.config)
    if a.action == "init":
        if path.exists() and not a.force:
            print(f"config: {path} exists; kept (--force rewrites it)")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(C.STARTER.format(data=C.default_data_root()), encoding="utf-8")
            print(f"config: wrote {path}")
        cfg = _load(a)
        root = C.ensure_data_root(cfg["profile"]["data"])
        print(f"data root: {root} (mode 700)")
        if C.is_synced(root):
            print(f"warning: {root} is in a synced folder; private audio and labels would leave the machine")
        return 0
    cfg = _load(a)
    if a.action == "show":
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return 0
    problems = C.check(cfg)
    for level, msg in problems:
        print(f"{level}: {msg}")
    errors = sum(level == "error" for level, _ in problems)
    print(f"config: {cfg['_path']}: {'FAIL' if errors else 'ok'} "
          f"({errors} error(s), {len(problems) - errors} warning(s), {len(cfg['source'])} source(s), "
          f"{len(cfg['engine'])} engine(s))")
    return 1 if errors else 0


def cmd_check(a):
    tokens, public = [], []
    path = C.config_path(a.config)
    if path.exists():
        cfg = _load(a)
        tokens, public = C.private_tokens(cfg), cfg["private"]["public"]
    else:
        print(f"note: no profile at {path}; checking without a private token list")
    try:
        hits = private.scan(Path(a.repo), tokens, public)
    except Exception as e:  # not a git repo, git missing
        sys.exit(f"check private: {a.repo}: {e}")
    for f, n, kind, m in hits:
        print(f"{f}:{n}: {kind}: {m}")
    print(f"check private: {'FAIL' if hits else 'clean'} ({len(hits)} hit(s), {len(tokens)} private token(s))")
    return 1 if hits else 0


def cmd_score(a):
    from . import backing, record, score
    cfg = _load(a)
    modes = a.mode or ["normalized", "verbatim"]
    terms = score.read_terms(a.terms) if a.terms else []
    root = cfg["profile"]["data"]
    rows = record.load(root).values()
    bk = backing.for_score(cfg.get("families") or {}, record.load_labels(root)) if cfg.get("families") else None
    cells, clips, info = score.score_store(rows, modes, a.tier, terms, a.by, bk)
    print(score.render(cells, clips, info, modes, a.tier, terms, a.resamples, a.by), end="")
    if a.json:
        Path(a.json).write_text(json.dumps({"|".join(k): t.as_dict() for k, t in cells.items()},
                                           ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def cmd_inventory(a):
    from . import inventory, quality, sources
    cfg = _load(a)
    if a.materialize:
        from .sources import superwhisper
        m = superwhisper.materialize(cfg, yes=a.yes)
        if m["refused"]:
            return 2
    root = C.ensure_data_root(cfg["profile"]["data"])
    for s in sources.ingest(cfg, labels_are_truth=a.labels_are_truth, workers=a.workers):
        print(f"{s['source']}: {s['rows']} take(s), {s['added']} new, {s['updated']} updated"
              + (f", {s['skipped']} skipped" if s["skipped"] else "")
              + (f", {s['labels']} new label(s)" if s.get("labels") else "")
              + (f", {s['references']} reference(s) resolved" if s.get("references") else ""))
        for n in s["notes"]:
            print(f"  {n}")
    measure = not a.no_quality
    if measure and quality.missing():
        print(f"quality: skipped, the quality extra is not installed ({quality.missing()} missing; "
              f"install with the `quality` extra)")
        measure = False
    s = inventory.run(root, workers=a.workers, force=a.remeasure, measure_audio=measure, progress=sys.stderr,
                      cfg=cfg)
    ov = s["overlap"]
    print(f"inventory: {s['rows']} take(s); quality measured {s['measured']}, failed {s['failed']}; "
          f"overlap {ov['pairs']} pair(s), {ov['seconds']:.1f} s")
    for p in s["reports"]:
        print(f"report: {p}")
    return 0


def cmd_calibrate(a):
    from . import record
    from .calibrate import CalibrationError, audit, packets, refs, review, sample
    cfg = _load(a)
    root = C.ensure_data_root(cfg["profile"]["data"])
    try:
        if a.action == "sample":
            out, rep = sample.run(root, record.load(root).values(), cfg["calibrate"], a.round, a.source)
            print(f"calibrate sample: round {a.round}{f' ({a.source} takes)' if a.source else ''}: "
                  f"{len(out)} takes, {rep['minutes']} min, from a pool of "
                  f"{rep['pool']}; {rep['batches']} batch(es), {rep['review']} for the reviewer")
            for k, v in rep["strata"].items():
                print(f"  {k}: {v['drawn']} of {v['pool']}" + (f" ({v['forced']} forced)" if v["forced"] else ""))
            if rep["ineligible"]:
                print("  not eligible: " + ", ".join(f"{k} {v}" for k, v in sorted(rep["ineligible"].items())))
            if rep["missing_force"]:
                print("  forced but not eligible: " + ", ".join(rep["missing_force"]))
        elif a.action == "packets":
            got = packets.run(root, record.load(root), cfg, a.round)
            rd = root / "calibration" / a.round / "packets"
            for name, n in got.items():
                print(f"packet: {rd / (name + '.md')} ({n} takes)")
        elif a.action == "annotate":
            got = refs.annotate(root, cfg, a.round, review=a.review)
            print(f"calibrate annotate: {sum(got.values())} reference(s) from {len(got)} packet(s)"
                  + (f": {', '.join(got)}" if got else "; every packet already has its answer"))
        elif a.action == "agree":
            s = review.run(root, a.round)
            if s.get("takes"):
                print(f"calibrate agree: {s['takes']} takes; identical after normalization {s['exact_normalized']}, "
                      f"verbatim {s['exact_verbatim']}; distance {s['distance']} / {s['ref_tokens']} = "
                      f"{100 * s['distance_micro']:.2f} % ({100 * s['distance_macro']:.2f} % per take); "
                      f"{s['spans']} open span(s)")
            else:
                print("calibrate agree: no take has both references yet")
            print(f"report: {root / 'reports' / 'calibration.md'}")
        elif a.action == "audit":
            s = audit.run(root, cfg, a.round, against=a.against, evidence=a.evidence, lean=a.lean)
            if "waiting" in s:
                print(f"calibrate audit: round {a.round}: {s['takes']} takes drawn; packet {s['waiting']}. Write the "
                      f"answers to {s['answers']} (or set [annotator] audit_command), then run it again")
                return 0
            print(f"calibrate audit: round {a.round}: {len(s['takes'])} takes; ref_error "
                  + (f"{100 * s['ref_error']:.2f} % [{100 * s['ci'][0]:.2f}, {100 * s['ci'][1]:.2f}]"
                     if s["ref_error"] is not None else "unmeasured")
                  + f" ({s['mode']}); evidence: {s['evidence']}; lean: {s['lean']}"
                  + ("; partial" if s["partial"] else ""))
            if s["no_gate_reference"]:
                print(f"  no gate reference (tier {audit.FLOOR} or above) for {len(s['no_gate_reference'])}: "
                      + ", ".join(s["no_gate_reference"][:20]))
            if s["unanswered"]:
                print(f"  unanswered: {len(s['unanswered'])}: " + ", ".join(s["unanswered"][:20]))
        else:
            s = refs.collect(root, a.round)
            print(f"calibrate collect: {s['references']} reference(s) stored (tier reviewed), {s['resolved']} "
                  f"resolved, {s['marks']} uncertainty mark(s); {len(s['kept'])} kept the speaker's own reference")
            if s["missing"]:
                print(f"  missing: {len(s['missing'])}: {', '.join(s['missing'])}")
    except CalibrationError as e:
        sys.exit(str(e))
    return 0


def cmd_engines(a):
    from . import engines as E
    cfg = _load(a)
    if a.action == "list":
        from .backing import family_of
        for name, e in cfg["engine"].items():
            model = None
            try:
                model = E.get(cfg, name).describe()["model"]
                state = f"model {model}"
            except E.EngineError as x:
                state = f"unavailable: {x}"
            print(f"{name}  {e['kind']}  {'cloud' if C.is_cloud(e) else 'local'}  "
                  f"family {family_of(cfg['families'], name, model)}  {state}")
        return 0
    if not a.name:
        sys.exit("engines run: name the engine ([engine.<name>] in the profile)")
    ids = list(a.id or [])
    if a.ids:
        ids += [x.strip() for x in Path(a.ids).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = E.decodable(cfg, ids=ids or None, source=a.source)
    for i in sorted(set(ids) - {r["id"] for r in rows}):
        print(f"note: {i}: not in the store, or its audio is unreadable")
    sets = dict(s.split("=", 1) for s in a.set or [])
    files = {k: v for k, v in (("hotwords", a.hotwords), ("corrections", a.corrections)) if v}
    try:
        s = E.run(cfg, a.name, rows, variant=E.Variant(a.variant, sets, files), yes=a.yes, workers=a.workers,
                  force=a.force)
    except E.EngineError as e:
        sys.exit(f"engines run: {e}")
    sent = f"; {s['hours_sent']:.2f} h sent to a cloud service" if s["hours_sent"] else ""
    print(f"{s['engine']}: {s['takes']} take(s): {s['cached']} cached, {s['decoded']} decoded, {s['failed']} failed"
          f"{' (a rerun resumes them)' if s['failed'] else ''}{sent}; variant {s['variant']}, config {s['config_sha']}")
    print(f"hyps: {s['hyps']}")
    return 1 if s["failed"] else 0


def cmd_errors(a):
    from . import errors as E
    from . import record
    cfg = _load(a)
    root = C.ensure_data_root(cfg["profile"]["data"])
    try:
        if a.action == "packets":
            got = E.packets(root, list(record.load(root).values()), cfg, a.round, field=a.field,
                            split=None if a.split == "all" else a.split, min_tier=a.tier, engines=a.engine)
            rd = E.round_dir(root, a.round)
            print(f"errors packets: round {a.round}: {sum(got.values())} span(s) in {len(got)} packet(s)")
            for name, n in got.items():
                print(f"packet: {rd / 'packets' / (name + '.md')} ({n} spans)")
        elif a.action == "annotate":
            got = E.annotate(root, cfg, a.round)
            print(f"errors annotate: {sum(got.values())} label(s) from {len(got)} packet(s)"
                  + ("" if got else "; every packet already has its labels"))
        else:
            summary = E.collect(root, a.round)
            for label, s in summary.items():
                print(f"{label}: {s['spans']} spans, {s['edits']} edits, scored {s['errors']}: "
                      f"{'reconciled' if s['reconciled'] else 'NOT reconciled'}; "
                      f"unclassified {s['unclassified_spans']} span(s), {s['unclassified_edits']} edit(s)")
            print(f"report: {root / 'reports' / 'errors.md'}")
            if not all(s["reconciled"] for s in summary.values()):
                return 1
    except E.ErrorsError as e:
        sys.exit(str(e))
    return 0


def cmd_predict(a):
    from . import engines as E
    from . import predict as P
    cfg = _load(a)
    C.ensure_data_root(cfg["profile"]["data"])
    try:
        if a.action == "new":
            s = P.new(cfg, a.run, engine=a.engine, labels=a.labels, force=a.force)
            print(f"predict new: {s['run']}: prediction.md and gate.toml, engine {s['engine']}; {s['heldout']} "
                  f"held-out and {s['dev']} dev take(s) with a reference of tier reviewed or above")
            if s["warning"]:
                print(f"warning: label convention: {s['warning']}")
            print(f"next: write the prediction (every ‹…›), then `{C.APP} predict seal {a.run}`")
        elif a.action == "seal":
            s = P.seal(cfg, a.run)
            ids = s["snapshot"]["ids"]
            print(f"predict seal: {s['run']}: {s['predictions']} predicted measurement(s); {s['files']} file(s) "
                  f"sealed; held-out {ids['heldout']['n']} take(s) ({ids['heldout']['hours']:.2f} h), dev "
                  f"{ids['dev']['n']}" + "".join(f", {k} {v['n']}" for k, v in ids.items() if k.startswith("set-")))
            for n in s["snapshot"]["notes"]:
                print(f"  note: {n}")
            if s["snapshot"]["labels"]["warning"]:
                print(f"warning: label convention: {s['snapshot']['labels']['warning']}")
        else:
            s = P.status(cfg, a.run)
            print(f"run {a.run}: {s['status']}" + (f", sealed {s['seal']['at']}" if s.get("seal") else ", not sealed"))
            if s["edited_after_seal"]:
                print(f"  edited after the seal: {', '.join(s['edited_after_seal'])} (the run cannot complete)")
            v = s.get("verify")
            if v:
                print(f"  verified {v['candidate']['name']} at {v['at']}: gate {v['gate']}, {v['status']}")
                for r in v["incomplete"]:
                    print(f"    {r}")
            for k, h in (s.get("hours_sent") or {}).items():
                print(f"  cloud: {h:.2f} h sent to {k}")
    except (P.RunError, E.EngineError) as e:
        sys.exit(f"predict: {e}")
    return 0


def cmd_verify(a):
    from . import engines as E
    from . import predict as P
    from . import verify as V
    cfg = _load(a)
    sets = dict(s.split("=", 1) for s in a.set or [])
    files = {k: v for k, v in (("hotwords", a.hotwords), ("corrections", a.corrections)) if v}
    cands = a.candidate or []
    if not cands:
        sys.exit("verify: name the candidate (--candidate NAME)")
    if len(cands) > 1 and not a.dev:
        sys.exit("verify: held-out verifies one candidate; choose among several with --dev first")
    if len(cands) > 1 and (sets or files):
        sys.exit("verify: --set, --hotwords and --corrections describe one candidate")
    done = []
    try:
        for c in cands:
            done.append(V.verify(cfg, a.run, c, sets, files, dev=a.dev, yes=a.yes, workers=a.workers))
            _print_verify(done[-1])
    except (P.RunError, E.EngineError) as e:
        sys.exit(f"verify: {e}")
    if a.dev and len(done) > 1:
        print(f"dev: most items passed, then the lowest error rate: {V.best(done)['candidate']['name']}")
    return 0 if a.dev or done[-1]["status"] == "complete" else 1


def _print_verify(s):
    passed = sum(1 for i in s["items"] if i["ok"])
    print(f"{'dev' if s['dev'] else 'held-out'}: {s['candidate']['name']}: gate {s['gate']} ({passed} of "
          f"{len(s['items'])} items); {s['scored']} of {s['takes']} take(s) scored"
          + ("" if s["dev"] else f"; run {s['status']}"))
    for w in s["warnings"]:
        print(f"  warning: {w}")
    for r in s.get("incomplete", []):
        print(f"  incomplete: {r}")
    print(f"  result: {s['result']}")


def cmd_tune_lora(a):
    from . import engines as E
    from . import predict as P
    from .tune import lora_funasr_nano as L
    cfg = _load(a)
    try:
        if a.action == "commands":
            print(L.commands(cfg, a.name), end="")
            return 0
        if not a.run:
            sys.exit(f"tune {L.PLUGIN} {a.action}: name the sealed run (--run RUN)")
        if a.action == "bundle":
            s = L.bundle(cfg, a.name, a.run, root=a.root, asrbench=a.asrbench, cpu=a.cpu, tokenizer=a.tokenizer,
                         label_fixes=a.label_fixes, relabel=a.relabel, relabel_from=a.relabel_from, repair=a.repair,
                         term_floor=a.term_floor, clean_args=a.clean or [], replay_zh=a.replay_zh,
                         replay_en=a.replay_en)
            tr, va = s["clean"]["train"], s["clean"]["valid"]
            print(f"bundle {a.name}: {tr['segments']} train ({tr['hours']} h) and {va['segments']} valid "
                  f"({va['hours']} h) segments, labels " + ", ".join(f"{k} ({v})" for k, v in
                                                                      s["convention"]["labels"].items()))
            print(f"bundle: {s['dir']}\n")
            print(L.commands(cfg, a.name), end="")
        elif a.action == "receive":
            made = L.receive(cfg, a.name, a.run, export=a.export, gpu_minutes=a.gpu_minutes,
                             host_deleted=a.host_deleted)
            for c, state in made:
                print(f"candidate {c}: {'made' if state == 'new' else 'already received'}")
            if a.gpu_minutes is not None:
                print(f"run {a.run}: {a.gpu_minutes:g} GPU minutes recorded")
            if a.host_deleted:
                print(f"run {a.run}: bundle {a.name}'s deletion from the GPU host recorded")
            if made:
                print(f"next: `{C.APP} tune {L.PLUGIN} pick --run {a.run} --name {a.name}` (dev), then verify the "
                      f"choice")
        else:
            done, best = L.pick(cfg, a.name, a.run, workers=a.workers, yes=a.yes)
            for s in done:
                _print_verify(s)
            name = best["candidate"]["name"]
            print(f"dev: most items passed, then the lowest error rate: {name}")
            print(f"next: `{C.APP} verify --run {a.run} --candidate {name}` (held-out, once)")
    except (L.TuneError, P.RunError, E.EngineError) as e:
        sys.exit(f"tune {L.PLUGIN}: {e}")
    return 0


def cmd_tune(a):
    from . import engines as E
    from . import predict as P
    from .tune import TuneError, corrections, hotwords, settings
    cfg = _load(a)
    try:
        run = P.require_sealed(cfg, a.run)
        if a.plugin == "corrections":
            s = corrections.mine(cfg, run, a.round, a.name, a.min_count, a.engine, a.force, a.yes, a.workers)
            print(f"tune corrections: {len(s['kept'])} rule(s) kept of {s['proposed']} pair(s) proposed; "
                  f"candidate {s['candidate']}")
            for c in s["kept"]:
                print(f"  {'zh:' if c['zh'] else ''}{c['mishearing']} -> {c['intended']}: {c['count']} span(s); fires "
                      f"on {c['fires']} dev take(s), {c['better']} better, {c['worse']} worse")
            for why, n in s["dropped"].most_common():
                print(f"  dropped {n}: {why}")
        elif a.plugin == "hotwords":
            s = hotwords.build(cfg, run, a.name, a.sources or (), a.limit, a.force, a.yes, a.workers)
            print(f"tune hotwords: {len(s['kept'])} kept, {len(s['added'])} added of {s['ranked']} ranked; "
                  f"candidate {s['candidate']}")
            for t, m, o in s["added"]:
                print(f"  + {t}: missed {m} of {o} on dev")
        else:
            sets = dict(x.split("=", 1) for x in a.set or [])
            s = settings.build(cfg, run, a.name, sets, a.force, a.yes, a.workers)
            print(f"tune settings: {', '.join(f'{k}={v}' for k, v in s['set'].items())}; candidate {s['candidate']}")
    except (TuneError, P.RunError, E.EngineError) as e:
        sys.exit(f"tune: {e}")
    ab = s["ab"]
    passed = sum(1 for i in ab["items"] if i["ok"])
    rate = ab["extras"]["lang"]["all"]["rate"]
    print(f"dev A/B: gate {ab['gate']} ({passed} of {len(ab['items'])} items); error rate "
          f"{rate['base'] if rate['base'] is None else round(rate['base'], 2)} -> "
          f"{rate['cand'] if rate['cand'] is None else round(rate['cand'], 2)} % on {ab['scored']} take(s)")
    print(f"  result: {ab['result']}")
    print(f"next: `{C.APP} verify --run {a.run} --candidate {a.name}` on held-out, once")
    return 0


def cmd_select(a):
    from . import select
    s = select.run(_load(a))
    print(f"select: {s['takes']} take(s), {s['assessed']} assessed, {s['excluded']} excluded "
          f"({s['hours_excluded']:.3f} h; " + (", ".join(f"({k}) {v}" for k, v in sorted(s["by_clause"].items()))
                                              or "none") + ")")
    print(f"report: {s['report']}")
    return 0


def cmd_split(a):
    from . import split
    try:
        s = split.run(_load(a))
    except split.SplitRuleChanged as e:
        sys.exit(f"split: {e}")
    print(f"split: {s['assigned']} take(s) newly assigned")
    for k, c in sorted(s["by_kind"].items()):
        print(f"  {k}: dev {c.get('dev', 0)} ({c.get('dev_h', 0) / 3600:.2f} h), heldout {c.get('heldout', 0)} "
              f"({c.get('heldout_h', 0) / 3600:.2f} h)" + (f", none {c['none']}" if c.get("none") else ""))
    return 0


def cmd_export(a):
    from . import export
    try:
        s = export.export(_load(a), fmt=a.format, label=a.label, tier=a.tier, valid=a.valid, out=a.out,
                          speakers=a.speakers, passes=a.passes or (), family=a.family)
    except export.ExportError as e:
        sys.exit(f"export: {e}")
    print(f"export: {s['train']} train, {s['valid_takes']} valid ({s['hours']:.2f} h) -> {s['out']}")
    for k, v in sorted(s["skipped"].items(), key=lambda kv: -kv[1]):
        print(f"  skipped {v}: {k}")
    for k, v in sorted(s["segments_left_out"].items()):
        print(f"  segments left out {v}: {k}")
    return 0


def cmd_speakers(a):
    from . import speakers
    cfg = _load(a)
    try:
        if a.action == "fetch":
            speakers.fetch(cfg, a.script)
        elif a.action == "scan":
            speakers.scan(cfg, a.script, a.workers)
        elif a.action == "voice":
            if not a.ids:
                sys.exit("speakers voice: --ids FILE (takes you know are you alone), one or more")
            speakers.voice(cfg, a.ids, a.script)
        else:
            print("speakers: " + ", ".join(f"{k} {v}" for k, v in sorted(speakers.split(cfg, a.script).items())))
    except speakers.SpeakersError as e:
        sys.exit(str(e))
    return 0


def cmd_migrate(a):
    from . import migrate as M
    cfg = _load(a)
    try:
        s = M.migrate(cfg["profile"]["data"], cfg, import_dirs=a.import_recipe or ())
    except M.MigrateError as e:
        sys.exit(f"migrate: {e}")
    if s.get("already"):
        print(f"migrate: {cfg['profile']['data']} is schema 2 already")
    else:
        print(f"migrate: schema 1 -> 2: {s['takes']} take(s), {s['labels']} reference label(s), "
              f"{s['engine_labels']} engine label(s); backup {s['backup']}")
        if s["untiered"]:
            print(f"  {len(s['untiered'])} reference(s) without a tier (tier null; `calibrate collect --round` "
                  f"reclaims them): {', '.join(s['untiered'])}")
        for o in s["other_v1_stores"]:
            print(f"  another schema-1 store, not migrated: {o}")
    for i in s["imports"]:
        print(f"import-recipe {i['dir']}: {i['segments']} segment(s) by {i['mapping']}; {i['labels_added']} label(s) "
              f"and {i['decisions_added']} decision(s) added, {i['relabelled']} relabelled")
        if i["unmapped"]:
            print(f"  not imported, {len(i['unmapped'])}: " + "; ".join(i["unmapped"][:20])
                  + (" …" if len(i["unmapped"]) > 20 else ""))
    return 0


def cmd_segment(a):
    from . import segment as S
    cfg = _load(a)
    C.ensure_data_root(cfg["profile"]["data"])
    try:
        s = S.run(cfg, ids=a.id, asrbench_spec=a.asrbench, workers=a.workers)
    except S.SegmentError as e:
        sys.exit(str(e))
    for n in s["notes"]:
        print(n)
    for w in s["warnings"]:
        print(f"warning: {w}")
    c = s["constants"]
    print(f"segment: rule {s['rule']} ({s['from']}: whole {c['whole_max_s']:g} s, pause {c['pause_ms']} ms, max "
          f"{c['max_s']:g} s; chunker {s['chunker']}): {s['takes']} take(s), {s['cut']} cut, {s['cached']} already "
          f"cut; {s['added']} segment(s) added, {s['superseded']} superseded")
    print("  " + (", ".join(f"{k} {v}" for k, v in sorted(s["by_category"].items())) or "no segments"))
    if s["unreadable"]:
        print(f"  {s['unreadable']} take(s) without readable audio")
    for i in s["missing"]:
        print(f"note: {i}: not in the store")
    return 0


def cmd_backing(a):
    from . import backing
    s = backing.run(_load(a), ids=a.id)
    print(f"backing: votes on {s['labels']} label(s), {s['updated']} updated")
    for cand, c in s["candidates"].items():
        print(f"  a {cand} candidate: {c['references']} reference(s), {c['unmeasured']} unmeasured; voters "
              + ("; ".join(f"{k} ({n})" for k, n in sorted(c["voters"].items())) or "none"))
    if s["unknown"]:
        print("  outputs of no declared family (they never vote; declare them under [families]): "
              + ", ".join(f"{e} {n}" for e, n in sorted(s["unknown"].items())))
    if s["too_long"]:
        print(f"  {len(s['too_long'])} label(s) too long to align: see the report")
    print(f"report: {s['report']}")
    return 0


def cmd_labels(a):
    from . import labels as L
    cfg = _load(a)
    if a.action == "ingest-recipe":
        from . import migrate as M
        if not a.dirs:
            sys.exit("labels ingest-recipe: name the recipe data dir(s) (prepare.py's --out)")
        for d in a.dirs:
            try:
                i = M.import_recipe(cfg["profile"]["data"], d)
            except M.MigrateError as e:
                sys.exit(f"labels ingest-recipe: {e}")
            print(f"labels ingest-recipe {i['dir']}: {i['segments']} segment(s) by {i['mapping']}; "
                  f"{i['labels_added']} label(s) and {i['decisions_added']} decision(s) added, "
                  f"{i['relabelled']} relabelled")
            if i["unmapped"]:
                print(f"  not imported, {len(i['unmapped'])}: " + "; ".join(i["unmapped"][:20])
                      + (" …" if len(i["unmapped"]) > 20 else ""))
        return 0
    if a.action == "consensus":
        s = L.write_consensus(cfg, ids=a.id)
        print(f"labels consensus: {s['labels']} of {s['takes']} take(s) have a consensus ({s['added']} new "
              f"label(s)); {s['written']} reference(s) written")
        for why, n in sorted(s["refused"].items()):
            print(f"  none for {n}: {why}")
        return 0
    s = L.resolve_references(cfg["profile"]["data"], passes=a.passes or ())
    print(f"labels resolve: {s['resolved']} of {s['takes']} take(s) resolved at tier consensus or above"
          + (f" through {', '.join(a.passes)}" if a.passes else "") + f"; {s['written']} reference(s) written")
    if s["kept"]:
        print(f"  kept a stronger stored reference with no label row: {', '.join(s['kept'])}")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog=C.APP, description="A personal speech-recognition improvement loop.")
    ap.add_argument("--config", help=f"the profile (default ${C.ENV_CONFIG}, else "
                                     f"$XDG_CONFIG_HOME/{C.APP}/config.toml)")
    sub = ap.add_subparsers(dest="verb", required=True)

    p = sub.add_parser("config", help="init | show | check the profile")
    p.add_argument("action", choices=["init", "show", "check"])
    p.add_argument("--force", action="store_true", help="init: rewrite an existing profile")
    p.set_defaults(fn=cmd_config)

    p = sub.add_parser("inventory", help="read every source into the store, measure quality and language, flag "
                                         "overlap between sources, write reports/inventory.md and reports/quality.md")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="quality workers (default 8)")
    p.add_argument("--remeasure", action="store_true", help="measure every take again, not only new or stale ones")
    p.add_argument("--no-quality", action="store_true", help="skip the audio measurement (language and reports only)")
    p.add_argument("--labels-are-truth", action="store_true",
                   help="a folder source's <name>.txt is the reference (tier label), not only a recorded output")
    p.add_argument("--materialize", action="store_true",
                   help="first copy every superwhisper source's WAVs and meta.json under the data root, reading "
                        "iCloud-dataless files once (prints the bytes; copies only with --yes)")
    p.add_argument("--yes", action="store_true", help="--materialize: copy after printing the bytes")
    p.set_defaults(fn=cmd_inventory)

    p = sub.add_parser("calibrate", help="build references for a sample of takes: sample, packets, annotate, "
                                         "agree, collect; audit: a second, independent reference for a subset "
                                         "(docs/calibration.md)")
    p.add_argument("action", choices=["sample", "packets", "annotate", "agree", "collect", "audit"])
    p.add_argument("--round", default="r1", help="the calibration round (default r1)")
    p.add_argument("--against", help="audit: an existing reference set (JSONL {id, reference}) in place of the "
                                     "audit packet's answers")
    p.add_argument("--evidence", help="audit: what the audit reader used (e.g. listener)")
    p.add_argument("--lean", help="audit: the engine the gate references lean towards, when known (e.g. base)")
    p.add_argument("--review", action="store_true", help="annotate: run the blind reviewer's packet")
    p.add_argument("--source", choices=sorted(C.SOURCE_KINDS),
                   help="sample: draw only takes from this source kind (a corpus's own round)")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("errors", help="error spans per engine, classified into classes with fix routes: packets, "
                                      "annotate, collect")
    p.add_argument("action", choices=["packets", "annotate", "collect"])
    p.add_argument("--round", default="e1", help="the errors round (default e1)")
    p.add_argument("--field", default="text", choices=["text", "text_raw"],
                   help="packets: the output field (default text, after corrections)")
    p.add_argument("--split", default="dev", choices=["dev", "heldout", "all"], help="packets: the takes (default dev)")
    p.add_argument("--tier", default="reviewed", help="packets: the weakest reference tier (default reviewed)")
    p.add_argument("--engine", action="append", help="packets: only this output label (repeatable)")
    p.set_defaults(fn=cmd_errors)

    p = sub.add_parser("engines", help="list the profile's engines | run one over the store (cached, resumable)")
    p.add_argument("action", choices=["list", "run"])
    p.add_argument("name", nargs="?", help="run: the engine ([engine.<name>])")
    p.add_argument("--id", action="append", help="run: only this take id (repeatable)")
    p.add_argument("--ids", help="run: only the take ids in this file, one per line")
    p.add_argument("--source", choices=sorted(C.SOURCE_KINDS), help="run: only takes from this source kind")
    p.add_argument("--variant", default="base", help="run: the variant's name (default base)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="run: a setting the variant changes")
    p.add_argument("--hotwords", help="run: the variant's hotwords file, in place of the profile's")
    p.add_argument("--corrections", help="run: the variant's corrections file, in place of the profile's")
    p.add_argument("--workers", type=int, help="run: parallel processes (default the engine's parallel)")
    p.add_argument("--yes", action="store_true", help="run: send a cloud batch over the engine's ceiling_hours")
    p.add_argument("--force", action="store_true", help="run: decode again even what is cached")
    p.set_defaults(fn=cmd_engines)

    p = sub.add_parser("predict", help="new | seal | status: write a run's prediction and gate, and seal them "
                                       "before any of its numbers exist (docs/predict.md)")
    p.add_argument("action", choices=["new", "seal", "status"])
    p.add_argument("run", help="the run id: <data>/runs/<run>/")
    p.add_argument("--engine", help="new: the engine base and candidate decode through (default: the profile's only "
                                    "decoding engine)")
    p.add_argument("--labels", help="new: the tune's training labels (an export dir), for the label-convention check")
    p.add_argument("--force", action="store_true", help="new: rewrite an unsealed run's prediction.md and gate.toml")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("verify", help="decode base and candidate on a sealed run's held-out takes; result.md holds "
                                      "the gate and the predictions against the measurements")
    p.add_argument("--run", required=True, help="the sealed run")
    p.add_argument("--candidate", action="append", help="the candidate: <data>/candidates/<name>/candidate.json, "
                                                        "or the name for --set/--hotwords/--corrections; with --dev, "
                                                        "repeatable")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="a setting the candidate changes")
    p.add_argument("--hotwords", help="the candidate's hotwords file")
    p.add_argument("--corrections", help="the candidate's corrections file")
    p.add_argument("--dev", action="store_true", help="an A/B on the dev takes, to choose a candidate; held-out "
                                                      "untouched and the run's status unchanged")
    p.add_argument("--yes", action="store_true", help="send a cloud batch over the engine's ceiling_hours (the "
                                                      "sealed prediction must also carry a cloud_hours row)")
    p.add_argument("--workers", type=int, help="parallel decode processes (default the engine's parallel)")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("tune", help="build a candidate for a sealed run: corrections | hotwords | settings (an A/B on "
                                    "dev, docs/predict.md § Tuning) | lora-funasr-nano (recipes/funasr-nano/README.md)")
    tune = p.add_subparsers(dest="plugin", required=True)
    plugins = {"corrections": "mined mishearing -> intended rules added to the snapshot's table",
               "hotwords": "the snapshot's hotwords plus the named terms most missed on dev",
               "settings": "one config delta"}
    for plugin, what in plugins.items():
        q = tune.add_parser(plugin, help=what)
        q.add_argument("--run", required=True, help="the sealed run")
        q.add_argument("--name", required=True, help="the candidate: <data>/candidates/<name>/")
        if plugin == "corrections":
            q.add_argument("--round", default="e1", help="the errors round whose classified spans to mine (default e1)")
            q.add_argument("--engine", action="append", help="only spans of this output label (repeatable)")
            q.add_argument("--min-count", type=int, default=2, help="spans a pair needs (default 2)")
        elif plugin == "hotwords":
            q.add_argument("--from", dest="sources", action="append", help="another list of candidate terms, e.g. "
                                                                           "recipes/funasr-nano/terms.py's (repeatable)")
            q.add_argument("--limit", type=int, default=50, help="the list's length (default megavoice's 50)")
        else:
            q.add_argument("--set", action="append", metavar="KEY=VALUE", help="the delta (repeatable)")
        q.add_argument("--force", action="store_true", help="rebuild an existing candidate")
        q.add_argument("--yes", action="store_true", help="send a cloud batch over the engine's ceiling_hours")
        q.add_argument("--workers", type=int, help="parallel decode processes")
        q.set_defaults(fn=cmd_tune)
    q = tune.add_parser("lora-funasr-nano", help="a LoRA fine-tune of Fun-ASR-Nano (recipes/funasr-nano/README.md): "
                                                 "bundle | commands | receive | pick")
    q.add_argument("action", choices=["bundle", "commands", "receive", "pick"])
    q.add_argument("--name", required=True, help="the bundle, <data>/lora/<name>/; its candidates are "
                                                 "<name>-<checkpoint>")
    q.add_argument("--run", help="the sealed run (bundle, receive, pick)")
    q.add_argument("--root", help="bundle: the FunASR root prepare decodes with (default: the gate engine's)")
    q.add_argument("--asrbench", help="bundle: mega-asr's asrbench, or a mega-asr checkout to build it from; needed "
                                      "for takes longer than the engine's whole_max")
    q.add_argument("--cpu", action="store_true", help="bundle: prepare decodes on the CPU")
    q.add_argument("--tokenizer", help="bundle: the Qwen3 tokenizer.json (default: downloaded once)")
    q.add_argument("--label-fixes", help="bundle: the labels' own mishearings of your names, TSV mishearing TAB "
                                         "intended")
    q.add_argument("--relabel-from", metavar="LABEL", help="bundle: write labels in the words of this output in the "
                                                           "store (the recognizer your references follow)")
    q.add_argument("--relabel", help="bundle: the same from a file, JSONL {id, text} over the segments")
    q.add_argument("--repair", action="store_true", help="bundle: with a relabel, write the term Jev names into a "
                                                         "flagged label (TYPESAFE_API_KEY)")
    q.add_argument("--term-floor", type=int, default=0, help="bundle: repeat the train rows of a name fewer rows hold")
    q.add_argument("--replay-zh", type=float, default=0.10, help="bundle: public Mandarin replay, a share of the "
                                                                 "result's hours (default 0.10)")
    q.add_argument("--replay-en", type=float, default=0.05, help="bundle: public English replay (default 0.05)")
    q.add_argument("--clean", action="append", metavar="ARG", help="bundle: one more clean.py argument, e.g. "
                                                                   "--clean=--relabel-min-latin=0 (repeatable)")
    q.add_argument("--export", help="receive: the exports (default <bundle>/export/)")
    q.add_argument("--gpu-minutes", type=float, help="receive: the GPU minutes the training took, the run's cost")
    q.add_argument("--host-deleted", action="store_true", help="receive: record that the bundle's data is deleted "
                                                               "on the GPU host")
    q.add_argument("--workers", type=int, help="pick: parallel decode processes")
    q.add_argument("--yes", action="store_true", help="pick: send a cloud batch over the engine's ceiling_hours")
    q.set_defaults(fn=cmd_tune_lora)

    p = sub.add_parser("select", help="apply the exclusion rule per take; write reports/selection.md")
    p.set_defaults(fn=cmd_select)

    p = sub.add_parser("split", help="assign dev/heldout to the takes that have none (an assigned take never moves)")
    p.set_defaults(fn=cmd_split)

    p = sub.add_parser("export", help="write dev takes for a tune step: a manifest or a takes folder")
    p.add_argument("--format", choices=["manifest", "folder"], default="manifest")
    p.add_argument("--label", default="reference", help="reference (default), or an engine whose output is the label")
    p.add_argument("--tier", default="reviewed", help="with --label reference: the lowest tier, engine included "
                                                      "(default reviewed)")
    p.add_argument("--pass", dest="passes", action="append", metavar="PASS",
                   help="follow derived labels and apply the decisions of this pass (repeatable; default none)")
    p.add_argument("--family", help="the family of the model this export trains ([families]): its own consensus "
                                    "labels are left out")
    p.add_argument("--valid", type=float, default=0.1, help="share of dev days drawn into valid (default 0.1)")
    p.add_argument("--speakers", choices=["single", "any"], default="single",
                   help="single (default): leave out takes the speakers step found multi or unsure")
    p.add_argument("--out", help="the export dir (default <data>/exports/<label>-<tier>); must be empty")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("speakers", help="fetch | scan | voice | split: the optional single-vs-multi speaker step")
    p.add_argument("action", choices=["fetch", "scan", "voice", "split"])
    p.add_argument("--ids", action="append", help="voice: a file of take ids that are you alone (repeatable)")
    p.add_argument("--script", help="the recipe's speakers.py (default recipes/funasr-nano/speakers.py)")
    p.add_argument("--workers", type=int, default=4, help="scan: processes (default 4)")
    p.set_defaults(fn=cmd_speakers)

    p = sub.add_parser("migrate", help="migrate a schema-1 store to schema 2 (backup first; docs/dataset.md), and "
                                       "import a recipe dir's labels and decisions")
    p.add_argument("--import-recipe", action="append", metavar="DIR",
                   help="a recipe data dir (segments.jsonl, train/valid.jsonl, decisions.jsonl) to import (repeatable)")
    p.set_defaults(fn=cmd_migrate)

    p = sub.add_parser("segment", help="cut every take as megavoice's runtime does (asrbench split -whole at the "
                                       "take.* constants); write segments.jsonl")
    p.add_argument("--id", action="append", help="only this take id (repeatable)")
    p.add_argument("--asrbench", help="mega-asr's asrbench (default [segment] asrbench, $MEGA_ASR_ASRBENCH, PATH)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel cuts (default 8)")
    p.set_defaults(fn=cmd_segment)

    p = sub.add_parser("labels", help="resolve: write every take's reference view from labels.jsonl; "
                                      "ingest-recipe: a recipe data dir's texts and decisions as derived rows; "
                                      "consensus: a consensus label where 3 or more families agree")
    p.add_argument("action", choices=["resolve", "ingest-recipe", "consensus"])
    p.add_argument("--id", action="append", help="consensus: only this take id (repeatable)")
    p.add_argument("dirs", nargs="*", metavar="DIR", help="ingest-recipe: recipe data dirs (segments.jsonl, "
                                                        "train/valid.jsonl, decisions.jsonl, clean-report.json)")
    p.add_argument("--pass", dest="passes", action="append", metavar="PASS",
                   help="follow derived labels of this pass (repeatable; default none: the plain label)")
    p.set_defaults(fn=cmd_labels)

    p = sub.add_parser("backing", help="which declared families heard each label token: votes on every take label, "
                                       "reports/backing.md")
    p.add_argument("--id", action="append", help="only this take id (repeatable)")
    p.set_defaults(fn=cmd_backing)

    p = sub.add_parser("check", help="private: refuse private values in the repo's committable files and staged diff")
    p.add_argument("what", choices=["private"])
    p.add_argument("--repo", default=".", help="the repo to check (default: the current directory)")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("score", help="error rates of every output against the references, per split and language "
                                       "or device class")
    p.add_argument("--tier", default="reviewed", choices=["consensus", "edit", "reviewed", "label"],
                   help="the weakest reference tier scored (default reviewed)")
    p.add_argument("--mode", action="append", choices=["normalized", "verbatim", "asrbench", "folded"],
                   help="repeatable (default normalized and verbatim)")
    p.add_argument("--terms", help="named terms, one per line: adds term hits")
    p.add_argument("--by", choices=["lang", "class"], default="lang",
                   help="the per-group table: language (default) or device class")
    p.add_argument("--resamples", type=int, default=10000, help="paired bootstrap resamples (default 10000)")
    p.add_argument("--json", help="also write every cell here")
    p.set_defaults(fn=cmd_score)
    return ap


def main(argv=None):
    from .record import RecordError
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except RecordError as e:
        sys.exit(f"{a.verb}: {e}")


if __name__ == "__main__":
    sys.exit(main())
