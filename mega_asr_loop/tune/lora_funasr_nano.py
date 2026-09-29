"""The lora-funasr-nano tune plugin: a LoRA fine-tune of Fun-ASR-Nano through recipes/funasr-nano/, for a sealed run.

  bundle    the run's training labels (gate.toml `labels`: a folder export) -> prepare.py over the store's own
            segments (the export's, or cut now by `segment` for a take the export found uncut; a segment's own label
            where the export gives one, else the take's text realigned) -> terms.py (the term list, from the labels
            and the sealed vocabulary) -> clean.py (the sealed corrections, hotword prompts, the export's
            train/valid) -> `labels ingest-recipe` (clean's texts and decisions back into the store as derived rows)
            -> <data>/lora/<name>/: data/ (train.jsonl, valid.jsonl, seg/, the step reports), recipe/ (the scripts
            as the GPU host runs them), bundle.json (inputs, counts per segment category, the label convention, the
            label and decision ids used and derived) and commands.md (the GPU host's runbook)
  commands  print that runbook. The loop does no remote execution: you or your agent run it on the GPU host you
            choose, and it ends by deleting the data there
  receive   the exports that came back (<bundle>/export/<checkpoint>/qwen3-0.6b-q8_0.gguf) -> one candidate each,
            <data>/candidates/<name>-<checkpoint>/, pointing the gate engine's LLM at the file; --gpu-minutes and
            --host-deleted record the run's GPU time and the deletion on the GPU host in run.json
  pick      verify --dev over the bundle's candidates: the checkpoint is chosen through the engine on dev takes, never
            by the trainer's validation loss, which measures agreement with the labels' convention (decision 13)

Decision 37's order is enforced: `bundle` refuses a run that is not sealed, and the sealed gate must name the
training labels (`predict new --labels <export>`), so its convention check saw exactly what trains.
"""
import datetime
import importlib.util
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .. import labels as L
from .. import migrate as M
from .. import predict as P
from .. import record as R
from .. import segment as S
from .. import verify as V
from ..engines.base import BASE, file_sha
from . import TuneError, candidate_dir, save_candidate

PLUGIN = "lora-funasr-nano"
RECIPE = Path(__file__).resolve().parents[2] / "recipes" / "funasr-nano"
SCRIPTS = ("prepare.py", "terms.py", "clean.py", "replay.py", "export.py", "cpu_train.py", "finetune.sh", "setup.sh",
           "requirements.txt")
LLM = "qwen3-0.6b-q8_0.gguf"
ENCODER = "funasr-encoder-f16.gguf"
REPLAY = {"zh": ("aishell1", 4500), "en": ("librispeech", 1100)}  # replay.py's set, label --limit


class LoraError(TuneError):
    pass


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def bundle_dir(cfg, name):
    if not P.RUN_ID.fullmatch(name or ""):
        raise LoraError(f"a bundle name is letters, digits, '.', '_' or '-': {name!r}")
    return Path(cfg["profile"]["data"]) / "lora" / name


def read_bundle(cfg, name):
    b = bundle_dir(cfg, name)
    try:
        return b, json.loads((b / "bundle.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoraError(f"no bundle {name} ({b}); make it with `mega-asr-loop tune {PLUGIN} bundle --run <run> "
                        f"--name {name}`") from None


def llm_key(eng):
    """The variant setting that points the engine at another LLM file."""
    if eng.kind == "funasr-cli":
        return "llm"
    if eng.kind == "megavoice" and eng.ecfg["engine"] == "funasr":
        return "asr.funasr.llm"
    raise LoraError(f"engine {eng.name} does not decode with Fun-ASR-Nano, so a tuned LLM file cannot be verified "
                    f"through it: gate the run on a funasr-cli engine or a megavoice engine with engine = \"funasr\"")


def funasr_root(cfg, eng, root=None):
    """The FunASR root prepare.py decodes with: --root, else the gate engine's."""
    if root:
        return str(Path(root).expanduser())
    if eng.kind == "funasr-cli":
        return eng.ecfg["root"]
    r = eng.effective(BASE).get("asr", {}).get("funasr", {}).get("root")
    if not r:
        raise LoraError(f"engine {eng.name}: megavoice names no asr.funasr.root; give --root (bin/llama-funasr-cli "
                        f"and models/)")
    return r


def _python(script, needs=()):
    """How to run a recipe script: this interpreter when it has the script's imports, else `uv run --script`, which
    installs the script's inline dependencies."""
    if all(importlib.util.find_spec(m) for m in needs):
        return [sys.executable, str(script)]
    if shutil.which("uv"):
        return ["uv", "run", "--quiet", "--script", str(script)]
    raise LoraError(f"{script.name} needs {', '.join(needs)}: install the `train` extra, or uv")


def _step(name, argv):
    print(f"{PLUGIN}: {name}", file=sys.stderr, flush=True)
    p = subprocess.run([str(a) for a in argv])
    if p.returncode:
        raise LoraError(f"{name} exited {p.returncode}")


def _labels(run, snap):
    """The sealed run's training labels: the folder export gate.toml names, as it was at the seal."""
    d = run.gate()["gate"]["labels"]
    if not d:
        raise LoraError(f"run {run.id}: gate.toml names no training labels; export them (`mega-asr-loop export "
                        f"--format folder`) and name the export in a new run (`predict new <run> --labels <dir>`)")
    d = Path(d)
    try:
        info = json.loads((d / "export.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LoraError(f"labels {d}: no readable export.json ({e})") from None
    if info.get("format") != "folder":
        raise LoraError(f"labels {d}: a {info.get('format')} export; the recipe reads a folder export "
                        f"(`mega-asr-loop export --format folder`), named in a new run")
    rows = [json.loads(x) for x in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if info.get("conventions") != (snap.get("labels") or {}).get("conventions"):
        raise LoraError(f"labels {d}: changed since the seal (conventions {info.get('conventions')}, sealed "
                        f"{(snap.get('labels') or {}).get('conventions')}); new labels are a new run")
    return d, info, rows


def _relabel_from(data, names, store, label):
    """[{id, text}] for the whole-take segments whose take holds a `label` output, and their conventions."""
    out, conv = [], Counter()
    for s in (json.loads(x) for x in (data / "segments.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()):
        row = store.get(names.get(s["clip"]))
        if s.get("cut") or not row:
            continue
        lab = L.output_label(row, label)
        if lab is not None:
            out.append({"id": s["id"], "text": lab["text"]})
            conv[lab["convention"]] += 1
    return out, conv


def store_segments(cfg, rows, store, asrbench=None):
    """[{clip, take, label, segments}] for prepare.py --segments: the export's segments of each take, or the store's
    current cut for a take the export found uncut (cut now when it has none)."""
    todo = [store[r["id"]] for r in rows if not r.get("segments") and r["id"] in store]
    cut = {}
    if todo:
        spec = os.path.expanduser(asrbench) if asrbench and os.path.isfile(os.path.expanduser(asrbench)) else None
        try:
            got, _ = S.ensure(cfg, todo, S.resolve(cfg, spec))
        except S.SegmentError as e:
            raise LoraError(f"{e} (bundle trains on the runtime's own segments)") from None
        cut = {t: [{k: sg[k] for k in ("id", "n", "category", "start_s", "end_s", "wav")} for sg in v]
               for t, v in got.items()}
    out = []
    for r in rows:
        segs = r.get("segments") or cut.get(r["id"])
        if not segs:
            raise LoraError(f"labels: take {r['id']} has no readable audio to cut (`mega-asr-loop segment`)")
        out.append({"clip": r["name"], "take": r["id"], "label": r.get("label"), "segments": segs})
    return out


def categories(data):
    """{category: {segments, kept}} over prepare's segments and clean's decisions."""
    kept = {}
    if (data / "decisions.jsonl").is_file():
        for x in (json.loads(y) for y in (data / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
                  if y.strip()):
            kept[x["id"]] = x["decision"].split(":")[0] in ("train", "valid")
    out = {}
    for sg in (json.loads(y) for y in (data / "segments.jsonl").read_text(encoding="utf-8").splitlines() if y.strip()):
        c = out.setdefault(sg.get("category") or "uncut", {"segments": 0, "kept": 0})
        c["segments"] += 1
        c["kept"] += kept.get(sg["id"], False)
    return out


def bundle(cfg, name, rid, root=None, asrbench=None, cpu=False, tokenizer=None, label_fixes=None, relabel=None,
           relabel_from=None, repair=False, term_floor=0, clean_args=(), replay_zh=0.10, replay_en=0.05):
    """Prepare and clean the sealed run's training labels into <data>/lora/<name>/. Returns bundle.json."""
    run = P.require_sealed(cfg, rid)
    snap, g = run.snapshot(), run.gate()["gate"]
    eng = P.engine_for(cfg, g["engine"])
    key = llm_key(eng)
    if relabel and relabel_from:
        raise LoraError("--relabel and --relabel-from are one choice")
    if repair and not (relabel or relabel_from):
        raise LoraError("--repair works on a relabel (--relabel-from or --relabel)")
    if not (0 <= replay_zh < 1 and 0 <= replay_en < 1 and replay_zh + replay_en < 1):
        raise LoraError("replay shares are fractions of the result's hours, together below 1")
    for flag, f in (("--label-fixes", label_fixes), ("--relabel", relabel), ("--tokenizer", tokenizer)):
        if f and not os.path.isfile(os.path.expanduser(f)):
            raise LoraError(f"{flag}: no file at {f}")
    if not RECIPE.is_dir():
        raise LoraError(f"no recipe at {RECIPE}: run the loop from its checkout")
    b = bundle_dir(cfg, name)
    if (b / "bundle.json").exists():
        raise LoraError(f"bundle {name} exists ({b}); another bundle is another name")
    labels, info, rows = _labels(run, snap)
    store = R.load(cfg["profile"]["data"])
    heldout = set(run.ids("heldout"))
    leak = [r["id"] for r in rows if r["id"] in heldout or P._tag((store.get(r["id"]) or {}).get("split")) != "dev"]
    if leak:
        raise LoraError(f"labels {labels}: {len(leak)} take(s) are not dev takes (e.g. {leak[0]}); held-out never "
                        f"trains")
    valid = sorted(r["name"] for r in rows if r["split"] == "valid")
    if not valid or len(valid) == len(rows):
        raise LoraError(f"labels {labels}: {len(rows) - len(valid)} train and {len(valid)} valid take(s); the trainer "
                        f"needs both (export again with another --valid)")
    root = funasr_root(cfg, eng, root)
    whole = float(snap["engine"]["decode"].get("whole_max_s", 60.0))
    segs = store_segments(cfg, rows, store, asrbench)

    b.mkdir(parents=True, exist_ok=True, mode=0o700)
    rec, data = b / "recipe", b / "data"
    rec.mkdir(exist_ok=True, mode=0o700)
    data.mkdir(exist_ok=True, mode=0o700)
    for f in SCRIPTS:
        shutil.copy2(RECIPE / f, rec / f)
    (data / "valid-clips.txt").write_text("".join(n + "\n" for n in valid), encoding="utf-8")
    (data / "store-segments.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in segs),
                                               encoding="utf-8")
    takes = [a for p in ("train", "valid") if (labels / p).is_dir() for a in ("--takes", labels / p)]
    _step("prepare", _python(rec / "prepare.py") + takes + ["--out", data, "--root", root, "--whole", f"{whole:g}",
                                                            "--segments", data / "store-segments.jsonl"]
          + (["--asrbench", os.path.expanduser(asrbench)] if asrbench else []) + (["--cpu"] if cpu else []))

    vd = run.dir / "vocab"  # the seal's copies: the bundle trains on what the gate measures with
    corrections, hotwords = vd / "corrections.tsv", vd / "hotwords.txt"
    vocab = [p for p in (vd / "terms.txt", hotwords) if p.is_file() and p.stat().st_size] or [Path(os.devnull)]
    speaker = cfg["speaker"]["description"].strip()
    common = [a for v in vocab for a in ("--vocab", v)] + ["--corrections", corrections] + (
        ["--label-fixes", os.path.expanduser(label_fixes)] if label_fixes else []) + (
        ["--speaker", speaker] if speaker else [])
    _step("terms", _python(rec / "terms.py") + [data] + common)

    relabel_info = None
    if relabel_from:
        got, conv = _relabel_from(data, {r["name"]: r["id"] for r in rows}, store, relabel_from)
        if not got:
            raise LoraError(f"--relabel-from {relabel_from}: no whole-take segment's take holds a {relabel_from} "
                            f"output")
        relabel = data / "relabel.jsonl"
        relabel.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in got), encoding="utf-8")
        relabel_info = {"from": relabel_from, "segments": len(got), "conventions": dict(conv)}
    elif relabel:
        relabel = Path(relabel).expanduser()
        relabel_info = {"file": str(relabel), "sha256": file_sha(relabel)}
    argv = _python(rec / "clean.py", needs=("tokenizers",)) + [data, "--terms", data / "terms.tsv", *common,
                                                                "--valid-clips", data / "valid-clips.txt"]
    if hotwords.is_file() and hotwords.stat().st_size:
        argv += ["--runtime-hotwords", hotwords]
    if relabel:
        argv += ["--relabel", relabel] + (["--repair"] if repair else [])
    if term_floor:
        argv += ["--term-floor", term_floor]
    if tokenizer:
        argv += ["--tokenizer", os.path.expanduser(tokenizer)]
    _step("clean", argv + list(clean_args))
    report = json.loads((data / "clean-report.json").read_text(encoding="utf-8"))
    if not report["train"]["segments"] or not report["valid"]["segments"]:
        raise LoraError(f"clean kept {report['train']['segments']} train and {report['valid']['segments']} valid "
                        f"segments; the trainer needs both ({data / 'clean-report.json'})")

    at = _now()
    out = {"name": name, "run": rid, "plugin": PLUGIN, "at": at, "host": socket.gethostname(), "dir": str(b),
           "engine": g["engine"], "llm_key": key, "root": root, "whole_s": whole,
           "recipe": {f: file_sha(rec / f) for f in SCRIPTS},
           "labels": {"dir": str(labels), "export_sha": file_sha(labels / "export.json"),
                      "train": len(rows) - len(valid), "valid": len(valid)},
           "convention": {"labels": info["conventions"], "relabel": relabel_info,
                          "relabelled": (report.get("relabel") or {}).get("relabelled", 0)},
           "inputs": {"corrections": file_sha(corrections), "hotwords": file_sha(hotwords),
                      "vocab": {str(v): file_sha(v) for v in vocab},
                      "label_fixes": file_sha(os.path.expanduser(label_fixes)) if label_fixes else None,
                      "speaker": speaker or None, "term_floor": term_floor, "clean_args": list(clean_args)},
           "clean": {k: report[k] for k in ("segments", "hours", "train", "valid", "steps")},
           "categories": categories(data), "replay": {"zh": replay_zh, "en": replay_en}}
    P._write(b / "bundle.json", json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    try:  # labels ingest-recipe: clean's texts and decisions become derived rows of the store (bundle.json maps)
        got = M.import_recipe(cfg["profile"]["data"], data, at=at)
    except M.MigrateError as e:
        raise LoraError(f"labels ingest-recipe: {e}") from None
    out["store"] = {"labels": info.get("labels", []), "decisions": info.get("decisions", []),
                    "derived_labels": got["label_ids"], "derived_decisions": got["decision_ids"],
                    "unmapped": got["unmapped"]}
    P._write(b / "bundle.json", json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    P._write(b / "commands.md", runbook(out))
    meta = run.meta()
    meta.setdefault("lora", {})[name] = {"bundle": str(b), "at": at, "host_deleted": None}
    meta["ran"] = meta.get("ran", []) + [{"at": at, "what": f"tune {PLUGIN} bundle", "candidate": name}]
    run.save(meta)
    return out


def runbook(info):
    """commands.md: the GPU host's steps, with the bundle's own paths and counts."""
    name, rid, local = info["name"], info["run"], shlex.quote(info["dir"])
    tr, va = info["clean"]["train"], info["clean"]["valid"]
    own_h = tr["hours"] + va["hours"]
    shares = {k: f for k, f in info["replay"].items() if f}
    total = sum(shares.values())
    fetch, label = [], []
    for k, f in shares.items():
        s, limit = REPLAY[k]
        fetch.append(f'"$PY" "$B/recipe/replay.py" fetch --set {s} --out "$R/{k}"')
        label.append(f'"$PY" "$B/recipe/replay.py" label "$R/{k}" --limit {limit}   '
                     f'# mix needs ~{own_h * f / (1 - total):.1f} h of exact matches; label more if it says short')
    if shares:
        mix = ['"$PY" "$B/recipe/replay.py" mix "$B/data" "$B/mix" '
               + " ".join(f'--replay "$R/{k}={f:g}"' for k, f in shares.items()),
               'bash "$B/recipe/finetune.sh" "$B/mix" "$B/run"']
    else:
        mix = ['bash "$B/recipe/finetune.sh" "$B/data" "$B/run"']
    conv = ", ".join(f"`{k}` ({v})" for k, v in info["convention"]["labels"].items())
    loop = f"mega-asr-loop tune {PLUGIN}"
    return "\n".join([
        f"# LoRA bundle {name}: the GPU host's runbook",
        "",
        f"Run `{rid}`, engine `{info['engine']}`. {tr['segments']} train segments ({tr['hours']} h) and "
        f"{va['segments']} valid ({va['hours']} h) from {info['labels']['train']} + {info['labels']['valid']} dev "
        f"takes; labels {conv}" + (f", {info['convention']['relabelled']} relabelled" if info['convention']['relabel']
                                   else "") + ".",
        "",
        "The loop does no remote execution: you or your agent run these steps on the GPU host you choose (Linux, "
        "an NVIDIA GPU; 24 GB is plenty). The bundle holds your audio and labels. They go to that host only, and "
        "step 6 deletes them there once the checkpoints are exported.",
        "",
        "```bash",
        "# 1. this machine: send the bundle (to ~/lora/" + name + " on the host)",
        "GPU=user@gpu-host",
        f"rsync -a --exclude export/ {local}/ \"$GPU:lora/{name}/\"",
        "",
        "# 2. the GPU host, once per host: the pinned toolchain and the public replay sets",
        f"B=$HOME/lora/{name} R=$HOME/lora/replay",
        'bash "$B/recipe/setup.sh"',
        'PY=${MEGA_ASR_TRAIN:-${XDG_DATA_HOME:-$HOME/.local/share}/mega-asr-loop/train}/venv/bin/python',
        *fetch, *label,
        "",
        "# 3. the GPU host: mix in the replay and train (the trainer keeps model.pt.best by validation loss)",
        *mix,
        "",
        "# 4. the GPU host: export the checkpoints to compare; the choice is made on dev in step 7, not by the trainer",
        'for ck in model.pt.best model.pt.avg5 $(cd "$B/run" && ls -d model.pt.ep[0-9] model.pt.ep[0-9][0-9] '
        '2>/dev/null); do',
        '  "$PY" "$B/recipe/export.py" --ckpt "$B/run/$ck" --out "$B/export/$ck"',
        "done",
        "",
        "# 5. this machine: bring the exports back; each becomes a candidate",
        f"rsync -a \"$GPU:lora/{name}/export/\" {local}/export/",
        f"{loop} receive --run {rid} --name {name} --gpu-minutes <the training's GPU minutes>",
        "",
        "# 6. delete the data on the GPU host, then record it",
        f"ssh \"$GPU\" 'rm -rf -- \"$HOME/lora/{name}\"'",
        f"{loop} receive --run {rid} --name {name} --host-deleted",
        "",
        "# 7. this machine: choose the checkpoint on dev, then verify it once on held-out",
        f"{loop} pick --run {rid} --name {name}",
        f"mega-asr-loop verify --run {rid} --candidate {name}-<checkpoint>",
        "```",
        ""])


def commands(cfg, name):
    return runbook(read_bundle(cfg, name)[1])


def receive(cfg, name, rid, export=None, gpu_minutes=None, host_deleted=False):
    """Make a candidate of each checkpoint export; record GPU minutes and the host's deletion. Returns [(name, state)]."""
    run = P.require_sealed(cfg, rid)
    b, info = read_bundle(cfg, name)
    if info["run"] != rid:
        raise LoraError(f"bundle {name} was made for run {info['run']}, not {rid}")
    key = llm_key(P.engine_for(cfg, info["engine"]))
    if gpu_minutes is not None and gpu_minutes < 0:
        raise LoraError("--gpu-minutes must not be negative")
    src = Path(export).expanduser() if export else b / "export"
    dirs = [src] if (src / LLM).is_file() else sorted(p for p in src.iterdir() if (p / LLM).is_file()) \
        if src.is_dir() else []
    if not dirs and gpu_minutes is None and not host_deleted:
        raise LoraError(f"no export under {src} (<checkpoint>/{LLM} beside its export.json)")
    made = []
    for d in dirs:
        ck = d.name[len("model.pt."):] if d.name.startswith("model.pt.") else d.name
        cname = f"{name}-{ck}"
        if not P.RUN_ID.fullmatch(cname):
            raise LoraError(f"{d}: {cname!r} is not a candidate name (letters, digits, '.', '_', '-')")
        try:
            ex = json.loads((d / "export.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise LoraError(f"{d}: no readable export.json (export.py writes it beside the GGUF)") from None
        outs = ex.get("outputs") or {}
        if ENCODER in outs:
            raise LoraError(f"{d}: the export wrote a new encoder (the adaptor was trained); a candidate swaps only "
                            f"the LLM file, so this checkpoint cannot be verified")
        sha = file_sha(d / LLM)
        if outs.get(LLM) != sha:
            raise LoraError(f"{d / LLM}: sha256 {sha[:12]} is not export.json's {str(outs.get(LLM))[:12]}: an "
                            f"incomplete copy, or another file")
        spec_p = Path(cfg["profile"]["data"]) / V.CANDIDATES / cname / "candidate.json"
        if spec_p.is_file():
            if (json.loads(spec_p.read_text(encoding="utf-8")).get("lora") or {}).get("sha256") == sha:
                made.append((cname, "kept"))
                continue
            raise LoraError(f"candidate {cname} exists with another file; another file is another candidate name")
        cd = candidate_dir(cfg, cname, force=True)  # a dir without candidate.json is an interrupted receive
        dst = cd / LLM
        try:
            os.link(d / LLM, dst)
        except OSError:
            shutil.copyfile(d / LLM, dst)
        save_candidate(cd, run, PLUGIN, set_={key: str(dst)},
                       lora={"bundle": name, "checkpoint": d.name, "sha256": sha, "export": ex})
        made.append((cname, "new"))
    meta = run.meta()
    at = _now()
    if gpu_minutes is not None:
        meta["gpu_minutes"] = gpu_minutes
    if host_deleted:
        meta.setdefault("lora", {}).setdefault(name, {"bundle": str(b)})["host_deleted"] = at
    meta["ran"] = meta.get("ran", []) + [{"at": at, "what": f"tune {PLUGIN} receive", "candidate": name,
                                          "made": [c for c, s in made if s == "new"]}]
    run.save(meta)
    return made


def candidates(cfg, name):
    """The candidates received from bundle `name`."""
    out = []
    for p in sorted((Path(cfg["profile"]["data"]) / V.CANDIDATES).glob(f"{name}-*/candidate.json")):
        if (json.loads(p.read_text(encoding="utf-8")).get("lora") or {}).get("bundle") == name:
            out.append(p.parent.name)
    return out


def pick(cfg, name, rid, workers=None, yes=False):
    """verify --dev on every candidate of the bundle. Returns (summaries, the best)."""
    read_bundle(cfg, name)
    cands = candidates(cfg, name)
    if not cands:
        raise LoraError(f"bundle {name} has no candidate yet (`mega-asr-loop tune {PLUGIN} receive --run {rid} "
                        f"--name {name}`)")
    done = [V.verify(cfg, rid, c, dev=True, yes=yes, workers=workers) for c in cands]
    return done, V.best(done)
