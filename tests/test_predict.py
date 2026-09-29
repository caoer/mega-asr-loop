import json
import sys
from pathlib import Path

import pytest

from fakewav import write_wav
from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import gate as G
from mega_asr_loop import predict as P
from mega_asr_loop import record as R
from mega_asr_loop import score as S
from mega_asr_loop import sources
from mega_asr_loop import verify as V

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_LLM, CAND_LLM = "qwen3-0.6b-q8_0.gguf", "cand.gguf"
TERMS = ["Nimbus", "Orbitly"]
# id: (split, lang, reference, base text, candidate text)
TAKES = {
    "h1": ("heldout", "zh", "今天我们发布新版本", "今天我们发布新版", "今天我们发布新版本"),
    "h2": ("heldout", "zh", "这个功能已经上线了", "这个功能已经上线了", "这个功能已经上线了"),
    "h3": ("heldout", "en", "please deploy Nimbus today", "please deploy nimbles today", "please deploy Nimbus today"),
    "h4": ("heldout", "mixed", "Orbitly 的延迟很低", "orbit lee 的延迟很低", "Orbitly 的延迟很低"),
    "h5": ("heldout", "mixed", "Nimbus 和 Orbitly 都好了", "Nimbus 和 Orbitly 都好了", "Nimbus 和 Orbitly 好了"),
    "h6": ("heldout", "en", "we ship it on Friday", "we ship it on Friday", "we ship on Friday"),
    "d1": ("dev", "zh", "明天继续测试", "明天继续", "明天继续测试"),
    "d2": ("dev", "en", "Nimbus works", "nimbles works", "Nimbus works"),
}
PREDICTION = """# Prediction: run {run}

## What each change should do

| change | moves | expected vs base | mechanism (counts) | cost / risk |
|---|---|---|---|---|
| a tuned LLM file | terms, rate | terms to 90–100 % | both fictional terms are in its training labels | none |

## What should not move

- latency: within its ceiling.

## Predicted measurements

| key | measure | predicted |
|---|---|---|
{rows}
"""
ROWS = ["| terms | terms | 90..100 |", "| overall | `rate` | delta ..0 |", "| del | content_deletions | ..1 |",
        "| p90 | latency_p90 | ..10 s |"]


def wrap(path, script):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / script}" "$@"\n')
    path.chmod(0o755)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("MEGAVOICE_CONFIG", raising=False)
    monkeypatch.setenv("FAKE_ENGINE_LOG", str(tmp_path / "engine.log"))
    monkeypatch.setenv("FAKE_MEGAVOICE_LOG", str(tmp_path / "mv.log"))
    monkeypatch.setenv("FAKE_ENGINE_SLEEP", json.dumps({BASE_LLM: 0.03}))
    rec = tmp_path / "rec"
    rec.mkdir()
    texts = {}
    for n, (tid, (_, _, _, b, c)) in enumerate(TAKES.items()):
        write_wav(rec / f"{tid}.wav", 1.0 + n * 0.5, freq=200 + 40 * n)
        texts[f"{BASE_LLM}/{tid}.wav"] = b
        texts[f"{CAND_LLM}/{tid}.wav"] = c
    (tmp_path / "texts.json").write_text(json.dumps(texts, ensure_ascii=False))
    monkeypatch.setenv("FAKE_ENGINE_TEXTS", str(tmp_path / "texts.json"))
    voc = tmp_path / "voc"
    voc.mkdir()
    (voc / "hotwords.txt").write_text("Nimbus\nOrbitly\n")
    (voc / "corrections.tsv").write_text("mishearing\tintended\nzorbu\tZorbu\n")  # fires on no take
    (voc / "vocabulary.tsv").write_text("# term\twhat it is\nNimbus\ta product\nOrbitly\ta service\n")
    root = tmp_path / "funasr"
    wrap(root / "bin" / "llama-funasr-cli", "fake-engine")
    (root / "models").mkdir()
    for m in ("funasr-encoder-f16.gguf", BASE_LLM, "fsmn-vad.gguf"):
        (root / "models" / m).write_bytes(b"GGUF")
    (tmp_path / CAND_LLM).write_bytes(b"GGUF tuned")
    mv = wrap(tmp_path / "bin" / "megavoice", "fake-megavoice")
    p = tmp_path / "config.toml"
    p.write_text(f"""
[profile]
data = "{tmp_path / 'root'}"
[[source]]
kind = "folder"
path = "{rec}"
[vocabulary]
hotwords = "{voc / 'hotwords.txt'}"
corrections = "{voc / 'corrections.tsv'}"
terms = "{voc / 'vocabulary.tsv'}"
[engine.cli]
kind = "funasr-cli"
root = "{root}"
[engine.db]
kind = "megavoice"
engine = "doubao"
bin = "{mv}"
cloud = true
ceiling_hours = 0.0001
""")
    cfg = C.load(p)
    sources.ingest(cfg)
    R.merge(cfg["profile"]["data"], [
        {"id": f"dir:{tid}", "split": {"tag": sp, "rule": "test"}, "lang": {"tag": lg},
         "reference": {"text": ref, "uncertain": [], "tier": "reviewed", "convention": "rubric-v1"}}
        for tid, (sp, lg, ref, _, _) in TAKES.items()])
    return cfg


def sealed(cfg, rid="r1", rows=ROWS, engine="cli", tie="off", **kw):
    P.new(cfg, rid, engine=engine, **kw)
    run = P.Run(cfg, rid)
    gate = (run.dir / "gate.toml").read_text().replace("resamples = 10000", "resamples = 500")
    if tie is not None:  # these takes carry no votes and no audit: the verdict would keep every run incomplete
        gate = gate.replace('tie = "on"', f'tie = "{tie}"')
    (run.dir / "gate.toml").write_text(gate)
    (run.dir / "prediction.md").write_text(PREDICTION.format(run=rid, rows="\n".join(rows)))
    P.seal(cfg, rid)
    return run


def cand_llm(cfg):
    return {"llm": str(Path(cfg["_path"]).parent / CAND_LLM)}


def log(tmp_path):
    p = tmp_path / "engine.log"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_verify_and_tune_refuse_without_a_seal(tmp_path, env):
    P.new(env, "r1", engine="cli")
    with pytest.raises(SystemExit) as e:
        cli.main(["--config", env["_path"], "verify", "--run", "r1", "--candidate", "t", "--set", "llm=x"])
    assert "prediction not sealed" in str(e.value) and "predict seal r1" in str(e.value)
    with pytest.raises(P.RunError, match="not sealed"):
        P.require_sealed(env, "r1")  # the guard every `tune ... --run` passes first
    with pytest.raises(P.RunError, match="no such run"):
        P.require_sealed(env, "r9")
    assert log(tmp_path) == []  # nothing was decoded


def test_seal_refuses_an_unwritten_prediction(env):
    P.new(env, "r1", engine="cli")
    run = P.Run(env, "r1")
    with pytest.raises(P.RunError, match="placeholder"):
        P.seal(env, "r1")
    (run.dir / "prediction.md").write_text(PREDICTION.format(run="r1", rows="| x | wer | 1..2 |"))
    with pytest.raises(P.RunError, match="row x: unknown metric 'wer'"):
        P.seal(env, "r1")
    (run.dir / "prediction.md").write_text(PREDICTION.format(run="r1", rows="| x | rate@fr | 1..2 |"))
    with pytest.raises(P.RunError, match="unknown scope 'fr'"):
        P.seal(env, "r1")
    (run.dir / "prediction.md").write_text(PREDICTION.format(run="r1", rows="| x | rate | 3..1 |"))
    with pytest.raises(P.RunError, match="low to high"):
        P.seal(env, "r1")
    P.new(env, "r1", engine="cli", force=True)  # the template `new` writes, filled cell by cell, seals
    t = (run.dir / "prediction.md").read_text()
    for a, b in (("| ‹the change› | ‹measures› | ‹size› | ‹mechanism› | ‹cost› |", "| a tuned LLM | terms | +5 pt | x | - |"),
                 ("- ‹measure›: ‹range›, because ‹reason›.", "- latency: within its ceiling."),
                 ("| ‹key› | ‹measure› | ‹lo..hi› |", "\n".join(ROWS))):
        assert t.count(a) == 1
        t = t.replace(a, b)
    (run.dir / "prediction.md").write_text(t)
    s = P.seal(env, "r1")
    assert s["predictions"] == 4 and s["snapshot"]["ids"]["heldout"]["n"] == 6 and s["snapshot"]["ids"]["dev"]["n"] == 2
    assert (run.dir / "vocab" / "hotwords.txt").read_text() == "Nimbus\nOrbitly\n"
    with pytest.raises(P.RunError, match="sealed at"):
        P.seal(env, "r1")
    P.new(env, "r2", engine="cli")  # an item that could never be measured is refused at the seal
    r2 = P.Run(env, "r2")
    (r2.dir / "prediction.md").write_text(PREDICTION.format(run="r2", rows="\n".join(ROWS)))
    (r2.dir / "gate.toml").write_text((r2.dir / "gate.toml").read_text() + '[[item]]\nname = "gt60"\n'
                                      'measure = "rate@gt60"\nmax_delta = 0.5\n')
    with pytest.raises(P.RunError, match=r"nothing to measure in the snapshot: gt60 \(rate@gt60\): no take"):
        P.seal(env, "r2")
    with pytest.raises(P.RunError, match="is sealed"):
        P.new(env, "r1", engine="cli", force=True)
    # the worked examples in the repo are a valid gate and a sealable prediction
    ex = G.load(ROOT / "examples" / "gate.toml")
    assert [i["measure"] for i in ex["items"]][:3] == ["terms", "rate", "content_deletions"]
    assert P.parse_prediction((ROOT / "examples" / "prediction.md").read_text(), [s["name"] for s in ex["sets"]])


def test_verify_reproduces_the_gate_table(tmp_path, env):
    run = sealed(env)
    s = V.verify(env, "r1", "tuned", sets=cand_llm(env))
    assert (s["takes"], s["scored"], s["failed"]) == (6, 6, {"base": [], "candidate": []})
    items = {i["name"]: i for i in s["items"]}
    assert list(items) == ["term hit rate", "overall error rate", "content-token deletions", "zh error rate",
                           "en error rate", "mixed error rate", "latency p50", "latency p90"]
    held = [t for t, v in TAKES.items() if v[0] == "heldout"]
    tt = G.term_tokens(TERMS, "folded")

    def expect(col, lang=None):  # the same numbers straight from the scorer
        ids = [t for t in held if lang is None or TAKES[t][1] == lang]
        cs = [S.score(TAKES[t][2], TAKES[t][col], "folded", TERMS) for t in ids]
        dels = sum(S.deletions(TAKES[t][2], TAKES[t][col])["content"] for t in ids)
        return cs, dels
    (bc, bd), (cc, cd) = expect(3), expect(4)
    rate = lambda cs: 100 * sum(c.errors for c in cs) / sum(c.ref for c in cs)
    hits = lambda cs: 100 * sum(c.term_hit for c in cs) / sum(c.term_ref for c in cs)
    t = items["term hit rate"]
    assert (t["base"], t["cand"], t["counts"]) == (hits(bc), hits(cc), ((2, 4), (4, 4))) and t["ok"] is True
    o = items["overall error rate"]
    assert (o["base"], o["cand"]) == (rate(bc), rate(cc)) and o["ok"] is True
    lo, hi = S.paired_bootstrap([c.ref for c in bc], [c.errors for c in bc], [c.errors for c in cc], 500)
    assert o["ci"] == (100 * lo, 100 * hi) and o["ci"][0] <= o["delta"] <= o["ci"][1]
    d = items["content-token deletions"]
    assert (d["base"], d["cand"], d["ok"]) == (bd, cd, False) == (1, 2, False)  # ≤ base × 1.1 fails
    for lg in ("zh", "en", "mixed"):
        (b, _), (c, _) = expect(3, lg), expect(4, lg)
        i = items[f"{lg} error rate"]
        assert (i["base"], i["cand"], i["ok"]) == (rate(b), rate(c), rate(c) <= rate(b) + 0.5)
    assert items["latency p50"]["ok"] and items["latency p50"]["base"] > items["latency p50"]["cand"]
    assert s["gate"] == "fail"
    md = (run.dir / "result.md").read_text()
    assert "**Gate: fail** (7 of 8 items pass)" in md
    assert "| 1 | term hit rate | `terms` | 50.00 % (2/4) | 100.00 % (4/4) | +50.00 pt |" in md
    assert "| content-token deletions | `content_deletions` | 1 | 2 | +1 | " in md and "≤ base × 1.1 | **fail** |" in md
    assert "| Nimbus | 1/2 | 2/2 |" in md  # per term, not gated
    reqs = [x for x in log(tmp_path) if "wav" in x]
    assert {x["wav"] for x in reqs} == {f"{t}.wav" for t in held}  # held-out only, both sides
    assert len(list((run.dir / "hyps" / "cli").glob("*/*.jsonl"))) == 2


def test_a_miss_without_a_why_keeps_the_run_incomplete(env):
    run = sealed(env)
    s = V.verify(env, "r1", "tuned", sets=cand_llm(env))
    preds = {p["key"]: p for p in s["predictions"]}
    assert {k: p["held"] for k, p in preds.items()} == {"terms": "held", "overall": "held", "del": "missed, worse",
                                                      "p90": "held"}
    assert s["status"] == "incomplete" and s["incomplete"] == ["1 missed prediction(s) without a why in why.toml: del"]
    assert run.meta()["status"] == "incomplete"
    assert "| del | `content_deletions` | ..1 | 2 | **missed, worse** | **missing** |" in (run.dir / "result.md").read_text()
    (run.dir / "why.toml").write_text('del = "h5 and h6 lose a word each: the tuned file shortens its output"\n')
    s = V.verify(env, "r1", "tuned", sets=cand_llm(env))  # cached: nothing decodes again
    assert s["status"] == "complete" and run.meta()["status"] == "complete" and s["gate"] == "fail"
    assert "shortens its output |" in (run.dir / "result.md").read_text()


def test_an_edit_after_the_seal_marks_the_run(env, capsys):
    run = sealed(env)
    (run.dir / "why.toml").write_text('del = "known"\n')
    p = run.dir / "prediction.md"
    before = p.read_text()
    p.write_text(before.replace("..1 |", "..3 |"))
    assert cli.main(["--config", env["_path"], "predict", "status", "r1"]) == 0
    assert "edited after the seal: prediction.md (the run cannot complete)" in capsys.readouterr().out
    p.write_text(before)  # put back: the record stays
    s = V.verify(env, "r1", "tuned", sets=cand_llm(env))
    assert s["status"] == "incomplete" and s["incomplete"] == ["edited after the seal: prediction.md"]
    assert [e["file"] for e in run.meta()["edited_after_seal"]] == ["prediction.md"]


def test_vocabulary_drift_is_reported_and_the_snapshot_decodes(tmp_path, env):
    run = sealed(env)
    Path(env["vocabulary"]["hotwords"]).write_text("Nimbus\nOrbitly\nQuasar\n")
    s = V.verify(env, "r1", "tuned", sets=cand_llm(env))
    assert any(w.startswith("hotwords.txt differs from the snapshot") for w in s["warnings"])
    assert "hotwords.txt differs from the snapshot" in (run.dir / "result.md").read_text()
    assert {x["hotwords"] for x in log(tmp_path) if "wav" in x} == {"Nimbus, Orbitly"}  # the sealed copy


def test_a_label_convention_mismatch_warns(env, capsys):
    labels = Path(env["profile"]["data"]) / "exports" / "spokenly"
    labels.mkdir(parents=True)
    (labels / "export.json").write_text(json.dumps({"conventions": {"spokenly/soniox-stt/recorded": 40}}))
    assert cli.main(["--config", env["_path"], "predict", "new", "r1", "--engine", "cli", "--labels", str(labels)]) == 0
    assert "warning: label convention: the training labels are written in `spokenly/soniox-stt/recorded` (40)" \
        in capsys.readouterr().out
    run = P.Run(env, "r1")
    assert "**Warning:** the training labels" in (run.dir / "prediction.md").read_text()
    (run.dir / "prediction.md").write_text(PREDICTION.format(run="r1", rows="\n".join(ROWS)))
    assert cli.main(["--config", env["_path"], "predict", "seal", "r1"]) == 0
    assert "warning: label convention" in capsys.readouterr().out
    V.verify(env, "r1", "tuned", sets=cand_llm(env))
    assert "- label convention: the training labels are written in" in (run.dir / "result.md").read_text()


def test_dev_ab_never_reads_heldout_and_heldout_takes_one_candidate(tmp_path, env, capsys):
    run = sealed(env)
    cdir = Path(env["profile"]["data"]) / "candidates" / "tuned"
    cdir.mkdir(parents=True)
    (cdir / "candidate.json").write_text(json.dumps({"set": cand_llm(env)}))
    (cdir.parent / "hot").mkdir()
    (cdir.parent / "hot" / "hotwords.txt").write_text("Nimbus\n")
    (cdir.parent / "hot" / "candidate.json").write_text(json.dumps({"files": {"hotwords": "hotwords.txt"}}))
    assert cli.main(["--config", env["_path"], "verify", "--run", "r1", "--dev", "--candidate", "tuned",
                     "--candidate", "hot"]) == 0
    out = capsys.readouterr().out
    assert "dev: tuned: gate unmeasured (7 of 8 items)" in out  # the dev takes hold no mixed speech
    assert "dev: most items passed, then the lowest error rate: tuned" in out
    assert {x["wav"] for x in log(tmp_path) if "wav" in x} == {"d1.wav", "d2.wav"}
    assert (run.dir / "dev" / "tuned.md").exists() and run.meta()["status"] == "sealed"
    assert cli.main(["--config", env["_path"], "verify", "--run", "r1", "--candidate", "tuned"]) == 1  # incomplete
    with pytest.raises(SystemExit) as e:
        cli.main(["--config", env["_path"], "verify", "--run", "r1", "--candidate", "hot"])
    assert "verified candidate tuned on held-out" in str(e.value)


def test_a_cloud_verify_over_the_ceiling_needs_a_cloud_hours_prediction(tmp_path, env):
    sealed(env, "r1", engine="db")
    with pytest.raises(P.RunError, match="needs a cloud_hours row"):
        V.verify(env, "r1", "noddc", sets={"asr.doubao.ddc": "false"}, yes=True)
    assert not (tmp_path / "mv.log").exists() or '"replay"' not in (tmp_path / "mv.log").read_text()
    run = sealed(env, "r2", rows=ROWS[:2] + ["| cloud | cloud_hours | 0..0.01 |"], engine="db")
    s = V.verify(env, "r2", "noddc", sets={"asr.doubao.ddc": "false"}, yes=True)
    sent = run.meta()["hours_sent"]["db"]
    assert abs(sent - 2 * sum(1.0 + n * 0.5 for n in range(6)) / 3600) < 2e-4  # both sides, the held-out audio
    assert {p["key"]: p["measured"] for p in s["predictions"]}["cloud"] == sent
