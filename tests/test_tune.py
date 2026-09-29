import hashlib
import json
import sys
from pathlib import Path

import pytest

from fakewav import write_wav
from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import post
from mega_asr_loop import predict as P
from mega_asr_loop import record as R
from mega_asr_loop import sources
from mega_asr_loop.tune import TuneError, corrections, hotwords, settings

HERE = Path(__file__).resolve().parent
LLM = "qwen3-0.6b-q8_0.gguf"
# id: (split, lang, reference, the base engine's text)
TAKES = {
    "d1": ("dev", "mixed", "Orbitly 的延迟很低", "orbit lee 的延迟很低"),
    "d2": ("dev", "mixed", "Orbitly 上线了", "Orbit Lee 上线了"),
    "d3": ("dev", "mixed", "Quasar 在测试", "cosar 在测试"),
    "d4": ("dev", "mixed", "Zephyr 的配置", "feather 的配置"),
    "d5": ("dev", "mixed", "Zephyr 很快", "feather 很快"),
    "d6": ("dev", "en", "the feather is fine", "the feather is fine"),
    "d7": ("dev", "mixed", "sync 一下", "sink 一下"),
    "d8": ("dev", "mixed", "sync 一下吧", "sink 一下吧"),
    "d9": ("dev", "mixed", "kitchen sink 坏了", "kitchen sink 坏了"),
    "h1": ("heldout", "mixed", "Orbitly 很好", "orbit lee 很好"),
    "h2": ("heldout", "mixed", "Nimbus 发布", "nimble us 发布"),
}
# classified spans of an errors round: (take, reference span, output span, fix routes)
SPANS = [("d1", "orbitly", "orbit lee", ["correction"]), ("d2", "orbitly", "orbit lee", ["correction", "hotword"]),
         ("d3", "quasar", "cosar", ["correction"]), ("d4", "zephyr", "feather", ["correction"]),
         ("d5", "zephyr", "feather", ["hotword", "correction"]), ("d7", "sync", "sink", ["correction"]),
         ("d8", "sync", "sink", ["correction"]), ("d2", "上线", "上限", ["training"]), ("d8", "上线", "上限", ["training"]),
         ("h2", "nimbus", "nimble us", ["correction"]), ("h2", "nimbus", "nimble us", ["correction"]),
         ("h1", "orbitly", "orbit lee", ["correction"])]
EXISTING = "mishearing\tintended\n# the user's own rules\nfoo bar\tFooBar\n"


def wrap(path, script):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / script}" "$@"\n')
    path.chmod(0o755)
    return path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("MEGAVOICE_CONFIG", raising=False)
    monkeypatch.setenv("FAKE_ENGINE_LOG", str(tmp_path / "engine.log"))
    monkeypatch.setenv("FAKE_MEGAVOICE_LOG", str(tmp_path / "mv.log"))
    rec = tmp_path / "rec"
    rec.mkdir()
    texts = {}
    for n, (tid, (_, _, _, b)) in enumerate(TAKES.items()):
        write_wav(rec / f"{tid}.wav", 1.0 + n * 0.25, freq=200 + 30 * n)
        texts[f"{LLM}/{tid}.wav"] = b
    (tmp_path / "texts.json").write_text(json.dumps(texts, ensure_ascii=False))
    monkeypatch.setenv("FAKE_ENGINE_TEXTS", str(tmp_path / "texts.json"))
    voc = tmp_path / "voc"
    voc.mkdir()
    (voc / "hotwords.txt").write_text("Nimbus\n")
    (voc / "corrections.tsv").write_text(EXISTING)
    (voc / "vocabulary.tsv").write_text("Nimbus\ta product\nOrbitly\ta service\nQuasar\ta tool\nZephyr\ta board\n")
    root = tmp_path / "funasr"
    wrap(root / "bin" / "llama-funasr-cli", "fake-engine")
    (root / "models").mkdir()
    for m in ("funasr-encoder-f16.gguf", LLM, "fsmn-vad.gguf"):
        (root / "models" / m).write_bytes(b"GGUF")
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
[engine.mv]
kind = "megavoice"
engine = "funasr"
bin = "{mv}"
""")
    cfg = C.load(p)
    sources.ingest(cfg)
    data = cfg["profile"]["data"]
    R.merge(data, [{"id": f"dir:{t}", "split": {"tag": sp, "rule": "test"}, "lang": {"tag": lg},
                    "reference": {"text": ref, "uncertain": [], "tier": "reviewed", "convention": "rubric-v1"}}
                   for t, (sp, lg, ref, _) in TAKES.items()])
    rd = Path(data) / "errors" / "e1"
    rd.mkdir(parents=True)
    (rd / "spans-classified.jsonl").write_text("".join(json.dumps(
        {"n": n, "id": f"dir:{t}", "engine": "cli/qwen3-0.6b-q8_0.gguf decoded/whole", "split": TAKES[t][0],
         "ref": r, "hyp": h, "class": "term-known", "fix": fix, "n_ops": 1}, ensure_ascii=False) + "\n"
        for n, (t, r, h, fix) in enumerate(SPANS, 1)))
    return cfg


def sealed(cfg, rid="r1", engine="cli"):
    P.new(cfg, rid, engine=engine)
    run = P.Run(cfg, rid)
    (run.dir / "gate.toml").write_text((run.dir / "gate.toml").read_text().replace("resamples = 10000",
                                                                                   "resamples = 200"))
    (run.dir / "prediction.md").write_text("# Prediction\n\n## Predicted measurements\n\n| key | measure | predicted |\n"
                                           "|---|---|---|\n| overall | rate | delta ..0 |\n")
    P.seal(cfg, rid)
    return run


def reqs(tmp_path):
    p = tmp_path / "engine.log"
    return [json.loads(x) for x in p.read_text().splitlines() if '"wav"' in x] if p.exists() else []


def test_post_matches_megavoice_on_the_fixture_table():
    rules = post.read(HERE / "fixtures" / "post" / "corrections.tsv")
    rows = [json.loads(x) for x in (HERE / "fixtures" / "post" / "parity.jsonl").read_text().splitlines()]
    assert len(rows) == 56 and sum(r["text"] != r["want"] for r in rows) == 35
    assert [post.apply(rules, r["text"]) for r in rows] == [r["want"] for r in rows]
    with pytest.raises(post.TableError, match="line 2: want mishearing<TAB>intended"):
        post.parse("orbit lee\tOrbitly\nno tab here\n")
    assert post.apply_file(str(HERE / "fixtures" / "post" / "missing.tsv"), "orbit lee") == "orbit lee"
    assert [r.to for r in post.parse("a\tb\r\n")] == ["b"]


def test_corrections_mines_rules_with_counts_and_keeps_the_existing_ones(tmp_path, env, capsys):
    before = {k: sha(env["vocabulary"][k]) for k in ("hotwords", "corrections", "terms")}
    sealed(env)
    assert cli.main(["--config", env["_path"], "tune", "corrections", "--run", "r1", "--name", "c1"]) == 0
    out = capsys.readouterr().out
    assert "tune corrections: 2 rule(s) kept of 4 pair(s) proposed" in out
    assert "  orbit lee -> Orbitly: 2 span(s); fires on 2 dev take(s), 2 better, 0 worse" in out
    assert "  zh:feather -> Zephyr: 2 span(s); fires on 2 dev take(s), 2 better, 0 worse" in out
    assert "dropped 1: seen 1 time(s), under --min-count 2" in out and "dropped 1: fires on correct text" in out
    d = Path(env["profile"]["data"]) / "candidates" / "c1"
    table = (d / "corrections.tsv").read_text()
    assert table.startswith(EXISTING)  # the user's rules, byte for byte
    assert table.endswith("# 2 span(s) on dev; fires on 2 dev take(s), 2 better, 0 worse\nzh:feather\tZephyr\n"
                          "# 2 span(s) on dev; fires on 2 dev take(s), 2 better, 0 worse\norbit lee\tOrbitly\n")
    mined = {m["hyp"]: m for m in map(json.loads, (d / "mined.jsonl").read_text().splitlines())}
    assert {k: (m["count"], m["keep"]) for k, m in mined.items()} == {
        "orbit lee": (2, True), "feather": (2, True), "sink": (2, False), "cosar": (1, False)}
    assert "nimble us" not in mined  # held-out spans are never read
    assert json.loads((d / "candidate.json").read_text())["files"] == {"corrections": "corrections.tsv"}
    # the A/B ran through verify on dev: the engine applies no table, so the loop applied each side's; the
    # candidate changes nothing the engine reads, so the base's decode was reused
    ab = json.loads((Path(env["profile"]["data"]) / "runs" / "r1" / "dev" / "c1.json").read_text())
    assert ab["dev"] and ab["post"] == "loop" and ab["same_decode"]
    rate = ab["extras"]["lang"]["all"]["rate"]
    assert rate["cand"] < rate["base"]
    assert {r["wav"] for r in reqs(tmp_path)} == {f"d{i}.wav" for i in range(1, 10)}  # dev only, decoded once
    assert {k: sha(env["vocabulary"][k]) for k in before} == before  # the live files are untouched


def test_hotwords_adds_the_most_missed_terms(tmp_path, env):
    run = sealed(env)
    s = hotwords.build(env, run, "h1", limit=3)
    assert s["kept"] == ["Nimbus"] and s["added"] == [("Orbitly", 2, 2), ("Zephyr", 2, 2)]
    d = Path(s["candidate"])
    assert (d / "hotwords.txt").read_text().splitlines()[1:] == ["Nimbus", "Orbitly", "Zephyr"]
    assert s["ab"]["dev"] and Path(s["ab"]["result"]).name == "h1.md"
    hw = {r["hotwords"] for r in reqs(tmp_path)}
    assert hw == {"Nimbus", "Nimbus, Orbitly, Zephyr"}  # base, then the candidate
    assert not any(r["wav"].startswith("h") for r in reqs(tmp_path))
    with pytest.raises(TuneError, match="already holds 1 of 1"):  # measured against the sealed list
        hotwords.build(env, run, "h2", sources=[d / "hotwords.txt"], limit=1)


def test_settings_candidate_goes_through_the_engine_and_never_touches_the_live_config(tmp_path, env):
    live = tmp_path / "xdg" / "megavoice"
    live.mkdir(parents=True)
    (live / "config.toml").write_text('[take]\nwhole_max = "1m0s"\n')
    before = sha(live / "config.toml")
    run = sealed(env, "r2", engine="mv")
    with pytest.raises(TuneError, match="asr.engine is pinned"):
        settings.build(env, run, "s0", {"asr.engine": "doubao"})
    s = settings.build(env, run, "s1", {"take.whole_max": "30s"})
    assert json.loads((Path(s["candidate"]) / "candidate.json").read_text())["set"] == {"take.whole_max": "30s"}
    calls = [json.loads(x) for x in (tmp_path / "mv.log").read_text().splitlines()]
    reps = [c for c in calls if c.get("cmd") == "replay"]
    assert any("take.whole_max=30s" in c["sets"] for c in reps)
    assert {c["cmd"] for c in calls} == {"replay", "config", "version"}  # read-only verbs; the fake refuses the rest
    assert all(Path(c["xdg"]).parent.name == "vocab" for c in calls)  # every call read copies, never the live dir
    assert sorted(w for c in reps for w in c["wavs"]) == sorted([f"t{i:06d}.wav" for i in range(9)] * 2)  # dev, 2 sides
    assert sha(live / "config.toml") == before and sorted(p.name for p in live.iterdir()) == ["config.toml"]
    cli_run = sealed(env, "r3")
    with pytest.raises(TuneError, match="sets only llm, not take.whole_max"):
        settings.build(env, cli_run, "s2", {"take.whole_max": "30s"})
    with pytest.raises(P.RunError, match="not sealed"):
        P.new(env, "r4", engine="cli")
        P.require_sealed(env, "r4")  # the guard every tune step passes first
