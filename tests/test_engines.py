import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from fakewav import write_wav
from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import engines as E
from mega_asr_loop import join as J
from mega_asr_loop import record as R
from mega_asr_loop import sources
from mega_asr_loop.engines.base import Variant, config_sha
from mega_asr_loop.engines.funasr_cli import clean

HERE = Path(__file__).resolve().parent
DURS = (1.0, 2.0, 3.0, 4.0)


def wrap(path, script):
    """An executable that runs a tests/ fake with this interpreter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / script}" "$@"\n')
    path.chmod(0o755)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))  # megavoice's own files: none
    monkeypatch.delenv("MEGAVOICE_CONFIG", raising=False)
    monkeypatch.setenv("FAKE_MEGAVOICE_LOG", str(tmp_path / "mv.log"))
    monkeypatch.setenv("FAKE_ENGINE_LOG", str(tmp_path / "engine.log"))
    rec = tmp_path / "rec"
    rec.mkdir()
    for i, d in enumerate(DURS):
        write_wav(rec / f"2026030{i + 1}-take{i}.wav", d, freq=200 + 50 * i)
    (rec / "20260301-take0.txt").write_text("Nimbus 上线了\n")
    voc = tmp_path / "voc"
    voc.mkdir()
    (voc / "hotwords.txt").write_text("# terms\nNimbus\nOrbitly\n")
    (voc / "corrections.tsv").write_text("mishearing\tintended\norbit lee\tOrbitly\n")
    root = tmp_path / "funasr"
    wrap(root / "bin" / "llama-funasr-cli", "fake-engine")
    (root / "models").mkdir()
    for m in ("funasr-encoder-f16.gguf", "qwen3-0.6b-q8_0.gguf", "fsmn-vad.gguf"):
        (root / "models" / m).write_bytes(b"GGUF")
    mv = wrap(tmp_path / "bin" / "megavoice", "fake-megavoice")
    p = tmp_path / "config.toml"
    p.write_text(f"""
[profile]
data = "{tmp_path / 'root'}"
[[source]]
kind = "folder"
path = "{rec}"
text = true
[vocabulary]
hotwords = "{voc / 'hotwords.txt'}"
corrections = "{voc / 'corrections.tsv'}"
[engine.fa]
kind = "megavoice"
engine = "funasr"
bin = "{mv}"
parallel = 2
[engine.db]
kind = "megavoice"
engine = "doubao"
bin = "{mv}"
cloud = true
ceiling_hours = 0.001
[engine.cli]
kind = "funasr-cli"
root = "{root}"
[engine.rec]
kind = "recorded"
engine = "user"
""")
    cfg = C.load(p)
    sources.ingest(cfg)
    return cfg


def calls(tmp_path, name="mv.log", cmd=None):
    p = tmp_path / name
    rows = [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    return [r for r in rows if cmd is None or r.get("cmd") == cmd]


def store(cfg):
    return R.load(cfg["profile"]["data"])


def decoded(row, engine):
    return [o for o in row["outputs"] if o["engine"] == engine and o["kind"] == "decoded"]


def test_megavoice_one_replay_dir_per_process_and_ids_mapped_back(tmp_path, env):
    s = E.run(env, "fa")
    assert (s["takes"], s["decoded"], s["failed"], s["cloud"]) == (4, 4, 0, False)
    reps = calls(tmp_path, cmd="replay")
    assert len(reps) == 2 and len({c["data"] for c in reps}) == 2  # parallel = 2: two processes, two dirs
    assert sorted(w for c in reps for w in c["wavs"]) == [f"t{i:06d}.wav" for i in range(4)]  # disjoint, all four
    for c in reps:
        assert c["sets"][:2] == ["asr.engine=funasr", "compare.on=false"]
        assert c["xdg"] and Path(c["xdg"], "megavoice", "hotwords.txt").read_text() == "# terms\nNimbus\nOrbitly\n"
        assert not Path(c["data"]).exists()  # the replay's copies of the audio are gone
    for r in store(env).values():
        (o,) = decoded(r, "fa")
        sha8 = r["audio"]["sha256"][:8]
        assert o["text"] == f"funasr:{sha8}"
        assert o["text_raw"] == f"raw funasr:{sha8}"  # found through `<ts>: target locked: replay <name>`
        assert (o["path"], o["model"], o["variant"], o["config_sha"]) == ("whole", "qwen3-0.6b-q8_0.gguf", "base",
                                                                         s["config_sha"])
        assert o["latency_ms"] == 350
        assert o["segments"] == [{"n": 1, "start_s": 0.0, "end_s": r["audio"]["dur_s"], "category": "whole",
                                  "origin": {"start": "whole", "end": "whole"}, "text_raw": o["text_raw"],
                                  "text": o["text"]}]
    assert all(c["chunks"] and not Path(c["chunks"]).exists() for c in reps)  # the chunk WAVs are gone too


@pytest.mark.parametrize("one_line", [False, True])
def test_megavoice_raw_text_through_either_target_line(tmp_path, env, monkeypatch, one_line):
    """The replay take's raw text is found through megavoice's `<ts>: target locked: replay <name>` line, and
    through an older build's `recording <ts>; target locked: replay <name>`."""
    if one_line:
        monkeypatch.setenv("FAKE_MEGAVOICE_ONE_LINE", "1")
    E.run(env, "fa")
    for r in store(env).values():
        (o,) = decoded(r, "fa")
        assert o["text_raw"] == f"raw funasr:{r['audio']['sha256'][:8]}"


def test_megavoice_keeps_each_chunk(tmp_path, env):
    live = tmp_path / "megavoice.toml"
    live.write_text('[take]\nwhole_max = "2.5s"\n')
    env["engine"]["fa"]["config"] = str(live)
    E.run(env, "fa")
    for r in store(env).values():
        (o,) = decoded(r, "fa")
        if r["audio"]["dur_s"] <= 2.5:
            assert [x["category"] for x in o["segments"]] == ["whole"]
            continue
        half = int(r["audio"]["dur_s"] * 16000) // 2 / 16000
        assert [(x["start_s"], x["end_s"], x["category"], x["origin"]) for x in o["segments"]] == [
            (0.0, half, "chunk-pause", {"start": "start", "end": "pause"}),
            (half, r["audio"]["dur_s"], "tail", {"start": "pause", "end": "tail"})]
        assert o["text"] == J.join(x["text"] for x in o["segments"]) and o["path"] == "chunked"


def test_config_sha_changes_with_a_vocabulary_file(tmp_path, env):
    first = config_sha(E.get(env, "fa").config())
    assert first == config_sha(E.get(env, "fa").config())
    Path(env["vocabulary"]["hotwords"]).write_text("# terms\nNimbus\nOrbitly\nQuasar\n")
    second = config_sha(E.get(env, "fa").config())
    assert second != first
    E.run(env, "fa")
    Path(env["vocabulary"]["corrections"]).write_text("mishearing\tintended\n")
    assert config_sha(E.get(env, "fa").config()) != second
    assert config_sha(E.get(env, "cli").config()) == config_sha(E.get(env, "cli").config())


def test_cloud_engine_without_opt_in_refuses_before_any_call(tmp_path, env):
    env["engine"]["db"]["cloud"] = False  # a profile that got past load() some other way
    with pytest.raises(E.CloudRefused, match="set cloud = true"):
        E.run(env, "db", yes=True)
    assert calls(tmp_path) == []  # not even `config show`


def test_cloud_batch_over_the_ceiling_needs_yes(tmp_path, env):
    with pytest.raises(E.CloudRefused, match=r"sends 0\.00 h .*4 take\(s\).*ceiling of 0\.00 h; pass --yes"):
        E.run(env, "db")
    assert calls(tmp_path, cmd="replay") == []
    s = E.run(env, "db", yes=True)
    assert s["decoded"] == 4 and s["hours_sent"] == round(sum(DURS) / 3600, 4)
    ledger = [json.loads(x) for x in (Path(env["profile"]["data"]) / "cloud.jsonl").read_text().splitlines()]
    assert [(e["status"], e["engine"], e["takes"], e["hours"]) for e in ledger] == [
        ("sending", "db", 4, s["hours_sent"]), ("sent", "db", 4, s["hours_sent"])]
    assert E.run(env, "db")["hours_sent"] == 0  # all cached: nothing sent, nothing to allow


def test_resumed_batch_decodes_only_missing_ids(tmp_path, env, monkeypatch):
    monkeypatch.setenv("FAKE_MEGAVOICE_FAIL_AFTER", "2")
    s = E.run(env, "fa", workers=1)
    assert (s["decoded"], s["failed"]) == (2, 2)
    failed = {i for i, r in store(env).items() if decoded(r, "fa")[0]["error"]}
    assert len(failed) == 2 and all("exited 1" in decoded(store(env)[i], "fa")[0]["error"] for i in failed)
    monkeypatch.delenv("FAKE_MEGAVOICE_FAIL_AFTER")
    s = E.run(env, "fa", workers=1)
    assert (s["cached"], s["decoded"], s["failed"]) == (2, 2, 0)
    assert len(calls(tmp_path, cmd="replay")[-1]["wavs"]) == 2
    assert all(not decoded(r, "fa")[0]["error"] for r in store(env).values())
    assert E.run(env, "fa")["cached"] == 4 and len(calls(tmp_path, cmd="replay")) == 2


def test_a_foreign_lock_refuses_the_replay_dir(tmp_path, env):
    sha = config_sha(E.get(env, "fa").config())
    p0 = Path(env["profile"]["data"]) / "hyps" / "fa" / "base" / f"{sha}.work" / "p0"
    p0.mkdir(parents=True)
    (p0 / ".lock").write_text(str(os.getppid()))  # a live process holds it
    with pytest.raises(E.EngineError, match="replay dir in use"):
        E.run(env, "fa")
    assert calls(tmp_path, cmd="replay") == []
    (p0 / ".lock").write_text("999999999")  # a dead one does not
    assert E.run(env, "fa")["decoded"] == 4


def test_the_engine_stays_pinned(env):
    with pytest.raises(E.EngineError, match="asr.engine is pinned"):
        E.run(env, "fa", variant=Variant("cand", set={"asr.engine": "doubao"}))


def test_megavoice_not_installed_is_unavailable(env):
    env["engine"]["fa"]["bin"] = "no-such-megavoice-binary"
    with pytest.raises(E.Unavailable, match="not installed"):
        E.run(env, "fa")


def test_an_older_megavoice_decodes_without_chunks(tmp_path, env, monkeypatch):
    monkeypatch.setenv("FAKE_MEGAVOICE_OLD", "1")  # no `version`, so no replay -chunks
    assert E.run(env, "fa")["decoded"] == 4
    assert all(c["chunks"] is None for c in calls(tmp_path, cmd="replay"))
    assert all(decoded(r, "fa")[0]["segments"] is None for r in store(env).values())


def test_funasr_cli_decodes_the_runtimes_segments(tmp_path, env):
    live = tmp_path / "megavoice.toml"  # the runtime's constants: whole up to 2.5 s, chunks of at most 1 s
    live.write_text('[take]\nwhole_max = "2.5s"\nchunk_max = "1s"\n')
    env["engine"]["fa"]["config"] = str(live)
    s = E.run(env, "cli")
    assert (s["decoded"], s["model"]) == (4, "qwen3-0.6b-q8_0.gguf")
    starts = [c for c in calls(tmp_path, "engine.log") if "argv" in c]
    assert len(starts) == 1 and starts[0]["argv"][-2:] == ["--hotwords-cjk", "--serve"]
    reqs = sorted((c["wav"], c["whole"]) for c in calls(tmp_path, "engine.log") if "wav" in c)
    segs = R.load_segments(env["profile"]["data"])  # the segment step ran first
    assert reqs == sorted((Path(x["wav"]).name, x["category"] == "whole") for x in segs.values())
    assert len(reqs) == 1 + 1 + 3 + 4  # whole: one window, no VAD; each chunk with the CLI's VAD
    for r in store(env).values():
        (o,) = decoded(r, "cli")
        mine = sorted((x for x in segs.values() if x["take"] == r["id"]), key=lambda x: x["n"])
        whole = r["audio"]["dur_s"] <= 2.5
        assert o["path"] == ("whole" if whole else "chunked")
        assert [x["category"] == "whole" for x in mine] == [whole] * len(mine)
        assert [x["segment"] for x in o["segments"]] == [x["id"] for x in mine]
        for x, seg in zip(o["segments"], mine):
            sha8 = hashlib.sha256(Path(seg["wav"]).read_bytes()).hexdigest()[:8]
            assert x["text"] == f"fake {sha8}" + (" whole" if whole else "") + " hw=Nimbus, Orbitly"
        assert o["text"] == J.join(x["text"] for x in o["segments"])
        assert o["text_raw"].startswith("[breath] fake")


def test_funasr_cli_restarts_a_dead_process(tmp_path, env, monkeypatch):
    monkeypatch.setenv("FAKE_ENGINE_DIE_AFTER", "1")
    s = E.run(env, "cli")
    assert (s["decoded"], s["failed"]) == (4, 0)
    assert len([c for c in calls(tmp_path, "engine.log") if "argv" in c]) == 4


def test_recorded_engine_reads_what_the_source_holds(env):
    before = store(env)
    s = E.run(env, "rec")
    assert (s["decoded"], s["failed"]) == (1, 3)  # one take has a .txt
    h = E.Hyps(s["hyps"]).load()
    (ok,) = [x for x in h.values() if not x["output"]["error"]]
    assert ok["output"]["text"] == "Nimbus 上线了" and ok["output"]["kind"] == "recorded"
    assert store(env) == before  # recorded hypotheses are not written back as outputs


def test_cli_engines_run_and_list(tmp_path, env, capsys):
    cfg = env["_path"]
    assert cli.main(["--config", cfg, "engines", "run", "fa"]) == 0
    assert "fa: 4 take(s): 0 cached, 4 decoded, 0 failed" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cli.main(["--config", cfg, "engines", "run", "db"])
    assert "pass --yes" in str(e.value)
    assert cli.main(["--config", cfg, "engines", "run", "db", "--yes", "--id", "dir:20260301-take0"]) == 0
    assert "db: 1 take(s)" in capsys.readouterr().out
    assert cli.main(["--config", cfg, "engines", "list"]) == 0
    out = capsys.readouterr().out
    assert "db  megavoice  cloud" in out and "cli  funasr-cli  local" in out


def test_clean_joins_like_megavoice():
    assert clean("[breath] 你 好 hello world /sil 世 界 [SPK]") == "你好 hello world 世界"
