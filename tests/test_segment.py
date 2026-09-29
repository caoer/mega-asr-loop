import json
import struct
import sys
from pathlib import Path

import pytest

import segaudio
from conftest import REAL_ASRBENCH
from fakewav import write_wav
from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import dataset as D
from mega_asr_loop import join as J
from mega_asr_loop import labels as L
from mega_asr_loop import record as R
from mega_asr_loop import segment as S
from mega_asr_loop import sources

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "segment"


def wrap(path, script):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / script}" "$@"\n')
    path.chmod(0o755)
    return path


def profile(tmp_path, rec, megavoice=None):
    p = tmp_path / "config.toml"
    engine = ""
    if megavoice:
        engine = f'[engine.mv]\nkind = "megavoice"\nengine = "funasr"\nbin = "{megavoice[0]}"\nconfig = "{megavoice[1]}"\n'
    p.write_text(f'[profile]\ndata = "{tmp_path / "root"}"\n[[source]]\nkind = "folder"\npath = "{rec}"\n{engine}')
    cfg = C.load(p)
    sources.ingest(cfg)
    return cfg


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Two takes (2 s, 5 s) and a megavoice whose take.* are whole 3 s, pause 700 ms, max 2 s."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("MEGAVOICE_CONFIG", raising=False)
    rec = tmp_path / "rec"
    rec.mkdir()
    write_wav(rec / "20260301-short.wav", 2.0)
    write_wav(rec / "20260302-long.wav", 5.0, freq=300)
    live = tmp_path / "megavoice.toml"
    live.write_text('[take]\nwhole_max = "3s"\nchunk_pause = "700ms"\nchunk_max = "2s"\n')
    return profile(tmp_path, rec, (wrap(tmp_path / "bin" / "megavoice", "fake-megavoice"), live))


def splits(tmp_path):
    p = tmp_path / "asrbench.log"
    return [c["argv"] for c in map(json.loads, p.read_text().splitlines()) if c["argv"][0] == "split"] \
        if p.exists() else []


def pcm(path):
    b = Path(path).read_bytes()
    at = b.index(b"data") + 8
    return b[at:at + struct.unpack("<I", b[at - 4:at])[0]]


def live(cfg):
    return [s for s in R.load_segments(cfg["profile"]["data"]).values() if not s["superseded"]]


def test_category_per_decision_4():
    assert S.category("whole", "whole") == "whole"
    assert S.category("start", "pause") == "chunk-pause"
    assert S.category("pause", "pause") == "chunk-pause"
    assert S.category("pause", "max") == "chunk-forced"
    assert S.category("max", "pause") == "chunk-forced"  # a forced cut damages both neighbours
    assert S.category("max", "tail") == "chunk-forced"
    assert S.category("pause", "tail") == "tail"
    assert S.category("start", "tail") == "tail"


def test_segments_carry_the_rule_both_reasons_and_the_runtime_constants(tmp_path, env):
    s = S.run(env)
    assert (s["from"], s["cut"], s["added"], s["warnings"]) == ("megavoice", 2, 4, [])
    assert s["constants"] == {"whole_max_s": 3.0, "pause_ms": 700, "max_s": 2.0, "min_s": 3.0, "margin_db": 8.0}
    for argv in splits(tmp_path):  # megavoice's values, min and margin explicit
        assert argv[1:11] == ["-pause", "700", "-max", "2", "-min", "3", "-margin", "8", "-whole", "3s"]
    takes = R.load(env["profile"]["data"])
    by = {}
    for seg in live(env):
        by.setdefault(seg["take"], []).append(seg)
    short, long_ = by["dir:20260301-short"], sorted(by["dir:20260302-long"], key=lambda x: x["n"])
    sha = takes["dir:20260301-short"]["audio"]["sha256"]
    assert [x["id"] for x in short] == [f"dir:20260301-short#{s['rule']}#{sha[:8]}#1"]
    assert (short[0]["origin"], short[0]["category"], short[0]["start_s"], short[0]["end_s"]) == (
        {"start": "whole", "end": "whole"}, "whole", 0.1, 1.9)
    assert [(x["origin"]["start"], x["origin"]["end"], x["category"]) for x in long_] == [
        ("start", "max", "chunk-forced"), ("max", "max", "chunk-forced"), ("max", "tail", "chunk-forced")]
    assert s["by_category"] == {"whole": 1, "chunk-forced": 3}
    for x in short + long_:
        assert x["cut"] == {"rule": s["rule"], "constants": s["constants"], "chunker_version": "1", "from": "megavoice"}
        whole = pcm(takes[x["take"]]["source"]["wav"])
        assert pcm(x["wav"]) == whole[round(x["start_s"] * 32000):round(x["end_s"] * 32000)]
    rule = D.load(env["profile"]["data"])["rules"]["cut"][s["rule"]]
    assert rule["megavoice"]["chunker"] == "1" and rule["asrbench"] == {"chunker": "1", "revision": "fake"}


def test_a_rerun_is_a_no_op(tmp_path, env):
    S.run(env)
    before = (Path(env["profile"]["data"]) / "segments.jsonl").read_bytes()
    n = len(splits(tmp_path))
    s = S.run(env)
    assert (s["cut"], s["cached"], s["added"], s["superseded"]) == (0, 2, 0, 0)
    assert len(splits(tmp_path)) == n
    assert (Path(env["profile"]["data"]) / "segments.jsonl").read_bytes() == before


def test_a_changed_constant_is_a_new_rule_and_old_labels_stay(tmp_path, env, monkeypatch):
    first = S.run(env)
    root = env["profile"]["data"]
    (old,) = [x for x in live(env) if x["take"] == "dir:20260301-short"]
    R.append_labels(root, [L.label("segment", old["id"], "旧的切分", "engine")])
    Path(env["engine"]["mv"]["config"]).write_text('[take]\nwhole_max = "3s"\nchunk_pause = "800ms"\n'
                                                   'chunk_max = "2s"\n')
    second = S.run(env)
    assert second["rule"] != first["rule"] and second["cut"] == 2 and second["superseded"] == 4
    assert all(x["cut"]["rule"] == second["rule"] for x in live(env))
    stored = R.load_segments(root)
    assert stored[old["id"]]["superseded"] is True
    (lab,) = R.load_labels(root).values()
    assert lab["target"] == old["id"]  # the label stays on the old id; nothing is inherited
    monkeypatch.setenv("FAKE_ASRBENCH_CHUNKER", "2")  # a new chunker version is a new rule too
    assert S.run(env)["rule"] not in (first["rule"], second["rule"])


def test_a_changed_recording_is_a_new_audio_rev(tmp_path, env):
    S.run(env)
    write_wav(tmp_path / "rec" / "20260301-short.wav", 2.0, freq=500)
    sources.ingest(env)
    s = S.run(env)
    assert (s["cut"], s["superseded"]) == (1, 1)
    sha = R.load(env["profile"]["data"])["dir:20260301-short"]["audio"]["sha256"]
    (seg,) = [x for x in live(env) if x["take"] == "dir:20260301-short"]
    assert seg["id"].split("#")[2] == sha[:8]


def test_without_megavoice_the_defaults(tmp_path, capsys):
    rec = tmp_path / "rec"
    rec.mkdir()
    write_wav(rec / "20260301-a.wav", 1.0)
    cfg = profile(tmp_path, rec)
    assert cli.main(["--config", cfg["_path"], "segment"]) == 0
    out = capsys.readouterr().out
    assert "runtime constants from defaults (no megavoice engine" in out
    assert "(defaults: whole 60 s, pause 1900 ms, max 30 s; chunker 1): 1 take(s), 1 cut" in out
    assert splits(tmp_path)[0][1:11] == ["-pause", "1900", "-max", "30", "-min", "3", "-margin", "8", "-whole", "60s"]


def test_a_missing_or_old_asrbench_refuses(tmp_path, env, monkeypatch):
    with monkeypatch.context() as m:
        m.delenv("MEGA_ASR_ASRBENCH")
        m.setenv("PATH", str(tmp_path / "empty"))
        with pytest.raises(S.SegmentError, match="needs mega-asr's asrbench"):
            S.run(env)
    monkeypatch.setenv("FAKE_ASRBENCH_OLD", "1")
    with pytest.raises(S.SegmentError, match="no `version` verb"):
        S.run(env)
    assert not (Path(env["profile"]["data"]) / "segments.jsonl").exists()  # nothing cut with a fallback


def test_chunker_versions_that_differ_warn(env, monkeypatch):
    monkeypatch.setenv("FAKE_MEGAVOICE_CHUNKER", "2")
    s = S.run(env)
    assert s["warnings"] == ["megavoice's chunker version is 2, asrbench's 1: the cuts follow asrbench; rebuild both "
                             "from one mega-asr revision"]
    assert D.load(env["profile"]["data"])["rules"]["cut"][s["rule"]]["megavoice"]["chunker"] == "2"


@pytest.mark.parametrize("bench", ["stub", "real"])
def test_segment_boundaries_are_asrbenchs(tmp_path, monkeypatch, bench):
    """tests/fixtures/segment/ holds the real asrbench's cuts at the default constants; the loop's segments carry
    exactly its boundaries, edges and samples: through tests/fake-asrbench, which replays those files, and through a
    real asrbench when $MEGA_ASR_ASRBENCH names one."""
    fx = json.loads((FIXTURE / "fixture.json").read_text())
    if bench == "real":
        if not REAL_ASRBENCH:
            pytest.skip("set MEGA_ASR_ASRBENCH to a real asrbench to cut the fixture with it")
        monkeypatch.setenv("MEGA_ASR_ASRBENCH", REAL_ASRBENCH)
    wavs = segaudio.write_all(tmp_path / "rec")
    cfg = profile(tmp_path, tmp_path / "rec")
    s = S.run(cfg)
    if bench == "real":
        assert s["chunker"] == fx["asrbench"]["chunker"], "a new chunker: regenerate with make_segment_fixture.py"
    assert s["constants"] == fx["constants"]
    got = {}
    for seg in live(cfg):
        got.setdefault(seg["take"].split(":", 1)[1], []).append(seg)
    assert sorted(got) == sorted(fx["takes"]) == sorted(wavs)
    for name, segs in got.items():
        segs.sort(key=lambda x: x["n"])
        rows = [ln.split("\t") for ln in (FIXTURE / f"{name}.cuts.tsv").read_text().splitlines()[1:]]
        assert [(round(x["start_s"] * 16000), round(x["end_s"] * 16000), x["origin"]["start"], x["origin"]["end"])
                for x in segs] == [(int(r[1]), int(r[2]), r[6], r[7]) for r in rows]
        take = pcm(wavs[name])
        assert all(pcm(x["wav"]) == take[2 * int(r[1]):2 * int(r[2])] for x, r in zip(segs, rows))
    assert [x["category"] for x in sorted(got["long-pause-max-tail"], key=lambda x: x["n"])] == [
        "chunk-pause", "chunk-forced", "chunk-forced", "tail"]
    assert [x["category"] for n in ("whole-trimmed", "whole-60s") for x in got[n]] == ["whole", "whole"]


def test_join_is_megavoices():
    rows = [json.loads(ln) for ln in (HERE / "fixtures" / "join" / "joins.jsonl").read_text().splitlines()]
    joins = [r for r in rows if "parts" in r]
    assert len(joins) == 25 and all(J.join(r["parts"]) == r["join"] for r in joins)
    (cjk,) = [r["cjk_ranges"] for r in rows if "cjk_ranges" in r]
    assert all(J.cjk(chr(lo)) and J.cjk(chr(hi)) for lo, hi in cjk)
    assert sum(hi - lo + 1 for lo, hi in cjk) == sum(J.cjk(chr(o)) for o in range(0x110000))
    (space,) = [r["space_ranges"] for r in rows if "space_ranges" in r]
    assert {chr(o) for lo, hi in space for o in range(lo, hi + 1)} == J._SPACE
