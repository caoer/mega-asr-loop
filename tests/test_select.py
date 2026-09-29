import hashlib
import json
from pathlib import Path

import pytest

from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import export as X
from mega_asr_loop import labels as L
from mega_asr_loop import record as R
from mega_asr_loop import select as S
from mega_asr_loop import speakers
from mega_asr_loop import split as SP

SEL = {"tau": 0.25, "snr_floor_db": 5.0, "srmr_floor": 1.0, "engines": []}
FAM = {"e0": "alpha", "e1": "beta", "e2": "gamma"}  # each fixture engine its own declared family


def outs(*texts, kind="recorded"):
    return [{"engine": f"e{i}", "model": None, "kind": kind, "path": None, "config_sha": None, "text": t}
            for i, t in enumerate(texts)]


def row(rid, texts=(), q=None, **kw):
    return {"id": rid, "outputs": outs(*texts), "quality": q or {"snr_db": 20.0, "srmr": 2.5, "speech_s": 3.0}, **kw}


def v(r, fam=FAM, **sel):
    return S.verdict(r, {**SEL, **sel}, fam)


# --- select -----------------------------------------------------------------------------------------------------

def test_clause_a_three_engines_no_two_agree():
    got = v(row("mv:1", ("部署 Nimbus 的脚本", "Orbitly 日志级别", "明天下午开会")))
    assert (got["tag"], got["clause"], got["n_engines"]) == ("exclude", "a", 3)
    assert v(row("mv:1", ("部署 Nimbus 的脚本", "部署 Nimbus 的脚本", "明天下午开会")))["tag"] == "keep"


@pytest.mark.parametrize("q", [{"snr_db": 3.0, "srmr": 2.0, "speech_s": 2}, {"snr_db": 18.0, "srmr": 0.8, "speech_s": 2}])
def test_clause_b_two_disagree_below_the_floor(q):
    got = v(row("mv:1", ("hello Orbitly team", "今天天气很好"), q))
    assert (got["tag"], got["clause"]) == ("exclude", "b")


def test_two_disagreeing_on_good_audio_are_kept():
    got = v(row("mv:1", ("hello Orbitly team", "今天天气很好")))
    assert (got["tag"], got["clause"], got["why"]) == ("keep", None, "2 families disagree on audio above the floor")


def test_clause_c_all_empty_over_speech():
    got = v(row("mv:1", ("", "嗯"), {"snr_db": 12.0, "srmr": 2.0, "speech_s": 1.5}))
    assert (got["tag"], got["clause"]) == ("exclude", "c")  # a filler alone is empty
    assert v(row("mv:1", ("", ""), {"snr_db": 12.0, "speech_s": 0.2}))["why"] == "no speech, no text"


def test_a_band_is_never_a_clause():
    worst = {"snr_db": -6.0, "srmr": 0.3, "speech_s": 4.0, "clip_runs": 50, "bw_edge_hz": 3000}
    for texts in (("部署 Nimbus 的脚本", "部署 Nimbus 的脚本"), ("a b c d", "a b c d", "a b c e")):
        assert v(row("mv:1", texts, worst))["tag"] == "keep"


def test_one_output_is_not_assessed_and_errors_do_not_vote():
    r = row("mv:1", ("部署 Nimbus 的脚本",))
    r["outputs"].append({"engine": "e9", "text": None, "error": "timeout"})
    got = v(r)
    assert (got["tag"], got["assessed"], got["n_engines"]) == ("keep", False, 1)


def test_a_family_votes_once_and_an_undeclared_engine_never():
    r = row("mv:1", ("部署 Nimbus 的脚本", "Orbitly 日志级别", "明天下午开会"))
    got = v(r, fam={"e0": "alpha", "e1": "beta"})  # e2 declared nowhere: unknown, no vote
    assert (got["n_engines"], got["clause"]) == (2, None)
    got = v(r, fam={"e0": "alpha", "e1": "alpha", "e2": "beta"})  # e0 and e1 one family: its last output votes
    assert got["n_engines"] == 2 and S.voters(r, {"e0": "alpha", "e1": "alpha", "e2": "beta"}) == {
        "alpha": "Orbitly 日志级别", "beta": "明天下午开会"}
    assert v(r, fam={})["why"] == "not assessed: fewer than 2 voting families"


def test_tokens_fold_numbers_letters_and_fillers():
    assert S.toks("嗯 版本 123 的 A S R") == S.toks("版本一二三的 ASR") == ["版", "本", "#", "的", "asr"]
    assert S.toks("one two three uh") == ["#"]


def test_engines_setting_limits_the_voters():
    r = row("mv:1", ("hello Orbitly team", "今天天气很好", "hello Orbitly team"))
    assert v(r)["tag"] == "keep"
    got = v(r, engines=["e0", "e1"])
    assert got["n_engines"] == 2 and got["clause"] is None


def store_cfg(tmp_path, rows, **split):
    data = tmp_path / "root"
    data.mkdir(exist_ok=True)
    R.merge(data, rows)
    labs = [L.reference_label(r, "2026-03-01T00:00:00+00:00") for r in rows if r.get("reference")]
    if labs:  # a reference is the view of its label row, as sources and `calibrate collect` write them
        R.append_labels(data, labs)
    extra = "".join(f"{k} = {json.dumps(v)}\n" for k, v in split.items())
    p = tmp_path / "config.toml"
    p.write_text(f"[profile]\ndata = '{data}'\n[split]\n{extra}[families]\ne0 = 'alpha'\ne1 = 'beta'\n"
                 f"e2 = 'gamma'\n")
    return C.load(p)


def test_select_run_writes_rows_and_report(tmp_path):
    cfg = store_cfg(tmp_path, [
        {**row("mv:20260301-091500", ("a b", "c d", "e f")), "audio": {"dur_s": 3.6}, "source": {"kind": "megavoice"}},
        {**row("sp:u1", ("hi there", "hi there")), "audio": {"dur_s": 7.2}, "source": {"kind": "spokenly"}}])
    s = S.run(cfg)
    assert (s["excluded"], s["by_clause"], s["hours_excluded"]) == (1, {"a": 1}, 0.001)
    got = R.load(cfg["profile"]["data"])
    assert got["mv:20260301-091500"]["selection"]["rule"] == "select-v2 tau=0.25 snr<5.0 srmr<1.0"
    md = Path(s["report"]).read_text()
    assert "| megavoice | 1 | 1 | 0.00 | 1 | 0.001 | (a) 1 |" in md and "## Disagreement by snr_db band" in md


# --- split ------------------------------------------------------------------------------------------------------

def mv(stamp, engine="funasr", dur=3.0):
    return {"id": f"mv:{stamp}", "source": {"kind": "megavoice", "day": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"},
            "audio": {"dur_s": dur}, "outputs": [{"engine": engine, "kind": "recorded", "delivered": True,
                                                   "text": "x"}]}


def sp(uid, day):
    return {"id": f"sp:{uid}", "source": {"kind": "spokenly", "day": day}, "audio": {"dur_s": 5.0}}


def splits(cfg):
    return {i: r["split"]["tag"] for i, r in R.load(cfg["profile"]["data"]).items()}


def test_megavoice_split_is_the_sessions_stratified_rule(tmp_path):
    stamps = [f"20260926-1{i:02d}000" for i in range(10)]
    cfg = store_cfg(tmp_path, [mv(s) for s in stamps] + [mv("20260926-230000", "doubao")],
                    salt="calib-dataset-v1", heldout=0.3)
    SP.run(cfg)
    got = splits(cfg)
    order = sorted(stamps, key=lambda s: hashlib.sha256(f"calib-dataset-v1:{s}".encode()).hexdigest())
    assert {s for s in stamps if got[f"mv:{s}"] == "heldout"} == set(order[:3])  # round(0.3 * 10)
    assert got["mv:20260926-230000"] == "dev"  # its own (day, doubao) stratum of 1: round(0.3) = 0
    assert R.load(cfg["profile"]["data"])["mv:" + stamps[0]]["split"]["rule"] == "day-engine/calib-dataset-v1/0.3"


def test_a_rerun_with_new_rows_moves_no_existing_split(tmp_path):
    first = [mv(f"20260926-1{i:02d}000") for i in range(10)] + [sp(f"u{i}", f"2026-04-{i + 1:02d}") for i in range(20)]
    cfg = store_cfg(tmp_path, first)
    SP.run(cfg)
    before = splits(cfg)
    R.merge(cfg["profile"]["data"], [mv(f"20260926-2{i:02d}000") for i in range(10)]
            + [sp(f"v{i}", f"2026-04-{i + 1:02d}") for i in range(20)])
    s = SP.run(cfg)
    after = splits(cfg)
    assert s["assigned"] == 30 and all(after[i] == t for i, t in before.items())
    held = [i for i in after if i.startswith("mv:") and after[i] == "heldout"]
    assert len(held) == round(0.3 * 20)  # the stratum's share holds as it grows
    for i in range(20):  # Spokenly: a whole day on one side
        assert after[f"sp:u{i}"] == after[f"sp:v{i}"]
    assert SP.run(cfg)["assigned"] == 0


def test_a_salt_bump_reassigns_and_a_changed_fraction_is_refused(tmp_path):
    rows = [sp(f"u{i}", f"2026-05-{i + 1:02d}") for i in range(30)]
    cfg = store_cfg(tmp_path, rows, salt="v1")
    SP.run(cfg)
    v1 = splits(cfg)
    cfg["split"]["heldout"] = 0.5
    with pytest.raises(SP.SplitRuleChanged, match=r"bump \[split\] salt"):
        SP.run(cfg)
    assert splits(cfg) == v1  # nothing written
    cfg["split"]["salt"] = "v2"
    assert SP.run(cfg)["assigned"] == 30
    v2 = splits(cfg)
    assert v2 != v1 and all(r["split"]["rule"] == "day/v2/0.5" for r in R.load(cfg["profile"]["data"]).values())


def test_per_kind_salt_reproduces_the_spokenly_corpus_split(tmp_path):
    from mega_asr_loop.sources.spokenly_extract import SPLIT_SALT, TEST_FRACTION, unit_hash
    days = [f"2026-04-{d:02d}" for d in range(1, 31)]
    cfg = store_cfg(tmp_path, [sp(f"u{i}", d) for i, d in enumerate(days)],
                    salt_spokenly=SPLIT_SALT, heldout_spokenly=TEST_FRACTION)
    SP.run(cfg)
    got = splits(cfg)
    assert [got[f"sp:u{i}"] == "heldout" for i in range(30)] == [unit_hash(SPLIT_SALT, d) < TEST_FRACTION
                                                                  for d in days]


# --- export -----------------------------------------------------------------------------------------------------

def ready(rid, day, tag, ref=None, tier="reviewed", **kw):
    r = {"id": rid, "source": {"kind": "folder", "day": day, "wav": f"/data/{rid[4:]}.wav"},
         "audio": {"dur_s": 2.0}, "lang": {"tag": "mixed"}, "split": {"tag": tag, "rule": "day/v1/0.3"},
         "outputs": [{"engine": "spokenly", "model": "soniox-stt", "kind": "recorded", "text": f"label {rid}"}], **kw}
    if ref:
        r["reference"] = {"text": ref, "tier": tier, "convention": "annotator/v1"}
    return r


@pytest.fixture
def exp(tmp_path):
    rows = [ready(f"dir:2026030{d}-t{i}", f"2026-03-0{d}", "dev", ref=f"参考 [?Nimbus|Nimbos] {d}{i}")
            for d in range(1, 8) for i in range(3)]
    rows += [ready("dir:20260309-h0", "2026-03-09", "heldout", ref="held out text"),
             ready("dir:20260301-x0", "2026-03-01", "dev", ref="excluded", selection={"tag": "exclude", "clause": "a"}),
             ready("dir:20260301-m0", "2026-03-01", "dev", ref="multi", speaker={"class": "multi"}),
             ready("dir:20260301-c0", "2026-03-01", "dev", ref="consensus only", tier="consensus")]
    return store_cfg(tmp_path, rows)


def test_heldout_never_appears_in_an_export(tmp_path, exp):
    s = X.export(exp, "manifest", valid=0.3, out=tmp_path / "m")
    got = [json.loads(x) for p in ("train", "valid") for x in (tmp_path / "m" / f"{p}.jsonl").read_text().splitlines()]
    ids = {g["id"] for g in got}
    assert len(ids) == 21 and not any("h0" in i or "x0" in i or "m0" in i or "c0" in i for i in ids)
    assert s["skipped"] == {"held out": 1, "excluded by select": 1, "speaker multi": 1, "reference below reviewed": 1}
    valid = {json.loads(x)["id"] for x in (tmp_path / "m" / "valid.jsonl").read_text().splitlines()}
    by_day = {}
    for i in ids:  # train and valid split by whole days
        by_day.setdefault(i[4:12], set()).add(i in valid)
    assert all(len(parts) == 1 for parts in by_day.values()) and s["valid_takes"] > 0 and s["train"] > 0


def test_manifest_and_folder_carry_convention(tmp_path, exp):
    X.export(exp, "manifest", valid=0.0, out=tmp_path / "m")
    g = json.loads((tmp_path / "m" / "train.jsonl").read_text().splitlines()[0])
    assert set(g) == {"id", "wav", "ref", "lang", "dur_s", "source", "convention", "label"}
    assert g["convention"] == "annotator/v1" and "[?" not in g["ref"] and "Nimbus" in g["ref"]
    X.export(exp, "folder", label="spokenly", valid=0.0, out=tmp_path / "f")
    labels = [json.loads(x) for x in (tmp_path / "f" / "labels.jsonl").read_text().splitlines()]
    assert labels and all(x["convention"] == "spokenly/soniox-stt/recorded" for x in labels)
    first = labels[0]
    assert first["name"].startswith("2026030")
    assert (tmp_path / "f" / "train" / f"{first['name']}.txt").read_text() == f"label {first['id']}\n"
    assert (tmp_path / "f" / "train" / f"{first['name']}.wav").is_symlink()
    assert json.loads((tmp_path / "f" / "export.json").read_text())["conventions"] == {
        "spokenly/soniox-stt/recorded": len(labels)}


def test_export_refuses_a_used_dir(tmp_path, exp):
    X.export(exp, "manifest", out=tmp_path / "m")
    with pytest.raises(X.ExportError, match="not empty"):
        X.export(exp, "manifest", out=tmp_path / "m")


# --- speakers ---------------------------------------------------------------------------------------------------

def test_speakers_split_merges_the_class(tmp_path, exp, monkeypatch):
    stub = tmp_path / "speakers.py"
    stub.write_text("import json, sys\n"
                    "out = sys.argv[sys.argv.index('--out') + 1]\n"
                    "open(out, 'w').write(json.dumps({'id': 'dir:20260301-t0', 'class': 'multi', 'score': 0.12,"
                    " 'method': 'cam++'}) + '\\n' + json.dumps({'id': 'dir:gone', 'class': 'single'}) + '\\n')\n")
    monkeypatch.setattr(speakers.shutil, "which", lambda _: None)  # run the stub with this interpreter
    assert speakers.split(exp, script=stub) == {"multi": 1}
    assert R.load(exp["profile"]["data"])["dir:20260301-t0"]["speaker"] == {"class": "multi", "score": 0.12,
                                                                          "method": "cam++"}
    with pytest.raises(speakers.SpeakersError, match="no script"):
        speakers.split(exp, script=tmp_path / "missing.py")


def test_cli_select_split_export(tmp_path, exp, capsys):
    p = exp["_path"]
    assert cli.main(["--config", p, "select"]) == 0
    assert cli.main(["--config", p, "split"]) == 0
    assert cli.main(["--config", p, "export", "--out", str(tmp_path / "e")]) == 0
    out = capsys.readouterr().out
    assert "select: 25 take(s)" in out and "split: 0 take(s) newly assigned" in out and "skipped 1: held out" in out
