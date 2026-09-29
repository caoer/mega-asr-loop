"""Schema 2: the four stores, dataset.json, migrate (+ --import-recipe) and labels resolve. Fabricated data only."""
import json
import re

import pytest

from mega_asr_loop import cli
from mega_asr_loop import dataset as D
from mega_asr_loop import labels as L
from mega_asr_loop import migrate as M
from mega_asr_loop import record as R

AT = "2026-03-01T12:00:00+00:00"
V1 = [
    {"id": "mv:20260101-120000", "source": {"kind": "megavoice", "wav": "/x/a.wav"},
     "outputs": [{"engine": "funasr", "model": "nano", "kind": "recorded", "path": None, "config_sha": None,
                  "text": "你好世界"}],
     "reference": {"text": "你好世界", "uncertain": [], "tier": "label", "convention": "user", "batch": None,
                   "reviewed": False, "agreement": None, "labeled_at": "2026-01-02T10:00:00+00:00",
                   "label_source": "tui", "correct": [{"from": "你号", "to": "你好"}]},
     "split": {"tag": "dev", "rule": "day/v1/0.3"}},
    {"id": "mv:20260102-120000", "source": {"kind": "megavoice", "wav": "/x/b.wav"},
     "reference": {"text": "Zephyr [?部署|布署]好了", "uncertain": [{"span": "部署"}], "tier": "reviewed",
                   "convention": "rubric-v1", "batch": "b2", "reviewed": True, "agreement": 0.93,
                   "source": "doubao raw + sent text", "notes": "one name", "resolved": "reviewer's reading"}},
    {"id": "sp:6f1c-uuid", "source": {"kind": "spokenly", "wav": "/x/c.wav"},
     "outputs": [{"engine": "spokenly", "model": "soniox-v3", "kind": "recorded", "path": None,
                  "config_sha": None, "text": "hello world"}]},
    {"id": "dir:standup", "source": {"kind": "folder", "wav": "/x/d.wav"},
     "outputs": [{"engine": "user", "model": None, "kind": "recorded", "path": None, "config_sha": None,
                  "text": "今天开会", "convention": "user"}],
     "reference": {"text": "今天开会", "uncertain": [], "convention": "user"}},  # no tier
]


def v1_store(root, rows=V1):
    root.mkdir(parents=True, exist_ok=True)
    (root / "takes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return root


def cfg_file(tmp_path, data):
    p = tmp_path / "config.toml"
    p.write_text(f'[profile]\ndata = "{data}"\n')
    return p


def test_v1_store_migrates_with_a_backup_and_every_field_mapped(tmp_path):
    root = v1_store(tmp_path / "data")
    original = (root / "takes.jsonl").read_bytes()
    s = M.migrate(root, at=AT)

    assert (root / "backup" / "2026-03-01" / "takes.jsonl").read_bytes() == original
    assert json.loads((root / "backup" / "2026-03-01" / "migrate.json").read_text())["status"] == "done"
    assert s["takes"] == 4 and s["labels"] == 3 and s["engine_labels"] == 2
    assert s["untiered"] == ["dir:standup"]  # a reference without a tier is listed
    ds = json.loads((root / "dataset.json").read_text())
    assert ds["schema"] == 2 and ds["migrations"][0]["untiered"] == ["dir:standup"]
    assert ds["counts"] == {"takes": 4, "segments": 0, "labels": 5, "decisions": 0}
    assert ds["rules"] == {"split": ["day/v1/0.3"]}

    takes, labels = R.load(root), R.load_labels(root)
    assert all(t["v"] == 2 for t in takes.values()) and all(x["v"] == 2 for x in labels.values())
    by = L.by_target(labels, unit="take")
    lab = by["mv:20260101-120000"][0]
    assert (lab["tier"], lab["text"], lab["convention"], lab["provenance"]["kind"]) == ("label", "你好世界", "user", "user")
    assert lab["meta"] == {"correct": [{"from": "你号", "to": "你好"}], "label_source": "tui",
                           "labeled_at": "2026-01-02T10:00:00+00:00"}
    assert lab["review"] == {"reviewed": False, "agreement": None}
    rev = by["mv:20260102-120000"][0]
    assert rev["provenance"] == {"kind": "annotator", "source": "doubao raw + sent text", "notes": "one name",
                                 "batch": "b2"}
    assert rev["review"] == {"reviewed": True, "agreement": 0.93, "resolved": "reviewer's reading"}
    assert rev["uncertain"] == [{"span": "部署"}] and rev["tier"] == "reviewed"
    # the take keeps its reference as the view, pointing at its label row
    assert takes["mv:20260102-120000"]["reference"] == {**V1[1]["reference"], "label": rev["id"]}
    # a source's recorded label is an engine row; megavoice's recorded output stays an output only
    eng = {x["target"]: x for x in labels.values() if x["tier"] == "engine"}
    assert set(eng) == {"sp:6f1c-uuid", "dir:standup"}
    assert eng["sp:6f1c-uuid"]["provenance"] == {"kind": "engine", "engine": "spokenly", "model": "soniox-v3",
                                                 "source": "spokenly recorded"}
    assert [x["tier"] for x in by["dir:standup"]] == [None, "engine"]
    assert takes["mv:20260101-120000"]["outputs"] == V1[0]["outputs"]

    assert M.migrate(root, at=AT) == {"already": True, "imports": []}


def test_dataset_json_is_written_last_and_a_cut_migration_resumes(tmp_path, monkeypatch):
    root = v1_store(tmp_path / "data")
    order = []
    real_store, real_ds = R.write_store, D.write
    monkeypatch.setattr(R, "write_store", lambda r, name, rows: (order.append(name), real_store(r, name, rows)))

    def cut(r, d):
        order.append("dataset.json")
        raise OSError("disk gone")
    monkeypatch.setattr(D, "write", cut)
    with pytest.raises(OSError):
        M.migrate(root, at=AT)
    assert order == ["takes.jsonl", "segments.jsonl", "labels.jsonl", "decisions.jsonl", "dataset.json"]
    assert D.state(root) == "partial"
    with pytest.raises(R.RecordError, match="migration incomplete: rerun `mega-asr-loop migrate`"):
        R.load(root)

    monkeypatch.setattr(D, "write", real_ds)
    s = M.migrate(root, at="2026-03-02T09:00:00+00:00")  # resumes from the first backup, makes no second one
    assert s["backup"] == "backup/2026-03-01" and [p.name for p in (root / "backup").iterdir()] == ["2026-03-01"]
    assert len(R.load(root)) == 4 and len(R.load_labels(root)) == 5


def test_an_unmapped_field_refuses_before_anything_is_written(tmp_path):
    rows = [V1[0], {**V1[1], "reference": {**V1[1]["reference"], "confidence": 0.4}}]
    root = v1_store(tmp_path / "data", rows)
    before = (root / "takes.jsonl").read_bytes()
    with pytest.raises(M.MigrateError, match=re.escape("mv:20260102-120000: reference.confidence")):
        M.migrate(root, at=AT)
    assert sorted(p.name for p in root.iterdir()) == ["takes.jsonl"]
    assert (root / "takes.jsonl").read_bytes() == before


def test_a_v1_store_refuses_every_other_verb(tmp_path, capsys):
    root = v1_store(tmp_path / "data")
    with pytest.raises(R.RecordError, match="a schema-1 store; run `mega-asr-loop migrate` first"):
        R.load(root)
    with pytest.raises(R.RecordError, match="schema-1"):
        R.merge(root, [{"id": "mv:20260103-120000"}])
    cfg = str(cfg_file(tmp_path, root))
    for argv in (["score"], ["select"], ["labels", "resolve"]):
        with pytest.raises(SystemExit) as e:
            cli.main(["--config", cfg, *argv])
        assert "run `mega-asr-loop migrate` first" in str(e.value)
    assert cli.main(["--config", cfg, "migrate"]) == 0
    assert "1 reference(s) without a tier" in capsys.readouterr().out
    assert cli.main(["--config", cfg, "labels", "resolve"]) == 0


@pytest.mark.parametrize("line, msg", [
    ({"id": "mv:1", "v": 2, "qualty": {}}, "unknown field(s) qualty"),
    ({"id": "mv:1"}, "no v (a schema-1 row"),
    ({"id": "mv:1", "v": 3}, "v must be 2"),
    ({"id": "xx:1", "v": 2}, "take id must be"),
])
def test_a_v2_store_refuses_an_unknown_field_or_version(tmp_path, line, msg):
    R.merge(tmp_path, [])
    R.path(tmp_path).write_text(json.dumps(line) + "\n")
    with pytest.raises(R.RecordError, match=re.escape(msg)):
        R.load(tmp_path)


def test_a_registered_kind_admits_its_ids(monkeypatch):
    assert R.take_id_ok("sw:1733000000")
    assert not R.take_id_ok("xx:1733000000")
    monkeypatch.setitem(R.ID_KINDS, "another", "xx")
    assert R.take_id_ok("xx:1733000000")


def lab(target, text, tier, **kw):
    return L.label("take", target, text, tier, **kw)


def test_labels_are_idempotent_by_id(tmp_path):
    a = lab("mv:1", "你好", "reviewed", provenance={"kind": "annotator", "batch": "b1"}, at=AT)
    assert R.append_labels(tmp_path, [a]) == {"added": 1, "updated": 0, "total": 1}
    before = R.path(tmp_path, R.LABELS).read_bytes()
    again = lab("mv:1", "你好", "reviewed", provenance={"kind": "annotator", "batch": "b1"})  # a later rerun
    assert again["id"] == a["id"]
    assert R.append_labels(tmp_path, [again]) == {"added": 0, "updated": 0, "total": 1}
    assert R.path(tmp_path, R.LABELS).read_bytes() == before
    changed = lab("mv:1", "你好吗", "reviewed", provenance={"kind": "annotator", "batch": "b1"})
    assert changed["id"] != a["id"]  # changed content is a new row
    with pytest.raises(R.RecordError, match="append-only; stored with other text"):
        R.append_labels(tmp_path, [{**changed, "id": a["id"]}])
    assert R.append_labels(tmp_path, [{**a, "votes": {"whisper": "10"}}])["updated"] == 1
    assert R.append_labels(tmp_path, [{**a, "votes": {"qwen": "11"}}])["updated"] == 1
    assert R.load_labels(tmp_path)[a["id"]]["votes"] == {"whisper": "10", "qwen": "11"}
    d = L.label("take", "mv:1", "你好。", "reviewed", pass_="corrections", params={"table": "sha-1"}, parent=a)
    assert R.append_labels(tmp_path, [d, d])["added"] == 1  # a rerun of the pass with the same inputs
    assert d["id"] == f"mv:1:corrections:{L.digest({'table': 'sha-1'})}:{L.digest(a['id'])}"
    with pytest.raises(R.RecordError, match="derived from unknown label"):
        R.append_labels(tmp_path, [L.label("take", "mv:1", "x", "engine", pass_="relabel", parent="mv:1:nope")])
    dec = {"id": "mv:1:clean:p1:d1", "unit": "take", "target": "mv:1", "kind": "drop", "pass": "clean",
           "why": "empty", "at": AT}
    assert R.append_decisions(tmp_path, [dec])["added"] == 1
    assert R.append_decisions(tmp_path, [{**dec, "at": "later"}]) == {"added": 0, "updated": 0, "total": 1}


def test_resolve_walks_the_pass_list_and_never_steps_below_the_floor():
    root = lab("mv:1", "Zephyr 布署", "reviewed", at="2026-01-01T00:00:00+00:00")
    weak = lab("mv:1", "Zephyr 部署 edit", "edit", at="2026-02-01T00:00:00+00:00")  # newer, weaker
    c1 = L.label("take", "mv:1", "Zephyr 部署", "reviewed", pass_="corrections", params={"t": 1}, parent=root,
                 at="2026-01-02T00:00:00+00:00")
    c2 = L.label("take", "mv:1", "Zephyr 部署好了", "reviewed", pass_="repair", params={"t": 2}, parent=c1,
                 at="2026-01-03T00:00:00+00:00")
    rl = L.label("take", "mv:1", "zephyr bushu", "engine", pass_="relabel", params={"f": "x"}, parent=root,
                 at="2026-01-04T00:00:00+00:00")
    rows = [root, weak, c1, c2, rl]
    assert L.resolve(rows) is root  # no pass list: the plain strongest label
    assert L.resolve(rows, passes=["corrections"]) is c1
    assert L.resolve(rows, passes=["corrections", "repair"]) is c2
    assert L.resolve(rows, passes=["repair"]) is root  # repair hangs under corrections, not named
    assert L.resolve(rows, passes=["relabel"]) is root  # the relabel is engine text, below the floor
    assert L.resolve(rows, passes=["relabel", "corrections"]) is c1
    assert L.resolve(rows, floor="engine", passes=["relabel"]) is rl  # an export that names the engine tier
    assert L.resolve(rows, floor="label") is None


def test_the_reference_view_never_comes_from_an_engine_row(tmp_path):
    R.merge(tmp_path, [{"id": "sp:a"}, {"id": "sp:b"}])
    eng_a = lab("sp:a", "hello world", "engine", provenance={"kind": "engine", "engine": "spokenly"},
                at="2026-03-01T00:00:00+00:00")
    edit_b = lab("sp:b", "hello there", "edit", at="2026-01-01T00:00:00+00:00")
    eng_b = lab("sp:b", "hello the air", "engine", at="2026-03-01T00:00:00+00:00")
    R.append_labels(tmp_path, [eng_a, edit_b, eng_b])
    s = L.resolve_references(tmp_path)
    assert (s["resolved"], s["written"]) == (1, 1)
    takes = R.load(tmp_path)
    assert "reference" not in takes["sp:a"]
    assert takes["sp:b"]["reference"] == {"text": "hello there", "uncertain": [], "tier": "edit", "convention": None,
                                          "batch": None, "reviewed": False, "agreement": None, "label": edit_b["id"]}
    assert L.resolve_references(tmp_path)["written"] == 0
    with pytest.raises(R.RecordError, match="never holds an engine-tier label"):
        R.merge(tmp_path, [{"id": "sp:a", "reference": {"text": "hello world", "tier": "engine"}}])


def seg(take, n, a, b, category, rule="r1", sha="abcdef0123"):
    return {"id": R.segment_id(take, rule, sha, n), "take": take, "n": n, "start_s": a, "end_s": b,
            "dur_s": round(b - a, 3), "category": category, "origin": {"start": "take", "end": "pause"},
            "cut": {"rule": rule, "constants": {}, "chunker_version": "c1"}, "wav": None, "sha256": None}


def test_segments_are_immutable_and_a_new_rule_supersedes(tmp_path):
    old = [seg("mv:1", 1, 0.0, 30.0, "chunk-forced"), seg("mv:1", 2, 30.0, 41.0, "tail")]
    assert R.merge_segments(tmp_path, old) == {"added": 2, "superseded": 0, "total": 2}
    assert R.merge_segments(tmp_path, old)["added"] == 0
    with pytest.raises(R.RecordError, match="immutable under its rule; end_s differ"):
        R.merge_segments(tmp_path, [{**old[0], "end_s": 29.0}])
    new = [seg("mv:1", 1, 0.0, 12.0, "chunk-pause", rule="r2"), seg("mv:1", 2, 12.0, 41.0, "tail", rule="r2")]
    assert R.merge_segments(tmp_path, new) == {"added": 2, "superseded": 2, "total": 4}
    got = R.load_segments(tmp_path)
    assert [s["superseded"] for s in got.values()] == [True, True, False, False]
    with pytest.raises(R.RecordError, match="segment id must be"):
        R.merge_segments(tmp_path, [{**new[0], "id": "mv:1#r2#abcdef01#9"}])


def recipe(tmp_path, cut_b_end=12.0):
    """A fabricated recipe dir run without the loop: clip A whole, clip B cut in two chunks."""
    d = tmp_path / "recipe" / "data"
    (d / "seg" / "clip-b").mkdir(parents=True)
    (d / "seg" / "clip-b" / "cuts.tsv").write_text(
        "chunk\tstart_s\tend_s\tlen_s\treason\n"
        f"chunk-001.wav\t0.00\t{cut_b_end:.2f}\t{cut_b_end:.2f}\tpause 1900 ms\n"
        f"chunk-002.wav\t{cut_b_end:.2f}\t40.00\t{40 - cut_b_end:.2f}\tend\n")
    segs = [
        {"id": "clip-a", "clip": "clip-a", "source": "spokenly", "date": "2026-04-04",
         "wav": str(d / "seg" / "clip-a.wav"), "dur_s": 8.0, "text": "hello world", "cut": False},
        {"id": "clip-b-001", "clip": "clip-b", "source": "spokenly", "date": "2026-04-04",
         "wav": str(d / "seg" / "clip-b" / "chunk-001.wav"), "dur_s": 12.0, "text": "第一段", "cut": True},
        {"id": "clip-b-002", "clip": "clip-b", "source": "spokenly", "date": "2026-04-04",
         "wav": str(d / "seg" / "clip-b" / "chunk-002.wav"), "dur_s": 28.0, "text": "第二段", "cut": True},
        {"id": "clip-z", "clip": "clip-z", "source": "spokenly", "date": "2026-04-05",
         "wav": str(d / "seg" / "clip-z.wav"), "dur_s": 3.0, "text": "gone", "cut": False},
    ]
    (d / "segments.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in segs))
    msg = lambda t: {"messages": [{"role": "user", "content": "语音转写："}, {"role": "assistant", "content": t}]}
    (d / "train.jsonl").write_text(json.dumps({"key": "clip-a", **msg("Hello world.")}) + "\n"
                                   + json.dumps({"key": "clip-a#r1", **msg("Hello world.")}) + "\n"
                                   + json.dumps({"key": "clip-b-001", **msg("第一段。")}, ensure_ascii=False) + "\n")
    (d / "valid.jsonl").write_text("")
    (d / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [
        {"id": "clip-a", "decision": "train:plain:relabel", "relabel": {"label": "hello world"}},
        {"id": "clip-b-001", "decision": "train:plain"},
        {"id": "clip-b-002", "decision": "mismatch"},
        {"id": "clip-z", "decision": "empty"}]))
    (d / "clean-report.json").write_text(json.dumps({"inputs": {"relabel": None, "max_mismatch": 0.3}}))
    return d


def test_import_recipe_maps_clips_and_is_idempotent(tmp_path):
    root = v1_store(tmp_path / "data", [
        {"id": "sp:clip-a", "source": {"kind": "spokenly"}, "outputs": [
            {"engine": "spokenly", "model": "soniox", "kind": "recorded", "path": None, "config_sha": None,
             "text": "hello world"}]},
        {"id": "sp:clip-b", "source": {"kind": "spokenly"}, "outputs": [
            {"engine": "spokenly", "model": "soniox", "kind": "recorded", "path": None, "config_sha": None,
             "text": "第一段，第二段"}]}])
    M.migrate(root, at=AT)
    live = [seg("sp:clip-b", 1, 0.0, 12.03, "chunk-pause"), seg("sp:clip-b", 2, 12.03, 40.0, "tail")]
    R.merge_segments(root, [seg("sp:clip-b", 1, 0.0, 30.0, "chunk-forced", rule="r0")])
    R.merge_segments(root, live)  # supersedes the r0 cut
    d = recipe(tmp_path)

    s = M.migrate(root, import_dirs=[d], at=AT)["imports"][0]
    assert (s["mapping"], s["labels_added"], s["decisions_added"], s["relabelled"]) == ("source", 2, 3, 1)
    assert s["unmapped"] == ["clip-z: no take for its clip"]
    labels = R.load_labels(root)
    parent = {x["target"]: x for x in labels.values() if not x["derived_from"]}
    got = {x["target"]: x for x in labels.values() if x["pass"] == "clean"}
    a, b1 = got["sp:clip-a"], got[live[0]["id"]]
    assert (a["unit"], a["text"], a["tier"], a["derived_from"]) == ("take", "Hello world.", "engine",
                                                                    [parent["sp:clip-a"]["id"]])
    assert (b1["unit"], b1["text"], b1["derived_from"], b1["params"]["slice"]) == (
        "segment", "第一段。", [parent["sp:clip-b"]["id"]], "hyp-align")
    decs = {x["target"]: x for x in R.load_decisions(root).values()}
    assert decs[live[1]["id"]]["kind"] == "drop" and decs[live[1]["id"]]["why"] == "mismatch"
    assert decs["sp:clip-a"]["kind"] == "keep"
    before = [R.path(root, n).read_bytes() for n in (R.LABELS, R.DECISIONS)]
    again = M.import_recipe(root, d)
    assert (again["labels_added"], again["decisions_added"]) == (0, 0)
    assert [R.path(root, n).read_bytes() for n in (R.LABELS, R.DECISIONS)] == before

    shifted = recipe(tmp_path / "other", cut_b_end=12.5)  # cut 0.47 s off every store segment
    s = M.import_recipe(root, shifted)
    assert sorted(s["unmapped"]) == ["clip-b-001: its cut times match no store segment",
                                     "clip-b-002: its cut times match no store segment",
                                     "clip-z: no take for its clip"]
