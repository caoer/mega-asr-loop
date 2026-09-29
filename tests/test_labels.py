"""Labels from sources, engines and the recipe (docs/dataset.md): every writer's provenance, `labels ingest-recipe`,
and an export that reconciles with the rows it names. Fabricated data only."""
import hashlib
import json
from pathlib import Path

from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import export as X
from mega_asr_loop import labels as L
from mega_asr_loop import migrate as M
from mega_asr_loop import record as R
from mega_asr_loop import sources
from mega_asr_loop.calibrate import review, round_dir, sample
from mega_asr_loop.calibrate import refs as calib_refs
from mega_asr_loop.score import best_guess
from mega_asr_loop.sources import superwhisper
from test_calibrate import profile as calib_profile, small_store, write
from test_sources import data, profile as source_profile, tz  # noqa: F401 (fixtures)

AT = "2026-04-04T12:00:00+00:00"
# what a label row's provenance names, per kind of writer
FULL = {"user": {"kind", "source"}, "engine": {"kind", "engine", "source"},
        "annotator": {"kind", "round", "batch", "source"}, "derived": {"kind", "source"}}


def full(lab):
    prov = lab["provenance"]
    missing = FULL[prov["kind"]] - {k for k, v in prov.items() if v not in (None, "")}
    if prov["kind"] == "derived" and not (lab["pass"] and lab["params"] and lab["derived_from"]):
        missing.add("pass, params and derived_from")
    return sorted(missing)


def test_every_writer_produces_a_full_provenance(tmp_path, data):  # noqa: F811
    # sources: a user's label and pre-send edit, Spokenly's recorded text, a folder's .txt, as and not as truth
    cfg = source_profile(tmp_path, data)
    root = Path(cfg["profile"]["data"])
    sources.ingest(cfg, labels_are_truth=True)
    takes, labels = R.load(root), R.load_labels(root)
    by = L.by_target(labels, unit="take")
    tiers = {t: sorted(x["tier"] for x in rows) for t, rows in by.items()}
    assert tiers["mv:20260301-093000"] == ["label"] and tiers["mv:20260302-101500"] == ["edit"]
    assert tiers["dir:20260303-standup"] == ["label"]  # the .txt read as truth is the label, not a second row
    assert all(t == ["engine"] for i, t in tiers.items() if i.startswith("sp:"))
    # the take's reference is the view of its label row, never written by the source
    refs = {i: t["reference"] for i, t in takes.items() if t.get("reference")}
    assert set(refs) == {"mv:20260301-093000", "mv:20260302-101500", "dir:20260303-standup",
                         "dir:20260304-093000 notes"}
    assert all(labels[r["label"]]["text"] == r["text"] and labels[r["label"]]["target"] == i for i, r in refs.items())
    assert labels[refs["mv:20260301-093000"]["label"]]["provenance"] == {"kind": "user", "source": "megavoice label"}
    assert labels[refs["mv:20260301-093000"]["label"]]["meta"]["label_source"]
    sources.ingest(cfg, labels_are_truth=True)
    assert R.load_labels(root) == labels  # a rerun adds nothing

    (tmp_path / "b").mkdir()
    other = source_profile(tmp_path / "b", data)
    sources.ingest(other, labels_are_truth=False)
    folder = [x for x in R.load_labels(other["profile"]["data"]).values() if x["target"].startswith("dir:")]
    assert len(folder) == 2 and {(x["tier"], x["provenance"]["kind"]) for x in folder} == {("engine", "user")}
    assert "reference" not in R.load(other["profile"]["data"])["dir:20260303-standup"]
    written = list(labels.values()) + folder + superwhisper.labels([{
        "id": "sw:1735689600", "source": {"recorded_at": AT},
        "outputs": [{"engine": "superwhisper", "model": "Ultra", "text": "ship it"}]}])

    # an output a run names as its training label
    R.merge(root, [{"id": i, "split": {"tag": "dev", "rule": "t"}} for i in takes])
    s = X.export(cfg, "folder", label="spokenly", valid=0.0, out=tmp_path / "e")
    named = [R.load_labels(root)[i] for i in s["labels"]]
    assert named and all(x["tier"] == "engine" and x["provenance"]["engine"] == "spokenly" for x in named)
    written += named

    # an annotator's round
    cal = tmp_path / "cal"
    small_store(cal)
    ccfg = C.load(calib_profile(tmp_path, cal))
    got = sample.run(cal, R.load(cal).values(), ccfg["calibrate"], "r1")[0]
    rd = round_dir(cal, "r1")
    for b in {x["batch"] for x in got}:
        write(rd / "refs" / f"{b}.jsonl", [{"id": x["id"], "reference": "把 Zephyr 的 build 再跑一遍", "source": "agree"}
                                         for x in got if x["batch"] == b])
    write(rd / "review" / "reviewer.jsonl", [{"id": x["id"], "reference": "把 Zephyr 的 build 再跑一遍"}
                                             for x in got if x["review"]])
    review.run(cal, "r1")
    assert calib_refs.collect(cal, "r1")["references"] == 5
    reviewed = [x for x in R.load_labels(cal).values() if x["tier"] == "reviewed"]
    assert len(reviewed) == 5 and all(x["provenance"]["round"] == "r1" for x in reviewed)
    assert all(R.load(cal)[x["target"]]["reference"]["label"] == x["id"] for x in reviewed)
    written += reviewed

    # a recipe's texts, derived
    written += [x for x in ingested(tmp_path)[1].values() if x["pass"] == "clean"]
    assert {x["provenance"]["kind"] for x in written} == set(FULL)
    assert {x["id"]: full(x) for x in written if full(x)} == {}


def seg(take, n, a, b, category, sha, rule="r1"):
    return {"id": R.segment_id(take, rule, sha, n), "take": take, "n": n, "start_s": a, "end_s": b,
            "dur_s": round(b - a, 3), "category": category,
            "origin": {"start": "whole" if category == "whole" else "start", "end": category.split("-")[-1]},
            "cut": {"rule": rule, "constants": {}, "chunker_version": "c1"}, "wav": f"/seg/{take}-{n}.wav",
            "sha256": None}


def sha(take):
    return hashlib.sha256(take.encode()).hexdigest()


def store(tmp_path, rows):
    """A schema-2 store of dev takes (audio sha per id) with root labels and segments."""
    root = tmp_path / "data"
    root.mkdir(parents=True, exist_ok=True)
    R.merge(root, [{"id": t, "source": {"kind": "spokenly", "wav": f"/audio/{t[3:]}.wav", "day": "2026-04-04"},
                    "audio": {"dur_s": 40.0, "sha256": sha(t)}, "split": {"tag": "dev", "rule": "t"}}
                   for t in rows])
    labs, segs = {}, []
    for t, (labels, cuts) in rows.items():
        for text, tier in labels:
            lab = L.label("take", t, text, tier, convention="user" if tier == "label" else f"{tier}/v1",
                          provenance={"kind": "engine" if tier == "engine" else "user", "engine": "e",
                                      "source": "fixture"}, at=AT)
            labs[(t, tier)] = lab
        segs += [seg(t, n, a, b, c, sha(t)) for n, (a, b, c) in enumerate(cuts, 1)]
    R.append_labels(root, list(labs.values()))
    R.merge_segments(root, segs)
    return root, labs, {s["id"]: s for s in segs}


def recipe_dir(tmp_path, labs, segs):
    """What prepare.py and clean.py leave when the loop's bundle hands prepare the store's segments."""
    d = tmp_path / "bundle" / "data"
    d.mkdir(parents=True)
    a, b1, b2 = (next(i for i in segs if i.startswith(t) and i.endswith(f"#{n}")) for t, n in
                 (("sp:a", 1), ("sp:b", 1), ("sp:b", 2)))
    row = lambda i, clip, sid, text, lab, how: {  # noqa: E731
        "id": i, "clip": clip, "source": "spokenly", "date": "2026-04-04", "wav": str(d / "seg" / f"{i}.wav"),
        "dur_s": segs[sid]["dur_s"], "text": text, "cut": clip == "b", "segment": sid,
        "category": segs[sid]["category"], "label": lab["id"], "slice": how}
    rows = [row("a", "a", a, "hello world", labs[("sp:a", "label")], "whole"),
            row("b-001", "b", b1, "第一段", labs[("sp:b", "engine")], "hyp-align"),
            row("b-002", "b", b2, "第二段", labs[("sp:b", "engine")], "hyp-align")]
    (d / "segments.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    msg = lambda t: {"messages": [{"role": "user", "content": "语音转写："}, {"role": "assistant", "content": t}]}  # noqa
    (d / "train.jsonl").write_text(json.dumps({"key": "a", **msg("Hello, world.")}) + "\n"
                                   + json.dumps({"key": "b-001", **msg("第一段。")}, ensure_ascii=False) + "\n")
    (d / "valid.jsonl").write_text("")
    (d / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [
        {"id": "a", "decision": "train:plain:relabel", "relabel": {"label": "hello world"}},
        {"id": "b-001", "decision": "train:plain"}, {"id": "b-002", "decision": "mismatch"}]))
    (d / "clean-report.json").write_text(json.dumps({"inputs": {"relabel": None}}))
    return d


def ingested(tmp_path):
    root, labs, segs = store(tmp_path / "ing", {
        "sp:a": ([("hello world", "label")], [(0.1, 7.9, "whole")]),
        "sp:b": ([("第一段第二段", "engine")], [(0.0, 12.0, "chunk-pause"), (12.0, 40.0, "tail")])})
    M.import_recipe(root, recipe_dir(tmp_path / "ing", labs, segs), at=AT)
    return root, R.load_labels(root)


def test_ingest_recipe_keys_rows_by_store_segment_and_leaves_originals_untouched(tmp_path, capsys):
    root, labs, segs = store(tmp_path, {
        "sp:a": ([("hello world", "label")], [(0.1, 7.9, "whole")]),
        "sp:b": ([("第一段第二段", "engine")], [(0.0, 12.0, "chunk-pause"), (12.0, 40.0, "tail")])})
    d = recipe_dir(tmp_path, labs, segs)
    files = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    roots = R.load_labels(root)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"[profile]\ndata = '{root}'\n")

    assert cli.main(["--config", str(cfg), "labels", "ingest-recipe", str(d)]) == 0
    assert "3 segment(s) by source; 2 label(s) and 3 decision(s) added, 1 relabelled" in capsys.readouterr().out
    labels, decisions = R.load_labels(root), R.load_decisions(root)
    derived = {x["target"]: x for x in labels.values() if x["pass"] == "clean"}
    # every row lands on the store segment prepare named: the take's cut of its current audio (audio_rev = sha)
    assert set(derived) == {i for i in segs if i.endswith("#1")}
    assert all(t.split("#")[2] == sha(t.split("#")[0])[:8] for t in derived)
    a = derived[next(i for i in segs if i.startswith("sp:a"))]
    b1 = derived[next(i for i in segs if i.startswith("sp:b") and i.endswith("#1"))]
    assert (a["unit"], a["text"], a["tier"], a["convention"], a["derived_from"], a["params"]["slice"]) == (
        "segment", "Hello, world.", "engine", "recipe-relabel", [labs[("sp:a", "label")]["id"]], "whole")
    assert (b1["text"], b1["tier"], b1["derived_from"], b1["params"]["slice"]) == (
        "第一段。", "engine", [labs[("sp:b", "engine")]["id"]], "hyp-align")
    assert a["params"]["files"]["segments.jsonl"] == L.file_sha(d / "segments.jsonl")
    assert {(x["target"].rsplit("#", 1)[1], x["kind"], x["why"]) for x in decisions.values()
            if x["target"].startswith("sp:b")} == {("1", "keep", "train:plain"), ("2", "drop", "mismatch")}
    # the originals: the stored labels unchanged, the recipe dir byte for byte
    assert {i: labels[i] for i in roots} == roots
    assert {p: p.read_bytes() for p in d.rglob("*") if p.is_file()} == files
    # a derived row never becomes the reference view (a relabel is engine text); a rerun is a no-op
    assert L.resolve(L.by_target(labels)["sp:a"])["id"] == labs[("sp:a", "label")]["id"]
    before = [R.path(root, n).read_bytes() for n in (R.LABELS, R.DECISIONS)]
    again = M.import_recipe(root, d)
    assert (again["labels_added"], again["decisions_added"], again["unmapped"]) == (0, 0, [])
    assert [R.path(root, n).read_bytes() for n in (R.LABELS, R.DECISIONS)] == before

    # a take whose audio changed is cut anew: the recipe's rows never reach its new segments
    R.merge(root, [{"id": "sp:b", "audio": {"dur_s": 40.0, "sha256": sha("sp:b2")}}])
    R.merge_segments(root, [seg("sp:b", 1, 0.0, 40.0, "whole", sha("sp:b2"))])
    s = M.import_recipe(root, d)
    assert sorted(s["unmapped"]) == [f"b-00{n}: its segment {i} is not a live segment of sp:b"
                                     for n, i in ((1, R.segment_id("sp:b", "r1", sha("sp:b"), 1)),
                                                  (2, R.segment_id("sp:b", "r1", sha("sp:b"), 2)))]


def test_export_json_reconciles_with_the_rows(tmp_path):
    whole, pause = [(0.1, 7.9, "whole")], [(0.0, 12.0, "chunk-pause"), (12.0, 40.0, "tail")]
    root, labs, segs = store(tmp_path, {
        "sp:t1": ([("第一条 [?Nimbus|Nimbos]", "label")], whole),
        "sp:t2": ([("第二条引擎", "engine")], pause),
        "sp:t3": ([("第三条", "reviewed")], pause),
        "sp:t4": ([("第四条", "reviewed")], whole),
        "sp:t5": ([("第五条", "engine")], whole),
        "sp:t6": ([("第六条", "engine")], [])})
    sid = lambda t, n: R.segment_id(t, "r1", sha(t), n)  # noqa: E731
    clean = lambda t, n, text, parent: L.label("segment", sid(t, n), text, "engine", convention="recipe-relabel",  # noqa
                                               provenance={"kind": "derived", "source": "fixture"}, pass_="clean",
                                               params={"f": 1}, parent=parent, at=AT)
    R.append_labels(root, [clean("sp:t2", 1, "第二条", labs[("sp:t2", "engine")]),
                           clean("sp:t3", 1, "第三", labs[("sp:t3", "reviewed")]),
                           clean("sp:t5", 1, "第五条 relabelled", labs[("sp:t5", "engine")]),
                           clean("sp:t1", 1, "a relabel through another pass", labs[("sp:t1", "label")]) | {
                               "id": f"{sid('sp:t1', 1)}:other:x:y", "pass": "other"}])
    dec = lambda target, unit: {"id": f"{target}:clean:p:d", "unit": unit, "target": target, "kind": "drop",  # noqa
                                "pass": "clean", "params": {}, "why": "mismatch", "at": AT}
    R.append_decisions(root, [dec(sid("sp:t2", 2), "segment"), dec("sp:t4", "take")])
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"[profile]\ndata = '{root}'\n")
    cfg = C.load(cfg)

    s = X.export(cfg, "folder", tier="engine", passes=["clean"], valid=0.0, out=tmp_path / "f")
    rows = {r["id"]: r for r in (json.loads(x) for x in (tmp_path / "f" / "labels.jsonl").read_text().splitlines())}
    labels, decisions = R.load_labels(root), R.load_decisions(root)
    assert sorted(rows) == ["sp:t1", "sp:t2", "sp:t3", "sp:t5", "sp:t6"] and s["skipped"] == {"dropped by clean": 1}
    # every id export.json names is a stored row, and exactly the rows the export's files came from
    named = [r["label"] for r in rows.values()] + [g["label"] for r in rows.values() for g in r["segments"]
                                                    if g.get("label")]
    assert sorted(s["labels"]) == sorted(named) and all(i in labels for i in s["labels"])
    assert sorted(s["decisions"]) == sorted([f"{sid('sp:t2', 2)}:clean:p:d", "sp:t4:clean:p:d"])
    assert all(i in decisions for i in s["decisions"])
    for r in rows.values():
        lab, txt = labels[r["label"]], (tmp_path / "f" / "train" / f"{r['name']}.txt").read_text().strip()
        assert r["id"] == lab["target"] and r["convention"] == lab["convention"]
        own = [g["text"] for g in r["segments"] if g.get("text")]
        assert txt == (own[0] if r["segments"] and r["segments"][0]["category"] == "whole" and own
                       else best_guess(lab["text"]).strip())
        for g in r["segments"]:
            assert g["id"] in segs and (not g.get("label") or labels[g["label"]]["text"] == g["text"])
    assert (tmp_path / "f" / "train" / f"{rows['sp:t1']['name']}.txt").read_text() == "第一条 Nimbus\n"
    assert [g.get("text") for g in rows["sp:t1"]["segments"]] == [None]  # another pass's relabel does not apply
    assert [g.get("text") for g in rows["sp:t2"]["segments"]] == ["第二条"]  # its dropped chunk left out
    assert [g.get("text") for g in rows["sp:t3"]["segments"]] == ["第三"]  # its unlabelled chunk left out
    assert (tmp_path / "f" / "train" / f"{rows['sp:t5']['name']}.txt").read_text() == "第五条 relabelled\n"
    assert rows["sp:t6"]["segments"] == []
    assert s["segments"] == {"whole": 2, "chunk-pause": 2} and s["segments_left_out"] == {
        "tail: dropped": 1, "tail: no label at engine": 1}
    assert sum(s["conventions"].values()) == s["train"] + s["valid_takes"] == len(rows)

    # without the pass: the plain labels, every segment, no decision applied; a stronger floor leaves engine text out
    s = X.export(cfg, "manifest", tier="engine", valid=0.0, out=tmp_path / "m")
    got = {r["id"]: r for r in (json.loads(x) for x in (tmp_path / "m" / "train.jsonl").read_text().splitlines())}
    assert len(got) == 6 and s["decisions"] == [] and sorted(s["labels"]) == sorted(r["label"] for r in got.values())
    assert got["sp:t5"]["ref"] == "第五条" and s["segments_left_out"] == {}
    s = X.export(cfg, "manifest", tier="reviewed", valid=0.0, out=tmp_path / "r")
    assert s["skipped"] == {"reference below reviewed": 3} and s["train"] == 3
