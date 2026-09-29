import json
import sys
from pathlib import Path

import pytest

from make_asrbench_parity import read as parity_pairs
from mega_asr_loop import cli, config, errors as E, record, score

TERMS = "Zephyr\tthe build service\nQuillbase\tthe search index\n"


def out(engine, text, raw=None):
    return {"engine": engine, "model": None, "kind": "recorded", "path": None, "config_sha": None, "text": text,
            "text_raw": raw if raw is not None else text}


TAKES = [  # (reference, doubao, funasr)
    ("呃，我们把 Zephyr 的 build 再跑一遍。", "我们把 Zephyr 的 build 再跑一遍。", "我们把西风的 build 再跑一遍"),
    ("这个 Quillbase 的索引[?建得|建的]挺快的。", "这个 Quillbase 的索引建的挺快的。", "这个 quill base 的索引见得挺快"),
    ("So, uh, can we ship the Lumen dashboard today?", "So can we ship the Lumen dashboard today?",
     "so can we ship the lumen dash board to day"),
    ("然后你再看一下那个 log，就是那个 error。", "然后你再看一下 log，就是那个 error。", "然后你再看一下那个 log 就是那个 error"),
    ("把 Lumen 的 3 个 worker 都重启一下。", "把 Lumen 的三个 worker 都重启一下。", "把 lumen 的 3 个 walker 都重启一下"),
]


def store(tmp_path):
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    rows = []
    for i, (ref, d, f) in enumerate(TAKES, 1):
        rows.append({"id": f"mv:20260302-10000{i}", "split": {"tag": "dev" if i < 5 else "heldout"},
                     "lang": {"tag": "mixed"}, "reference": {"text": ref, "tier": "reviewed", "uncertain": []},
                     "outputs": [out("doubao", d), out("funasr", f, raw=f + "呃")]})
    rows.append({"id": "mv:20260302-100009", "split": {"tag": "dev"}, "lang": {"tag": "zh"},
                 "reference": {"text": "今天开会", "tier": "consensus"}, "outputs": [out("funasr", "今天开")]})
    record.merge(data, rows)
    return data


def profile(tmp_path, data, command=""):
    (tmp_path / "vocabulary.tsv").write_text(TERMS)
    (tmp_path / "corrections.tsv").write_text("# wrong\tright\nquill base\tQuillbase\n")
    p = tmp_path / "config.toml"
    p.write_text(f'[profile]\ndata = "{data}"\n[vocabulary]\nterms = "{tmp_path}/vocabulary.tsv"\n'
                 f'corrections = "{tmp_path}/corrections.tsv"\n'
                 f'[annotator]\ncommand = {json.dumps(command) if command else chr(34) * 2}\n')
    return p


def test_spans_hold_every_scored_error_once():
    _, pairs = parity_pairs()
    assert len(pairs) >= 50
    for p in pairs:
        for mode in ("normalized", "verbatim"):
            c = score.score(p["ref"], p["hyp"], mode)
            sp = E.spans(c.ops)
            assert sum(s["n_ops"] for s in sp) == c.errors, p["id"]
            assert "".join(s["kinds"] for s in sp) == "".join(k for k, _, _ in c.ops if k != "="), p["id"]


def test_extract_reconciles_with_the_scorer(tmp_path):
    rows = list(record.load(store(tmp_path)).values())
    found, scored = E.extract(rows, "text", "dev")
    cells, _, _ = score.score_store(rows, ("normalized",), "reviewed")
    for label, s in scored.items():
        t = cells[(label, "text", "normalized", "dev", "all")]
        assert (s["errors"], s["ref"], s["takes"]) == (t.errors, t.ref, t.takes)
        assert sum(x["n_ops"] for x in found if x["engine"] == label) == t.errors
    assert [x["n"] for x in found] == list(range(1, len(found) + 1))
    assert {x["id"] for x in found} <= {f"mv:20260302-10000{i}" for i in range(1, 5)}  # dev, tier reviewed only
    assert scored["funasr recorded"]["raw_verbatim"]["filler_ins"] == 4  # the raw output's appended 呃, per take


def test_hints():
    terms = {"zephyr", "quillbase"}
    sp = lambda r, h, before="": {"ref": r, "hyp": h, "before": before}
    assert E.suggest(sp("quillbase", "quill base"), terms) == "term-known"
    assert E.suggest(sp("那个", ""), terms) == "dropped-disfluency"
    assert E.suggest(sp("abc", "a b c"), terms) == "number-format"
    assert E.suggest(sp("建得", "建的"), terms, [("建得", "建的")]) == "ref-uncertain"
    assert E.suggest(sp("", "我们", "所以我们"), terms) == "extra-repeat"


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_collect_reports_the_unclassified_remainder_and_each_class_routes(tmp_path):
    data = store(tmp_path)
    cfg_p = profile(tmp_path, data)
    cfg = config.load(cfg_p)
    got = E.packets(data, list(record.load(data).values()), cfg, "e1")
    assert got == {"doubao-recorded-1": 2, "funasr-recorded-1": 5}
    rd = E.round_dir(data, "e1")
    packet = (rd / "packets" / "funasr-recorded-1.md").read_text()
    assert "Known terms" in packet and "quillbase" in packet and "zephyr" in packet
    assert "auto: term-known" in packet and "uncertain: [?建得|建的]" in packet
    found = [json.loads(line) for line in (rd / "spans.jsonl").read_text().splitlines()]
    classes = list(E.CLASSES)
    labels = [{"n": s["n"], "class": classes[s["n"] % len(classes)], "fix": "" if s["n"] == 1 else "training,hotword"}
              for s in found[:-3]]  # the last three spans stay unlabelled
    write(rd / "labels" / "part-1.jsonl", labels)
    s = E.collect(data, "e1")
    f = s["funasr recorded"]
    assert f["reconciled"] and f["unclassified_spans"] == 3
    assert f["unclassified_edits"] == sum(x["n_ops"] for x in found[-3:])
    assert sum(v["edits"] for v in f["classes"].values()) + f["unclassified_edits"] == f["errors"] == f["edits"]
    for label, v in s.items():
        for c, row in v["classes"].items():
            assert row["routes"] and set(row["routes"]) <= set(E.ROUTES), (label, c)
    first = s["doubao recorded"]["classes"][classes[1]]
    assert first["defaulted"] == 1 and list(first["routes"])[:1] == [E.CLASSES[classes[1]][0]]
    rep = (data / "reports" / "errors.md").read_text()
    assert "**Unclassified: 3 spans" in rep and "| (unclassified) | 3 |" in rep
    assert "reconciled." in rep and "(1 by the class default)" in rep
    assert "## Fillers and punctuation (verbatim, raw output)" in rep
    for c in E.CLASSES:
        assert E.CLASSES[c] and set(E.CLASSES[c]) <= set(E.ROUTES)


@pytest.mark.parametrize("line, msg", [
    ({"n": 1, "class": "typo", "fix": "none"}, "class must be one of"),
    ({"n": 1, "class": "homophone", "fix": "magic"}, "fix route(s) magic"),
    ({"n": 999, "class": "homophone"}, "span 999 is not in this packet"),
    ({"class": "homophone"}, "a label needs a span number n"),
])
def test_bad_labels_refused_with_the_line(tmp_path, line, msg):
    data = store(tmp_path)
    E.packets(data, list(record.load(data).values()), config.load(profile(tmp_path, data)), "e1")
    rd = E.round_dir(data, "e1")
    write(rd / "labels" / "a.jsonl", [{"n": 2, "class": "other"}, line])
    with pytest.raises(E.ErrorsError, match=r"a\.jsonl:2: .*" + msg.replace("(", r"\(").replace(")", r"\)")):
        E.collect(data, "e1")


def test_a_span_labelled_twice_is_refused(tmp_path):
    data = store(tmp_path)
    E.packets(data, list(record.load(data).values()), config.load(profile(tmp_path, data)), "e1")
    rd = E.round_dir(data, "e1")
    write(rd / "labels" / "a.jsonl", [{"n": 2, "class": "other"}, {"n": 2, "class": "other"}])
    with pytest.raises(E.ErrorsError, match=r"a\.jsonl:2: span 2 again \(first at line 1\)"):
        E.collect(data, "e1")
    write(rd / "labels" / "a.jsonl", [{"n": 2, "class": "other"}])
    write(rd / "labels" / "b.jsonl", [{"n": 2, "class": "homophone"}])
    with pytest.raises(E.ErrorsError, match="span 2 labelled in both a.jsonl and b.jsonl"):
        E.collect(data, "e1")


STUB = r'''
import json, re, sys
for m in re.finditer(r"^- (\d+) · .*? · auto: (\S+)", sys.stdin.read(), flags=re.M):
    c = m.group(2).rstrip("?")
    print(json.dumps({"n": int(m.group(1)), "class": c if c != "-" else "other", "fix": "", "note": "stub"}))
'''


def test_annotator_stub_round_trips_through_the_cli(tmp_path, capsys):
    data = store(tmp_path)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    cfg = profile(tmp_path, data, [sys.executable, str(stub)])
    run = lambda *a: cli.main(["--config", str(cfg), "errors", *a])
    assert run("packets") == 0
    assert "errors packets: round e1: 7 span(s) in 2 packet(s)" in capsys.readouterr().out
    assert run("annotate") == 0 and "7 label(s) from 2 packet(s)" in capsys.readouterr().out
    assert run("annotate") == 0 and "every packet already has its labels" in capsys.readouterr().out
    assert run("collect") == 0
    o = capsys.readouterr().out
    assert "funasr recorded: 5 spans, 10 edits, scored 10: reconciled" in o and "reconciled; unclassified 0 span(s)" in o
    with pytest.raises(SystemExit, match="round e1 already has its spans"):
        run("packets")
    with pytest.raises(SystemExit, match="no take in split heldout has a reference of tier label"):
        run("packets", "--round", "e2", "--split", "heldout", "--tier", "label")


def test_a_span_no_voting_family_heard_is_ref_uncertain_unless_the_annotator_says_otherwise(tmp_path):
    from test_backing import FAMS, FIVE, VOTES, ref_label, store as backed_store, take
    from mega_asr_loop import backing
    # a repeat the folded tokens collapse: those normalized tokens carry no mark, the rest keep their folded one
    lab = {**ref_label("mv:20260404-000009", "我们我们把 Zephyr 的 build 再跑吧"), "votes": VOTES}
    voters, marks = E.ref_marks(FAMS, lab, "funasr")
    assert voters == ["seed", "whisper"] and len(marks) == 11 and marks.count("") == 2
    assert "".join(marks) == "bbbbbsbbu"
    # take 2's reference is Seed-written: a FunASR candidate has one voter left, so nothing is marked there
    rows = [take(1, FIVE), take(2, FIVE)]
    cfg = backed_store(tmp_path, rows, [ref_label(rows[0]["id"]), ref_label(rows[1]["id"], family="seed")])
    root = cfg["profile"]["data"]
    backing.run(cfg)
    E.packets(root, list(record.load(root).values()), cfg, "e1")
    rd = E.round_dir(root, "e1")
    found = {(s["id"][-1], s["engine"], s["ref"]): s for s in map(json.loads, (rd / "spans.jsonl").open())}
    assert found[("1", "funasr decoded", "吧")]["unconfirmed"] == ["seed", "whisper"]
    assert found[("1", "funasr decoded", "吧")]["auto"] == "ref-uncertain"
    assert found[("1", "funasr decoded", "zephyr")]["unconfirmed"] is None      # seed and whisper heard it
    assert found[("1", "whisper-v3 decoded", "跑吧")]["unconfirmed"] is None    # 跑 is backed: not every token
    assert found[("2", "funasr decoded", "吧")]["unconfirmed"] is None          # 1 voter: not measured
    assert found[("2", "doubao decoded", "吧")]["unconfirmed"] == ["funasr", "whisper"]
    assert "unconfirmed: none of seed, whisper heard the reference here" in (
        rd / "packets" / "funasr-decoded-1.md").read_text()
    # the annotator relabels one unconfirmed span and leaves the other: only the unlabelled one is classed
    mlx = found[("1", "mlx-whisper decoded", "吧")]
    write(rd / "labels" / "a.jsonl", [{"n": mlx["n"], "class": "dropped-content", "fix": "training"}])
    s = E.collect(root, "e1")
    assert s["funasr decoded"]["classes"]["ref-uncertain"]["by_backing"] == 1
    assert s["funasr decoded"]["unclassified_spans"] == 3 and s["funasr decoded"]["reconciled"]
    assert "ref-uncertain" not in s["mlx-whisper decoded"]["classes"]
    assert s["mlx-whisper decoded"]["classes"]["dropped-content"]["spans"] == 1
    assert "(1 unlabelled, classed by backing)" in (Path(root) / "reports" / "errors.md").read_text()
