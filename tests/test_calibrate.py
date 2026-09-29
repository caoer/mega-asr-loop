import json
import re
import sys
from pathlib import Path

import pytest

from mega_asr_loop import cli, config, record
from mega_asr_loop.calibrate import CalibrationError, packets, refs, review, round_dir, sample

FIX = Path(__file__).parent / "fixtures" / "calib"
CONF = {"dev": 30, "heldout": 12, "floor": 0.10, "seed": "calib-v1", "batch": 10, "review_dev": 6,
        "review_heldout": 3, "force": [], "context_chars": 60}


def out(engine, text, raw=None, **kw):
    return {"engine": engine, "model": None, "kind": "recorded", "path": None, "config_sha": None, "text": text,
            "text_raw": raw if raw is not None else text, **kw}


def take(i, split, lang, day="2026-03-02", dur=8.0, **kw):
    text = {"mixed": "把 Zephyr 的 build 再跑一遍", "zh": "今天下午开会", "en": "ship the Lumen dashboard"}[lang]
    row = {"id": f"mv:20260302-{i:06d}", "source": {"kind": "megavoice", "wav": f"/data/audio/{i}.wav", "day": day},
           "audio": {"dur_s": dur, "sha256": f"{i:064x}"}, "split": {"tag": split, "rule": "t"},
           "lang": {"tag": lang, "rule": "l1"}, "outputs": [out("funasr", text), out("doubao", text, delivered=True)],
           "device": {"source": "ssh", "host": "mic-box", "pcm": "hw:Array", "known": True}}
    row.update(kw)
    return row


def pool():
    """dev: mixed 60, zh 25, en 4; held-out: mixed 20, zh 9, en 2; and six ineligible takes."""
    rows, i = [], 0
    for split, lang, n in (("dev", "mixed", 60), ("dev", "zh", 25), ("dev", "en", 4),
                           ("heldout", "mixed", 20), ("heldout", "zh", 9), ("heldout", "en", 2)):
        for _ in range(n):
            i += 1
            rows.append(take(i, split, lang, day=f"2026-03-0{1 + i % 5}", dur=3.0 + (i * 7) % 50))
    rows.append(take(900, "dev", "en", flags=["mic-test"]))
    rows.append(take(901, "dev", "mixed", flags=["empty"]))
    rows.append(take(902, "dev", "zh", outputs=[out("funasr", "", error="timeout")]))
    rows.append(take(903, "dev", "zh"))
    rows[-1]["lang"] = {"tag": "none"}
    rows.append(take(904, "dev", "zh"))
    del rows[-1]["split"]
    rows.append(take(905, "train", "zh"))
    return rows


def test_allocation_follows_the_rule_and_the_sessions_heldout():
    # the calib-errors pool: held-out 31 / 14 / 5 as the session drew; dev 63 / 27 / 10 (the session set 62 / 28)
    assert sample.allocate({"en": 7, "mixed": 99, "zh": 45}, 50, 0.10) == {"en": 5, "mixed": 31, "zh": 14}
    assert sample.allocate({"en": 15, "mixed": 238, "zh": 102}, 100, 0.10) == {"en": 10, "mixed": 63, "zh": 27}
    assert sample.allocate({"en": 2, "mixed": 20, "zh": 9}, 12, 0.10) == {"en": 2, "mixed": 7, "zh": 3}
    assert sample.allocate({"en": 3, "zh": 5}, 50, 0.10) == {"en": 3, "zh": 5}  # fewer takes than the size


def test_draw_is_deterministic_and_honours_allocation_and_forced_ids():
    rows = pool()
    conf = {**CONF, "force": ["mv:20260302-000900", "mv:20260302-000030", "mv:20260302-099999"]}
    a, rep = sample.draw(rows, conf)
    b, _ = sample.draw(list(reversed(rows)), conf)
    assert a == b
    assert a != sample.draw(rows, {**conf, "seed": "other"})[0]
    got = {k: v["drawn"] for k, v in rep["strata"].items()}
    # dev 30: en floor 3 (+ the forced mic-test take is en: 4 exist with it, 5 in all); held-out 12: en takes all 2
    assert got == {"dev/mixed": 19, "dev/zh": 8, "dev/en": 3, "heldout/mixed": 7, "heldout/zh": 3, "heldout/en": 2}
    ids = {s["id"] for s in a}
    assert {"mv:20260302-000900", "mv:20260302-000030"} <= ids  # forced, the flagged one included
    assert rep["missing_force"] == ["mv:20260302-099999"]
    assert rep["ineligible"] == {"flag empty": 1, "no text": 1, "no language": 1, "no split": 2}
    assert not ids & {"mv:20260302-000901", "mv:20260302-000902", "mv:20260302-000903", "mv:20260302-000904"}
    batches = {}
    for s in a:
        batches.setdefault(s["batch"], []).append(s)
    assert sorted(batches) == ["batch-1", "batch-2", "batch-3", "batch-4", "batch-5"]
    assert all(len(v) <= 10 for v in batches.values()) and sum(map(len, batches.values())) == 42
    assert [sum(s["review"] for s in a if s["split"] == sp) for sp in ("dev", "heldout")] == [6, 3]


def test_a_round_is_drawn_once_and_no_split_says_so(tmp_path):
    sample.run(tmp_path, pool(), CONF, "r1")
    with pytest.raises(CalibrationError, match="round r1 is already drawn"):
        sample.run(tmp_path, pool(), CONF, "r1")
    with pytest.raises(CalibrationError, match=re.escape("run `mega-asr-loop split` first")):
        sample.draw([{k: v for k, v in take(1, "dev", "zh").items() if k != "split"}], CONF)


def test_a_source_round_draws_only_that_kind_and_drops_other_kinds_forced_ids(tmp_path):
    sw = [take(500 + i, "dev", "en", source={"kind": "superwhisper", "wav": f"/data/sw/{i}.wav", "day": "2025-10-01"})
          for i in range(6)]
    conf = {**CONF, "force": ["mv:20260302-000030", "mv:20260302-000505", "mv:20260302-099999"]}
    out, rep = sample.run(tmp_path, pool() + sw, conf, "sw1", source="superwhisper")
    assert {s["id"] for s in out} == {r["id"] for r in sw}  # dev en: every take, since 6 < the split's size
    assert rep["pool"] == 6 and rep["ineligible"] == {}
    assert rep["missing_force"] == ["mv:20260302-099999"]  # the megavoice id is out of the round, not missing
    assert [s["forced"] for s in out if s["id"] == "mv:20260302-000505"] == [True]


def profile(tmp_path, data, command=""):
    (tmp_path / "vocabulary.tsv").write_text("Zephyr\tthe build service\nQuillbase\tthe search index\n")
    (tmp_path / "hotwords.txt").write_text("Lumen\nZephyr\n")
    p = tmp_path / "config.toml"
    cmd = json.dumps(command) if command else '""'
    p.write_text(f'[profile]\ndata = "{data}"\n[speaker]\ndescription = "one speaker, Mandarin with English terms"\n'
                 f'[vocabulary]\nterms = "{tmp_path}/vocabulary.tsv"\nhotwords = "{tmp_path}/hotwords.txt"\n'
                 f'[annotator]\ncommand = {cmd}\n'
                 f'[calibrate]\ndev = 4\nheldout = 2\nbatch = 3\nreview_dev = 2\nreview_heldout = 1\n'
                 f'context_chars = 40\nforce = ["mv:20260302-000003"]\n')
    return p


def small_store(data):
    """Six takes: one linked and edited (tier edit), one with the speaker's own label."""
    rows = [take(i, "dev" if i <= 4 else "heldout", "mixed", dur=5.0 + i) for i in range(1, 7)]
    rows[0]["outputs"] = [out("funasr", "把 Zephyr 的 build 再跑一遍", raw="把西风的 build 呃再跑一遍"),
                          out("doubao", "把 Zephyr 的 build 再跑一遍。", delivered=True)]
    rows[0]["context"] = {"target": "Terminal", "sent_text": "把 Zephyr 的 build 再跑一遍，然后告诉我",
                          "edited": True, "prev_turn": "第一段上下文。" * 10 + "The build of Zephyr failed at step 3.",
                          "link": {"status": "matched", "kind": "fuzzy", "file": "sess.jsonl", "uuid": "u-1",
                                   "whole_turn": False}}
    rows[0]["reference"] = {"text": "把 Zephyr 的 build 再跑一遍", "uncertain": [], "tier": "edit",
                            "convention": "user-edit"}
    rows[2]["reference"] = {"text": "把 Zephyr 的 build 跑两遍", "uncertain": [], "tier": "label",
                            "convention": "user"}
    data.mkdir(mode=0o700)
    record.merge(data, rows)
    return rows


def test_packet_holds_every_evidence_field_and_nothing_else(tmp_path):
    data = tmp_path / "data"
    small_store(data)
    cfg = config.load(profile(tmp_path, data))
    sample.run(data, record.load(data).values(), cfg["calibrate"], "r1")
    got = packets.run(data, record.load(data), cfg, "r1")
    assert got == {"batch-1": 3, "batch-2": 3, "review": 3}
    rd = round_dir(data, "r1") / "packets"
    text = "".join((rd / f"batch-{b}.md").read_text() for b in (1, 2))
    t1 = text[text.index("take `mv:20260302-000001`"):]
    t1 = t1[:t1.index("### ", 5)] if "### " in t1[5:] else t1
    assert "- funasr, raw: 把西风的 build 呃再跑一遍" in t1
    assert "- funasr, after corrections: 把 Zephyr 的 build 再跑一遍" in t1
    assert "- doubao, delivered: 把 Zephyr 的 build 再跑一遍。" in t1
    assert ("- What the speaker sent (EDITED before sending; the message held more than this take): "
            "把 Zephyr 的 build 再跑一遍，然后告诉我") in t1
    assert "- The turn the take answered (tail): …" + ("第一段上下文。" * 10 + "The build of Zephyr failed at step 3.")[-40:] in t1
    assert "**The speaker's own label (authoritative):** 把 Zephyr 的 build 跑两遍" in text
    assert "The speaker: one speaker, Mandarin with English terms" in text
    assert "- Zephyr: the build service" in text and "- Quillbase: the search index" in text and "- Lumen" in text
    assert text.count("- Zephyr") == 2  # once per packet: the hotwords' Zephyr is not listed twice
    for private in ("/data/audio", "mic-box", "hw:Array", "sess.jsonl", "u-1", "0" * 60, "wav"):
        assert private not in text
    rv = (rd / "review.md").read_text()
    assert "You are the blind reviewer" in rv and "You are building reference" not in rv
    ids = re.findall(r"take `([^`]+)`", rv)
    assert len(ids) == 3 and set(ids) == {s["id"] for s in sample.load_sample(round_dir(data, "r1")) if s["review"]}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def test_collect_refuses_duplicates_and_lists_missing(tmp_path):
    data = tmp_path / "data"
    small_store(data)
    cfg = config.load(profile(tmp_path, data))
    s = sample.run(data, record.load(data).values(), cfg["calibrate"], "r1")[0]
    rd = round_dir(data, "r1")
    by = {}
    for x in s:
        by.setdefault(x["batch"], []).append(x["id"])
    ans = lambda i, t="把 Zephyr 的 build 再跑一遍": {"id": i, "reference": t, "uncertain": [], "source": "agree"}
    write(rd / "refs" / "batch-1.jsonl", [ans(i) for i in by["batch-1"]])
    write(rd / "refs" / "batch-2.jsonl", [ans(i) for i in by["batch-2"]] + [ans(by["batch-1"][0])])
    with pytest.raises(CalibrationError, match=f"duplicate reference.*{by['batch-1'][0]}"):
        refs.collect(data, "r1")
    write(rd / "refs" / "batch-2.jsonl", [ans(i) for i in by["batch-2"]] + [ans(by["batch-2"][0])])
    with pytest.raises(CalibrationError, match=rf"batch-2.jsonl:4: take {by['batch-2'][0]} again \(first at line 1\)"):
        refs.collect(data, "r1")
    write(rd / "refs" / "batch-2.jsonl", [ans(by["batch-2"][0], "把 [?Zephyr|西风 的 build")])
    with pytest.raises(CalibrationError, match=r"batch-2.jsonl:1: take .*: an unclosed or malformed \[\? mark"):
        refs.collect(data, "r1")
    write(rd / "refs" / "batch-2.jsonl", [ans(i) for i in by["batch-2"][:-1]])  # one take left unanswered
    with pytest.raises(CalibrationError, match="run `calibrate agree` first"):
        refs.collect(data, "r1")
    first = next(i for i in by["batch-1"] if i != "mv:20260302-000003")
    review_ids = [x["id"] for x in s if x["review"]]
    write(rd / "review" / "reviewer.jsonl", [ans(i, "把 Zephyr 的 build 再跑一遍吧") for i in review_ids])
    review.run(data, "r1")
    write(rd / "resolutions.jsonl", [{"id": first, "reference": "把 Zephyr 的 [?build|built] 再跑一遍",
                                      "note": "settled"}])
    got = refs.collect(data, "r1")
    assert got["missing"] == [by["batch-2"][-1]]
    assert got["kept"] == ["mv:20260302-000003"]  # the speaker's label outranks an annotator
    stored = record.load(data)
    ref = stored[first]["reference"]
    assert ref["text"] == "把 Zephyr 的 [?build|built] 再跑一遍" and ref["uncertain"] == [{"span": "[?build|built]"}]
    assert ref["tier"] == "reviewed" and ref["convention"] == "rubric-v1" and ref["resolved"]
    assert ref["batch"] == "r1/batch-1" and ref["agreement"]["takes"] >= 1
    assert all(stored[i]["reference"]["reviewed"] == (i in review_ids)
               for i in by["batch-1"] + by["batch-2"][:-1] if i != "mv:20260302-000003")
    assert stored["mv:20260302-000003"]["reference"]["tier"] == "label"
    edited = stored["mv:20260302-000001"]  # a reviewed reference outranks a pre-send edit; the sent text stays
    assert edited["reference"]["tier"] == "reviewed" and edited["context"]["edited"]


def test_agree_reproduces_calib_errors_numbers_on_the_fixture_pair():
    pairs = [json.loads(line) for line in (FIX / "agree-pair.jsonl").read_text().splitlines() if line]
    exp = json.loads((FIX / "agree-expected.json").read_text())
    rows, s = review.compare({p["id"]: p["a"] for p in pairs}, {p["id"]: p["b"] for p in pairs},
                             {p["id"]: p["split"] for p in pairs})
    for k in ("takes", "exact_normalized", "exact_verbatim", "distance", "ref_tokens", "distance_macro", "spans",
              "marks_annotator", "marks_reviewer"):
        assert s[k] == exp[k], k
    assert {r["id"]: [r["exact_n"], r["exact_v"], r["dist_n"], r["ref_n"]] for r in rows} == exp["per_take"]


STUB = r'''
import json, re, sys
packet = sys.stdin.read()
for m in re.finditer(r"take `([^`]+)`.*?\n- (?:\*\*.+?:\*\*|[^:\n]+:) ([^\n]+)", packet):
    if "{skip}" and m.group(1) == "{skip}":
        continue
    print(json.dumps({"id": m.group(1), "reference": m.group(2), "uncertain": [], "source": "agree", "notes": ""},
                     ensure_ascii=False))
'''


def test_annotator_command_stub_round_trips_through_the_cli(tmp_path, capsys):
    data = tmp_path / "data"
    small_store(data)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB.replace("{skip}", ""))
    cfgp = profile(tmp_path, data, [sys.executable, str(stub)])
    run = lambda *a: cli.main(["--config", str(cfgp), "calibrate", *a])
    assert run("sample") == 0
    assert "calibrate sample: round r1: 6 takes" in capsys.readouterr().out
    assert run("packets") == 0 and run("annotate") == 0
    assert "6 reference(s) from 2 packet(s): batch-1, batch-2" in capsys.readouterr().out
    assert run("annotate") == 0 and "every packet already has its answer" in capsys.readouterr().out
    assert run("annotate", "--review") == 0 and run("agree") == 0
    o = capsys.readouterr().out
    assert "calibrate agree: 3 takes; identical after normalization 3" in o
    assert run("collect") == 0
    assert "5 reference(s) stored (tier reviewed), 0 resolved" in capsys.readouterr().out
    rows = record.load(data)
    assert rows["mv:20260302-000001"]["reference"]["text"] == "把西风的 build 呃再跑一遍"  # the stub copies the first line
    report = (data / "reports" / "calibration.md").read_text()
    assert "Identical after normalization | **3 / 3 = 100.0 %**" in report and "None: the two readings agree" in report

    stub.write_text(STUB.replace("{skip}", "mv:20260302-000001"))  # an annotator that skips a take
    assert run("sample", "--round", "r2") == 0 and run("packets", "--round", "r2") == 0
    with pytest.raises(SystemExit, match="calibrate annotate: batch-.: no reference for mv:20260302-000001"):
        run("annotate", "--round", "r2")


def test_open_spans_propose_the_reading_the_outputs_hold(tmp_path):
    data = tmp_path / "data"
    small_store(data)
    cfg = config.load(profile(tmp_path, data))
    s = sample.run(data, record.load(data).values(), cfg["calibrate"], "r1")[0]
    rd = round_dir(data, "r1")
    rv = [x["id"] for x in s if x["review"]]
    write(rd / "refs" / "batch-1.jsonl", [{"id": i, "reference": "把 Zephyr 的 bild 再跑一遍"} for i in rv])
    write(rd / "review" / "reviewer.jsonl", [{"id": i, "reference": "把 Zephyr 的 build 再跑一遍"} for i in rv])
    summ = review.run(data, "r1")
    assert summ["takes"] == 3 and summ["exact_normalized"] == 0 and summ["spans"] == 3
    spans = json.loads((rd / "agreement.json").read_text())["open_spans"]
    assert {(o["a"], o["b"], o["proposed"]) for o in spans} == {("bild", "build", "b")}
    assert all(o["support_b"] == 2 and o["support_a"] == 0 for o in spans)
    report = (data / "reports" / "calibration.md").read_text()
    assert "| bild | build | 0 / 2 | reviewer |" in report
