"""Families, backing, consensus and the reference audit (docs/dataset.md § Families and backing, docs/calibration.md
§ Audit). Fabricated data only."""
import json
import sys
from pathlib import Path

import pytest

from mega_asr_loop import backing as B
from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import dataset as D
from mega_asr_loop import export as X
from mega_asr_loop import labels as L
from mega_asr_loop import record as R
from mega_asr_loop.calibrate import audit, round_dir, sample
from mega_asr_loop.score import Unmeasured
from test_calibrate import FIX, profile as calib_profile, small_store

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "config.toml"
AT = "2026-04-04T12:00:00+00:00"
FAMS = {"funasr": "funasr", "doubao": "seed", "whisper-v3": "whisper", "mlx-whisper": "whisper",
        "qwen3-asr": "qwen"}
REF = "我们把 Zephyr 的 build 再跑吧"  # folded tokens: 我 们 把 zephyr 的 build 再 跑 吧


def out(engine, text, **kw):
    return {"engine": engine, "model": None, "kind": "decoded", "path": None, "config_sha": None, "text": text,
            "text_raw": text, **kw}


FIVE = [out("funasr", "我们把西风的 build 再跑"),        # zephyr misheard, 吧 missing
        out("doubao", "我们把 Zephyr 的 bill 再跑"),      # build misheard, 吧 missing
        out("whisper-v3", "我們把 Zephyr 的 build 再"),   # traditional 們 (folded), 跑 吧 missing
        out("mlx-whisper", "你们把 Zephyr 的 build 再跑"),  # the same family: 我 wrong, 跑 heard
        out("mystery", "我们把 Zephyr 的 build 再跑吧")]    # no declared family: never votes, however right
# per family, by hand: 1 where an output of the family holds the token at its aligned place
VOTES = {"funasr": "111011110", "seed": "111110110", "whisper": "111111110"}


def ref_label(tid, text=REF, **prov):
    return L.label("take", tid, text, "reviewed", convention="rubric-v1",
                   provenance={"kind": "annotator", "round": "r1", "batch": "r1/batch-1", "source": "annotator",
                               **prov}, at=AT)


def test_votes_per_family_fold_traditional_and_leave_unknown_out():
    texts = B.voting_texts(FAMS, {"outputs": FIVE})
    assert sorted(texts) == ["funasr", "seed", "whisper"] and len(texts["whisper"]) == 2  # mystery: unknown
    assert B.label_tokens(REF) == ["我", "们", "把", "zephyr", "的", "build", "再", "跑", "吧"]
    assert B.t2s("我們把這個") == "我们把这个"
    assert B.votes(REF, texts) == VOTES
    failed = {"outputs": [out("funasr", "x", error="timeout"), out("doubao", "y", postprocessed=True),
                          out("whisper-v3", "z", variant="lora-r4")]}  # a candidate variant never vouches
    assert B.voting_texts(FAMS, failed) == {}


def test_the_mask_of_a_funasr_candidate_differs_from_a_whisper_candidates():
    lab = {**ref_label("mv:20260404-120000"), "votes": VOTES}
    fa = B.mask(FAMS, lab, "funasr")          # voters seed and whisper: backed only where both hold it
    assert (fa["voters"], fa["marks"], fa["warn"]) == (["seed", "whisper"], "bbbbbsbbu", True)
    wh = B.mask(FAMS, lab, "whisper")         # voters funasr and seed
    assert (wh["voters"], wh["marks"]) == (["funasr", "seed"], "bbbsbsbbu")
    assert B.mask(FAMS, lab)["marks"] == "bbbbbbbbu"  # no candidate: three voters, 2 of 3 back a token


def test_the_references_family_never_votes_for_it_and_one_voter_refuses():
    seed_written = {**ref_label("mv:20260404-120000", family="seed"), "votes": VOTES}
    with pytest.raises(Unmeasured, match=r"1 voting family \(whisper\) after excluding funasr, seed"):
        B.mask(FAMS, seed_written, "funasr")  # FunASR candidate, Seed-written reference: whisper alone is left
    four = {**seed_written, "votes": {**VOTES, "qwen": "111111111"}}
    m = B.mask(FAMS, four, "funasr")
    assert m["voters"] == ["qwen", "whisper"] and "seed" in m["excluded"] and m["marks"] == "bbbbbbbbs"
    by_engine = {**ref_label("mv:20260404-120000"), "votes": VOTES}  # an engine label: its engine's family
    by_engine["provenance"] = {"kind": "engine", "engine": "doubao", "source": "output decoded"}
    assert B.label_family(FAMS, by_engine) == "seed" and "seed" not in B.mask(FAMS, by_engine)["voters"]
    with pytest.raises(Unmeasured):
        B.mask(FAMS, four, "funasr", exclude=("qwen",))  # a family the run names does not vote either


def test_the_example_map_declares_every_family_and_a_fourth_local_one(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    fams = C.load(EXAMPLE)["families"]
    got = {k: B.family_of(fams, *k) for k in [("doubao", None), ("funasr", "model-q8_0.gguf"),
                                              ("superwhisper", "Ultra V3 Turbo"), ("spokenly", "soniox-stt"),
                                              ("spokenly", "gpt-4o-mini-transcribe"), ("spokenly", "scribe-v2"),
                                              ("spokenly", "deepgram-api"), ("spokenly", "grok-stt"),
                                              ("spokenly", "apple-dictation"), ("firered", None), ("glm-asr", None),
                                              ("qwen3-asr", None), ("whisper", None), ("mystery", None)]}
    assert list(got.values()) == ["seed", "funasr", "whisper", "soniox", "openai", "elevenlabs", "deepgram", "xai",
                                  "unknown", "firered", "glm", "qwen", "whisper", "unknown"]
    bad = tmp_path / "bad.toml"
    bad.write_text("[families]\nfunasr = 'FunASR'\n")
    with pytest.raises(C.ConfigError, match="must be a family name"):
        C.load(bad)
    bad.write_text("[families]\n'spokenly/' = 'x'\n")
    with pytest.raises(C.ConfigError, match="a key is an engine name, or engine/model"):
        C.load(bad)


def store(tmp_path, rows, labels, families=FAMS):
    root = tmp_path / "data"
    root.mkdir(mode=0o700, exist_ok=True)
    R.merge(root, rows)
    if labels:
        R.append_labels(root, labels)
        L.resolve_references(root)
    p = tmp_path / "config.toml"
    p.write_text(f"[profile]\ndata = '{root}'\n[families]\n"
                 + "".join(f"{json.dumps(k)} = {json.dumps(v)}\n" for k, v in families.items()))
    return C.load(p)


def take(i, outputs, **kw):
    return {"id": f"mv:20260404-{i:06d}", "source": {"kind": "megavoice", "day": "2026-04-04"},
            "audio": {"dur_s": 4.0, "sha256": f"{i:064x}"}, "split": {"tag": "dev", "rule": "t"},
            "outputs": outputs, **kw}


def test_backing_writes_votes_and_with_two_voters_the_report_names_them(tmp_path, capsys):
    rows = [take(1, FIVE), take(2, FIVE[:3])]
    cfg = store(tmp_path, rows, [ref_label(rows[0]["id"]), ref_label(rows[1]["id"], "我们把 Zephyr 的 build")])
    root = Path(cfg["profile"]["data"])
    assert cli.main(["--config", cfg["_path"], "backing"]) == 0
    o = capsys.readouterr().out
    assert "backing: votes on 2 label(s), 2 updated" in o and "mystery 1" in o
    labs = {r["target"]: r for r in R.load_labels(root).values()}
    assert labs[rows[0]["id"]]["votes"] == VOTES
    assert labs[rows[1]["id"]]["votes"] == {"funasr": "111011", "seed": "111110", "whisper": "111111"}
    ds = D.load(root)
    assert ds["families"] == FAMS and ds["rules"]["backing"] == {"rule": "backing-v1", "mode": "folded", "t2s": "table"}
    md = (root / "reports" / "backing.md").read_text()
    assert "| funasr | 2 | 0 | seed, whisper (2) | 12 | 2 | 1 |" in md       # backed = both voters hold it
    assert "| whisper | 2 | 0 | funasr, seed (2) | 10 | 4 | 1 |" in md
    assert "| seed | 2 | 0 | funasr, whisper (2) |" in md
    assert "- warning: a funasr candidate has only 2 voting families on 2 reference(s) (seed, whisper)" in md
    assert "| unknown (mystery) | 1 | never votes |" in md
    assert B.run(cfg)["updated"] == 0  # a rerun with the same outputs writes nothing


def test_consensus_needs_three_families_within_010(tmp_path, capsys):
    agree = [out("funasr", "今天下午三点开会，你帮我记一下"), out("doubao", "今天下午3点开会，你帮我记一下。"),
             out("whisper-v3", "今天下午三點開會，你幫我記一下"), out("mystery", "完全不同的一句话")]
    lab, why = L.consensus(take(1, agree), FAMS, AT)
    assert why is None and lab["tier"] == "consensus" and lab["text"] == "今天下午三点开会，你帮我记一下"
    assert lab["provenance"]["family"] == "funasr" and lab["provenance"]["kind"] == "consensus"
    assert lab["provenance"]["source"] == "consensus of funasr, seed, whisper"
    dup = agree[:1] + [out("mlx-whisper", agree[2]["text"]), agree[2]]  # two whisper builds are one family
    assert L.consensus(take(2, dup), FAMS)[1] == "fewer than 3 voting families"
    far = agree[:2] + [out("whisper-v3", "今天下午三点开会，帮我记下来吧")]  # 4 edits over 14 tokens: over 0.10
    assert L.consensus(take(3, far), FAMS)[1] == "families disagree by more than 0.1"

    rows = [take(1, agree), take(2, dup), take(3, far)]
    cfg = store(tmp_path, rows, [])
    assert cli.main(["--config", cfg["_path"], "labels", "consensus"]) == 0
    o = capsys.readouterr().out
    assert "labels consensus: 1 of 3 take(s) have a consensus (1 new label(s)); 1 reference(s) written" in o
    root = Path(cfg["profile"]["data"])
    assert R.load(root)[rows[0]["id"]]["reference"]["tier"] == "consensus"
    assert L.write_consensus(cfg)["added"] == 0  # idempotent
    by = L.by_target(R.load_labels(root), unit="take")[rows[0]["id"]]
    assert X.take_label(rows[0], by, "reference", "consensus", ())[0]["tier"] == "consensus"
    assert X.take_label(rows[0], by, "reference", "consensus", (), family="funasr") == (None, "no reference")
    assert X.take_label(rows[0], by, "reference", "consensus", (), family="whisper")[0] is not None


def test_audit_reproduces_agree_numbers_and_against_stores_a_supplied_set(tmp_path, capsys):
    pairs = [json.loads(x) for x in (FIX / "agree-pair.jsonl").read_text().splitlines() if x]
    exp = json.loads((FIX / "agree-expected.json").read_text())
    rows = [{"id": p["id"], "source": {"kind": "megavoice"}, "split": {"tag": p["split"]},
             "lang": {"tag": p["lang"]}} for p in pairs]
    cfg = store(tmp_path, rows, [ref_label(p["id"], p["a"]) for p in pairs])
    root = Path(cfg["profile"]["data"])
    supplied = tmp_path / "calib-errors-refs.jsonl"
    supplied.write_text("".join(json.dumps({"id": p["id"], "reference": p["b"]}, ensure_ascii=False) + "\n"
                                for p in pairs))
    assert cli.main(["--config", cfg["_path"], "calibrate", "audit", "--against", str(supplied),
                     "--lean", "base"]) == 0
    assert "evidence: a supplied reference set; lean: base; partial" in capsys.readouterr().out
    a = D.load(root)["calibration"]["r1"]["audit"]
    for k in ("exact_normalized", "exact_verbatim", "distance", "ref_tokens", "distance_macro", "spans",
              "marks_annotator", "marks_reviewer"):
        assert a["summary"][k] == exp[k], k
    assert len(a["takes"]) == exp["takes"] and a["ref_error"] == round(exp["distance"] / exp["ref_tokens"], 6)
    assert a["ci"][0] <= a["ref_error"] <= a["ci"][1] and (a["mode"], a["lean"]) == ("normalized", "base")
    assert a["partial"] and a["against"] == str(supplied)
    assert (root / a["refs"]).read_text() == supplied.read_text()  # the supplied set is stored with the round


STUB = r'''
import json, re, sys
for tid in re.findall(r"take `([^`]+)`", sys.stdin.read()):
    print(json.dumps({"id": tid, "reference": "把 Zephyr 的 build 再跑两遍"}, ensure_ascii=False))
'''


def test_audit_draws_a_subset_writes_a_family_packet_and_runs_the_audit_command(tmp_path, capsys):
    data = tmp_path / "data"
    small_store(data)
    p = calib_profile(tmp_path, data)
    stub = tmp_path / "audit.py"
    stub.write_text(STUB)
    p.write_text(p.read_text() + "[families]\nfunasr = 'funasr'\ndoubao = 'seed'\n")
    cfg = C.load(p)
    sample.run(data, R.load(data).values(), cfg["calibrate"], "r1")
    R.append_labels(data, [ref_label(r["id"], "把 Zephyr 的 build 再跑一遍") for r in R.load(data).values()])
    run = lambda: cli.main(["--config", str(p), "calibrate", "audit"])
    assert run() == 0 and "6 takes drawn" in capsys.readouterr().out  # a round smaller than 40: every take
    ad = round_dir(data, "r1") / "audit"
    packet = (ad / "packet.md").read_text()
    assert "You are an independent second reader" in packet
    takes = packet[packet.index("# Audit packet"):]  # the brief aside: the takes' evidence alone
    assert "- funasr, family funasr, raw: 把西风的 build 呃再跑一遍" in takes
    assert "- doubao, family seed: 把 Zephyr 的 build 再跑一遍。" in takes
    for gone in ("What the speaker sent", "The turn the take answered", "own label", "delivered", "Dictated into"):
        assert gone not in takes
    assert not (ad / "refs.jsonl").exists() and "audit" not in D.load(data)["calibration"].get("r1", {})

    cmd = json.dumps([sys.executable, str(stub)])
    p.write_text(p.read_text().replace('command = ""\n', f'command = ""\naudit_command = {cmd}\n'))
    assert run() == 0
    o = capsys.readouterr().out
    assert "calibrate audit: round r1: 6 takes; ref_error" in o and "evidence: the audit command" in o
    a = D.load(data)["calibration"]["r1"]["audit"]
    drawn = [json.loads(x)["id"] for x in (ad / "sample.jsonl").read_text().splitlines()]
    assert drawn == audit.draw(sample.load_sample(round_dir(data, "r1")), "calib-v1") and sorted(a["takes"]) == drawn
    assert a["partial"] and a["no_gate_reference"] == [] and a["unanswered"] == []
    assert a["ref_error"] > 0 and a["summary"]["exact_normalized"] == 0  # 两遍 against 一遍, on every take
    assert json.loads((ad / "agreement.json").read_text())["audit"] == a
