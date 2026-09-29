"""The scorer and gate rules of the evaluation plan: gated counts in the gate's mode, reference-gap insertions, decode
events and categories per segment, the reference-sensitivity verdict, and the tiers a gate refuses (docs/predict.md).
Fabricated data only."""
import json
from pathlib import Path

import pytest

from fakewav import write_wav
from mega_asr_loop import backing as B
from mega_asr_loop import config as C
from mega_asr_loop import dataset as D
from mega_asr_loop import gate as G
from mega_asr_loop import labels as L
from mega_asr_loop import predict as P
from mega_asr_loop import record as R
from mega_asr_loop import score as S
from mega_asr_loop import segment as SG
from mega_asr_loop import sources
from mega_asr_loop import verify as V
from test_predict import BASE_LLM, CAND_LLM, PREDICTION, ROWS, TAKES, cand_llm, env, sealed  # noqa: F401

AT = "2026-04-04T12:00:00+00:00"
# distinct CJK characters that no fold touches (no numeral, homophone, filler or traditional form)
POOL = [c for c in map(chr, range(0x5F00, 0x6FFF)) if S.t2s(c) == c and S.tokens(c, "folded") == [c]][:300]


def chars(a, n):
    return "".join(POOL[a:a + n])


# --- gated counts in the gate's mode, reference gaps ------------------------------------------------------------------

def test_numerals_are_no_content_deletion_in_folded():
    assert S.deletions("电话是一二三", "电话是123", "folded")["content"] == 0
    assert S.deletions("电话是一二三", "电话是123", "asrbench")["content"] == 2  # the old count: 一 S, 二 三 D
    assert S.deletions("电话是一二三", "电话是123")["content"] == 0            # folded is the default


def test_a_hypothesis_repeat_collapses_only_where_the_reference_repeats_it():
    ref, hyp = "先 deployed 的 deploy 的版本", "先 deploy 的 deploy 的版本"   # the reference writes the phrase differently
    assert S.deletions(ref, hyp)["content"] == 0                          # the words said are no deletion
    assert S.score(ref, hyp, "folded").errors == 1                        # deployed → deploy
    assert B.votes(ref, {"whisper": [hyp]}) == {"whisper": "1011111"}    # a voter's repeat holds its tokens too
    assert S.tokens("我们我们去", "folded", "我们我们去") == ["我", "们", "去"]  # a repeat in both still folds
    assert S.score("我们我们去", "我们去", "folded").errors == 0            # the reference's own repeat folds
    assert S.score("我们去", "我们我们去", "folded").ins == 2               # a repeat only the hypothesis has is said
    # the reference's repeat elsewhere does not fold the hypothesis's here
    assert S.deletions("red kites red kites circle, then red kites often land", "red kites circle, then red kites red kites land")["content"] == 0
    assert S.deletions("房间是三零一", "房间是301 301")["content"] == 0     # numerals still give 0


def test_a_reference_gap_insertion_scores_ref_gap():
    ref, heard = "我们明天开会", "我们明天早上开会"            # the reference lacks 早上; two families heard it
    texts = {"whisper": [heard], "qwen": [heard + "吧"], "funasr": [heard]}
    lab = {"id": "x", "text": ref, "provenance": {}, "votes": B.votes(ref, texts)}
    marks, gaps, voters = B.comparison({}, lab, texts, candidate="funasr")
    assert (voters, marks) == (["qwen", "whisper"], "bbbbbb")
    c = S.score(ref, heard + "吧", "folded", marks=marks, gaps=gaps)
    assert (c.ins, c.errors, c.refgap, c.berr, c.bref) == (3, 3, 2, 1, 6)  # 早 上 ref-gap; 吧 (one family) charged
    assert S.score(ref, heard, "folded").errors == 2                        # the charged count is unchanged


def test_side_counts_erhua_and_case_never_enter_the_folded_rate():
    v = S.score("我们去哪儿 GitHub", "我们去哪 github", "verbatim")
    assert v.erhua() == (1, 0, 1) and v.case() == 1
    t = S.Tally()
    t.add(v)
    assert (t.er_del, t.er_ref, t.case) == (1, 1, 1)


def test_the_gate_reads_terms_with_the_texts_tokenizer():
    assert G.term_tokens(["得到"], "asrbench") == [("得到", ["的", "到"])]  # folded like the text it is found in
    assert S.term_tokens("得到", "asrbench") == ["得", "到"]               # asrbench score's own rule, kept


# --- decode events and categories per segment -------------------------------------------------------------------------

def test_a_40_token_backed_run_deleted_in_a_chunk_is_one_event():
    a, b, c = chars(0, 25), chars(25, 60), chars(85, 25)
    ref = a + b + c
    parts = [(a, "chunk-pause", "pause"), (b[:10] + b[50:], "chunk-pause", "pause"), (c, "tail", "tail")]
    out = S.by_segment(ref, parts, "folded", "b" * len(ref))
    assert out["events"] == [{"segment": 2, "category": "chunk-pause", "start": 35, "len": 40, "backed": 40}]
    assert out["cats"]["chunk-pause"]["events"] == 1 and out["cats"]["chunk-pause"]["cdel"] == 40
    # the same run with fewer than 6 backed tokens is not an event, and neither is a run of 7
    assert S.by_segment(ref, parts, "folded", "b" * 30 + "u" * 70 + "b" * 10)["events"] == []
    short = [(a, "chunk-pause", "pause"), (b[:53], "chunk-pause", "pause"), (c, "tail", "tail")]
    assert S.by_segment(ref, short, "folded")["events"] == []


def test_a_shorter_segment_is_no_event():
    a, b = chars(0, 15), chars(15, 30)
    ref = a + b
    parts = [(a[:5], "chunk-pause", "pause"), (b, "tail", "tail")]       # 10 of the segment's 15 tokens gone
    out = S.by_segment(ref, parts, "folded")
    assert out["events"] == [] and out["cats"]["chunk-pause"]["err"] == 10


def test_a_run_ending_at_a_forced_edge_is_placed_whole_where_it_begins():
    a, b = chars(0, 30), chars(30, 30)
    ref = a + b
    parts = [(a[:18], "chunk-forced", "max"), (b, "chunk-forced", "tail")]
    out = S.by_segment(ref, parts, "folded")
    assert out["events"] == [{"segment": 1, "category": "chunk-forced", "start": 18, "len": 12, "backed": None}]
    # running on past the edge into the next chunk's first tokens: still one run, placed in the chunk it begins in
    parts = [(a[:18], "chunk-forced", "max"), (b[4:], "chunk-forced", "tail")]
    out = S.by_segment(ref, parts, "folded")
    assert out["events"] == [{"segment": 1, "category": "chunk-forced", "start": 18, "len": 16, "backed": None}]


def test_edge_errors_go_to_the_boundarys_category():
    a, b, c = chars(0, 30), chars(30, 30), chars(60, 30)
    ref = a + b + c
    wrong = POOL[200]
    # one substitution 2 tokens before the pause boundary, one in the middle of the forced chunk
    parts = [(a, "chunk-forced", "max"), (b[:28] + wrong + b[29], "chunk-forced", "pause"),
             (c[:15] + wrong + c[16:], "tail", "tail")]
    cats = S.by_segment(ref, parts, "folded")["cats"]
    assert cats["chunk-pause"]["err"] == 1 and cats["tail"]["err"] == 1 and cats["chunk-forced"]["err"] == 0
    assert (cats["chunk-forced"]["ref"], cats["tail"]["ref"]) == (60, 30)


def test_a_candidate_shorter_than_a_hallucinating_base_is_no_event():
    ref = chars(0, 40)
    base = ref + chars(100, 30)                                          # base hallucinates 30 tokens
    base_st = {"t": G.take_stats(ref, base, None, "folded", [])}
    cand_st = {"t": G.take_stats(ref, ref, None, "folded", [])}
    c = G.compare("decode_events", base_st, cand_st, ["t"], 200)
    assert (c["base"], c["cand"], c["delta"]) == (0, 0, 0)
    assert base_st["t"]["err"] == 30 and G.rule_ok({"rule": "max_delta", "value": 0.0}, c["base"], c["cand"])


# --- the sensitivity verdict and the gate file -------------------------------------------------------------------

def _cmp(ci, delta=None):
    return {"ci": ci, "delta": (ci[0] + ci[1]) / 2 if delta is None else delta, "base": 5.0, "cand": 5.0}


def test_the_verdict_and_what_a_tie_passes():
    no_worse, must_improve = {"rule": "max_delta", "value": 0.0}, {"rule": "min_delta", "value": 0.0}
    crossing, below, above = _cmp((-0.4, 0.3)), _cmp((-0.6, -0.1)), _cmp((0.1, 0.5))
    assert G.sensitivity(crossing, _cmp((-1, 1), -0.2))[0] == "tie"
    assert G.sensitivity(below, _cmp((-1, 1), 0.3))[0] == "tie"         # the audit subset disagrees in sign
    assert G.sensitivity(below, _cmp((-1, 1), -0.3))[0] == "better"
    assert G.sensitivity(above, None)[0] == "worse"                     # a regression needs no audit
    assert G.sensitivity(below, None)[0] == "unmeasured"                # an improvement does
    assert G.sensitivity({"ci": None, "delta": None}, None)[0] == "unmeasured"
    charged = {"base": 5.0, "cand": 5.5}
    assert G.verdict_ok(no_worse, "tie", charged, crossing) is True
    assert G.verdict_ok(must_improve, "tie", charged, crossing) is False
    assert G.verdict_ok(must_improve, "better", charged, below) is True
    assert G.verdict_ok(no_worse, "worse", charged, {"base": 5.0, "cand": 5.3}) is False
    assert G.verdict_ok({"rule": "max_delta", "value": 0.5}, "worse", charged, {"base": 5.0, "cand": 5.3}) is True
    assert G.verdict_ok(no_worse, "unmeasured", charged, crossing) is False  # the charged values decide


def test_a_gate_refuses_the_engine_tier(tmp_path):
    p = tmp_path / "gate.toml"
    p.write_text('[gate]\nengine = "cli"\ntier = "engine"\n[[item]]\nname = "r"\nmeasure = "rate"\nmax_delta = 0\n')
    with pytest.raises(G.GateError, match=r"'gate.tier' = \"engine\": engine text is a training label"):
        G.load(p)
    p.write_text('[gate]\nengine = "cli"\ntie = "maybe"\n[[item]]\nname = "r"\nmeasure = "rate"\nmax_delta = 0\n')
    with pytest.raises(G.GateError, match="'gate.tie'"):
        G.load(p)
    with pytest.raises(G.GateError, match="a segment category takes rate, content_deletions, decode_events, not terms"):
        G.parse_measure("terms@chunk-forced")
    assert G.parse_measure("content_deletions@chunk-forced") == ("content_deletions", "chunk-forced")


# --- end to end: verify on a sealed run -------------------------------------------------------------------------

FAMS = {"cli": "funasr", "whisper-v3": "whisper", "qwen3-asr": "qwen"}


def add_take(cfg, tmp_path, tid, split, lang, ref, base, cand, dur=2.0):
    write_wav(tmp_path / "rec" / f"{tid}.wav", dur, freq=900)
    p = tmp_path / "texts.json"
    texts = json.loads(p.read_text())
    texts.update({f"{BASE_LLM}/{tid}.wav": base, f"{CAND_LLM}/{tid}.wav": cand})
    p.write_text(json.dumps(texts, ensure_ascii=False))
    sources.ingest(cfg)
    R.merge(cfg["profile"]["data"], [{"id": f"dir:{tid}", "split": {"tag": split, "rule": "test"},
                                     "lang": {"tag": lang}, "reference": {"text": ref, "uncertain": [],
                                                                          "tier": "reviewed",
                                                                          "convention": "rubric-v1"}}])


def test_items_keep_their_values_and_content_deletions_fold_numerals(tmp_path, env):
    add_take(env, tmp_path, "n1", "heldout", "zh", "电话是一二三四五", "电话是12345", "电话是12345")
    run = sealed(env)
    s = V.verify(env, "r1", "tuned", sets=cand_llm(env))
    items = s["items"]
    assert [i["measure"] for i in items][:6] == ["terms", "rate", "content_deletions", "rate@zh", "rate@en",
                                                 "rate@mixed"]
    held = {t: v for t, v in TAKES.items() if v[0] == "heldout"}
    held["n1"] = ("heldout", "zh", "电话是一二三四五", "电话是12345", "电话是12345")
    for col, side in ((3, "base"), (4, "cand")):
        cs = {t: S.score(v[2], v[col], "folded", ["Nimbus", "Orbitly"]) for t, v in held.items()}
        rate = lambda ids: 100 * sum(cs[t].errors for t in ids) / sum(cs[t].ref for t in ids)
        assert items[0][side] == 100 * sum(c.term_hit for c in cs.values()) / sum(c.term_ref for c in cs.values())
        assert items[1][side] == rate(held)                                            # item 2, charged, as before
        for n, lg in ((3, "zh"), (4, "en"), (5, "mixed")):
            assert items[n][side] == rate([t for t, v in held.items() if v[1] == lg])  # items 4-6, as before
        old = sum(S.deletions(v[2], v[col], "asrbench")["content"] for v in held.values())
        assert items[2][side] == old - 4                                  # item 3: 一二三四五 is no longer 4 deletions
    assert "## Gate (`folded`)" in (run.dir / "result.md").read_text()


def test_verify_prints_the_verdict_from_sealed_votes_and_audit(tmp_path, env):
    p = Path(env["_path"])
    p.write_text(p.read_text() + "[families]\n" + "".join(f'"{k}" = "{v}"\n' for k, v in FAMS.items()))
    cfg = C.load(p)
    root = Path(cfg["profile"]["data"])
    rows = R.load(root)
    R.append_labels(root, [L.label("take", i, r["reference"]["text"], "reviewed", convention="rubric-v1",
                                   provenance={"kind": "annotator", "source": "annotator"}, at=AT)
                           for i, r in rows.items() if r.get("reference")])
    L.resolve_references(root)
    heard = lambda eng, t: {"engine": eng, "model": None, "kind": "decoded", "path": None, "config_sha": None,
                            "text": t, "text_raw": t}
    R.merge(root, [{"id": f"dir:{t}", "outputs": [heard("whisper-v3", v[2]), heard("qwen3-asr", v[2])]}
                   for t, v in TAKES.items()])
    B.run(cfg)
    D.ensure(root)
    ds = D.load(root)
    audited = ["dir:h1", "dir:h3", "dir:h5"]
    (root / "audit-a1.jsonl").write_text("".join(json.dumps({"id": i, "reference": TAKES[i[4:]][2]},
                                                            ensure_ascii=False) + "\n" for i in audited))
    ds.setdefault("calibration", {})["a1"] = {"audit": {
        "round": "a1", "takes": audited, "ref_error": 0.02, "ci": [0.01, 0.03], "mode": "normalized",
        "evidence": "a listener", "lean": "unknown", "partial": True, "refs": "audit-a1.jsonl", "at": AT}}
    D.write(root, ds)

    P.new(cfg, "r1", engine="cli")
    run = P.Run(cfg, "r1")
    gate = (run.dir / "gate.toml").read_text().replace("resamples = 10000", "resamples = 500")
    (run.dir / "gate.toml").write_text(gate + '[[item]]\nname = "must improve"\nmeasure = "rate"\nmin_delta = 0.0\n'
                                       '[[item]]\nname = "whole-take deletions"\nmeasure = "content_deletions@whole"\n'
                                       'max_ratio = 1.1\n')
    (run.dir / "prediction.md").write_text(PREDICTION.format(run="r1", rows="\n".join(ROWS)))
    with pytest.raises(P.RunError, match=r"whole-take deletions \(content_deletions@whole\): no take"):
        P.seal(cfg, "r1")                                                     # no segments yet: nothing in scope
    SG.run(cfg)
    snap = P.seal(cfg, "r1")["snapshot"]
    assert snap["backing"]["candidate_family"] == "funasr" and snap["backing"]["voted"] == 8
    assert snap["audit"]["round"] == "a1" and snap["audit"]["takes"] == 3 and "audit.jsonl" in run.meta()["seal"]["files"]
    s = V.verify(cfg, "r1", "tuned", sets=cand_llm(cfg))
    items = {i["name"]: i for i in s["items"]}
    o = items["overall error rate"]
    x = o["sensitivity"]
    assert x["verdict"] == "tie" and x["measured"] == 6 and x["unconfirmed"] == 0
    assert x["backed"]["ci"][0] <= 0 <= x["backed"]["ci"][1] and x["audit"]["takes"] == 3
    assert o["ok"] is True and items["must improve"]["ok"] is False           # a tie is no worse, never improved
    w = items["whole-take deletions"]
    assert w["takes"] == 6 and w["ok"] is not None and w["note"] is None      # per-segment text kept by the engine
    md = (run.dir / "result.md").read_text()
    assert "## Reference sensitivity (`folded`)" in md and "| pass (tie) |" in md and "| **fail** (tie) |" in md
    assert "Audit: round `a1`, 3 takes, evidence: a listener" in md
    assert "| whole | 6 |" in md                                              # the per-category table


def test_predict_new_writes_the_category_and_event_items_when_they_can_be_measured(tmp_path):
    def items(**kw):
        p = tmp_path / "gate.toml"
        p.write_text(P.gate_toml("cli", {"whole_max_s": 60.0}, "", "", ("zh",), **kw))
        g = G.load(p)
        assert (g["gate"]["tie"], g["gate"]["audit"], g["gate"]["exclude_families"]) == ("on", "", [])
        return [(i["measure"], i["rule"], i["value"]) for i in g["items"]]
    assert ("content_deletions@chunk-forced", "max_ratio", 1.1) not in items()
    assert ("content_deletions@chunk-forced", "max_ratio", 1.1) in items(chunked=True)
    assert ("decode_events", "max_delta", 0.0) not in items(chunked=True)   # fewer than 2 voting families
    assert ("decode_events", "max_delta", 0.0) in items(chunked=True, voting=True)
