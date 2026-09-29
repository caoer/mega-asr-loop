import json

import pytest

from make_asrbench_parity import ROW_COLS, read
from mega_asr_loop import cli, record
from mega_asr_loop import score as S


def test_asrbench_parity():
    """score.py's asrbench mode gives asrbench's own per-clip counts on every fixture row."""
    terms, rows = read()
    assert len(rows) == 50 and all(k in rows[0] for k in ROW_COLS)
    wrong = []
    for r in rows:
        c = S.score(r["ref"], r["hyp"], "asrbench", terms)
        got = [c.ref, c.sub, c.dele, c.ins, c.term_ref, c.term_hit, c.han_ref, c.han_err, c.lat_ref, c.lat_err]
        if got != [r[k] for k in ROW_COLS]:
            wrong.append((r["id"], got, [r[k] for k in ROW_COLS]))
    assert wrong == []


def test_cer_on_zh_wer_on_en_mer_on_mixed():
    zh = S.score("今天天气很好", "今天天汽很好")
    assert (zh.ref, zh.errors) == (6, 1)                 # one token per character: CER
    en = S.score("the quick brown fox", "the quick brown box")
    assert (en.ref, en.errors, en.rate) == (4, 1, 0.25)  # one token per word: WER, not a character rate
    mixed = S.score("我们用 Zephyr 部署", "我们用 zephyr 布署")
    assert (mixed.ref, mixed.errors, mixed.han_ref, mixed.lat_ref) == (6, 1, 5, 1)


def test_fillers_and_punctuation_stay_out_of_the_headline():
    ref, hyp = "嗯，我们先 um 看一下。", "我们先看一下"
    assert S.score(ref, hyp).errors == 0
    v = S.score(ref, hyp, "verbatim")
    assert v.errors == 4                                  # 嗯 ， um 。 deleted
    assert v.fillers() == (2, 0, 2)
    assert v.punctuation() == (2, 2)
    t = S.Tally()
    t.add(v)
    assert (t.fill_del, t.fill_ref, t.punct_err, t.punct_ref) == (2, 2, 2, 2)


def test_punctuation_only_difference_scores_zero():
    """Doubao's punctuation varies call to call; only verbatim sees it, and only as punctuation."""
    a, b = "好的，那我们先这样。然后再说吧！", "好的那我们先这样，然后再说吧。"
    for mode in ("normalized", "asrbench", "folded"):
        assert S.score(a, b, mode).errors == 0, mode
    v = S.score(a, b, "verbatim")
    assert v.errors > 0 and v.punctuation()[0] == v.errors


def test_uncertain_marks_score_their_first_guess():
    c = S.score("我们用 [?Quasar|夸萨] 的 build，[?了|的]", "我们用 quasar 的 build 了")
    assert (c.errors, c.guesses) == (0, 2)


def test_numerals_and_folds():
    assert S.score("我们有二十三个人", "我们有23个人").errors == 0
    assert S.tokens("千问", "normalized") == ["千", "问"]          # a run not led by a digit or 十 stays a word
    assert S.score("GPT-6", "gpt 6").errors == 0
    assert S.tokens("百分之十四", "folded") == S.tokens("14%", "folded") == ["14"]
    assert S.tokens("三千五", "folded") == ["3500"]
    assert S.score("就是就是 advisor 那边", "就是 advisor 那边", "folded").errors == 0
    assert S.score("就是就是 advisor 那边", "就是 advisor 那边", "asrbench").errors == 2


def test_content_deletions():
    assert S.deletions("让让 designer 啊看一下", "designer 看", "asrbench") == {"filler": 1, "repeat": 2, "content": 2}


def test_paired_bootstrap():
    ref = [10, 20, 30, 40]
    assert S.paired_bootstrap(ref, [1, 2, 3, 4], [1, 2, 3, 4], 500) == (0.0, 0.0)
    lo, hi = S.paired_bootstrap(ref, [1, 2, 3, 4], [2, 4, 5, 6], 500)
    assert 0 < lo <= hi
    assert S.paired_bootstrap(ref, [1, 2, 3, 4], [2, 4, 5, 6], 500) == (lo, hi)   # seeded


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[profile]\ndata = "{data}"\n', encoding="utf-8")
    return cfg, data


def test_score_verb(profile, tmp_path, capsys):
    cfg, data = profile

    def take(i, split, lang, ref, tier, funasr, doubao):
        return {"id": f"dir:t{i}", "split": {"tag": split}, "lang": {"tag": lang},
                "reference": {"text": ref, "tier": tier},
                "outputs": [{"engine": "funasr", "kind": "decoded", "path": "whole", "text_raw": funasr, "text": funasr},
                            {"engine": "doubao", "kind": "decoded", "path": "whole", "text": doubao}]}

    record.merge(data, [
        take(1, "dev", "zh", "今天天气很好。", "reviewed", "今天天汽很好", "今天天气很好"),
        take(2, "dev", "mixed", "我们用 Zephyr 部署", "label", "我们用 zephyr 布署", "我们用 Zephyr 部署。"),
        take(3, "heldout", "en", "the quick brown fox", "reviewed", "the quick brown box", "the quick brown fox"),
        take(4, "dev", "zh", "只有一个引擎说的", "consensus", "只有一个引擎说的", "只有一个引擎说的"),
        {"id": "dir:t5", "outputs": [{"engine": "funasr", "text": "没有参考"}]},
    ])
    out = tmp_path / "cells.json"
    assert cli.main(["--config", str(cfg), "score", "--resamples", "200", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "3 takes with a reference of tier reviewed or above" in text
    assert "Skipped: 1 takes below the tier" in text
    cells = json.loads(out.read_text(encoding="utf-8"))
    f = cells["funasr decoded/whole|text|normalized|all|all"]
    assert (f["takes"], f["ref"], f["errors"], f["exact"]) == (3, 16, 3, 0)
    assert cells["funasr decoded/whole|text|normalized|dev|zh"]["rate"] == pytest.approx(1 / 6)
    assert cells["doubao decoded/whole|text|normalized|all|all"]["errors"] == 0
    assert "doubao decoded/whole|text_raw|normalized|all|all" not in cells    # a field the output lacks
    assert cells["doubao decoded/whole|text|verbatim|dev|all"]["punct_err"] == 2
    assert "| doubao decoded/whole | funasr decoded/whole | all | 3 |" in text   # the pair table


def test_an_edit_tier_take_is_scored_only_when_asked(profile, tmp_path, capsys):
    cfg, data = profile
    take = lambda i, tier: {"id": f"dir:e{i}", "split": {"tag": "dev"}, "lang": {"tag": "zh"},
                            "reference": {"text": "今天天气很好", "tier": tier},
                            "outputs": [{"engine": "funasr", "kind": "decoded", "path": "whole", "text": "今天天汽很好"}]}
    record.merge(data, [take(1, "reviewed"), take(2, "edit"), take(3, "consensus")])
    args = ["--config", str(cfg), "score", "--mode", "normalized", "--resamples", "50"]
    assert cli.main(args) == 0
    assert "1 takes with a reference of tier reviewed or above" in capsys.readouterr().out
    assert cli.main(args + ["--tier", "edit"]) == 0
    assert "2 takes with a reference of tier edit or above" in capsys.readouterr().out


def test_an_engine_on_two_decode_paths_gets_its_overall_row(profile, tmp_path, capsys):
    cfg, data = profile

    def take(i, ref, path, doubao, funasr):
        return {"id": f"dir:p{i}", "split": {"tag": "dev"}, "lang": {"tag": "zh"},
                "reference": {"text": ref, "tier": "reviewed"},
                "outputs": [{"engine": "doubao", "kind": "recorded", "path": path, "text": doubao},
                            {"engine": "funasr", "kind": "recorded", "path": "whole", "text": funasr}]}

    record.merge(data, [take(1, "今天天气很好", "whole", "今天天汽很好", "今天天气很好"),
                        take(2, "我们明天上午十点开会", "chunked", "我们明天上午十点开开会吧", "我们明天上午十点开会")])
    out = tmp_path / "cells.json"
    assert cli.main(["--config", str(cfg), "score", "--mode", "normalized", "--resamples", "50",
                     "--json", str(out)]) == 0
    text = capsys.readouterr().out
    cells = json.loads(out.read_text(encoding="utf-8"))
    w, c, top = (cells[f"doubao recorded/{p}|text|normalized|all|all"] for p in ("whole", "chunked", "*"))
    assert (w["ref"], w["errors"], c["ref"], c["errors"]) == (6, 1, 10, 2)
    assert (top["takes"], top["ref"], top["errors"]) == (2, 16, 3)   # token-weighted: 3 / 16, not the mean of rates
    assert top["rate"] == pytest.approx(3 / 16)
    assert not any(k.startswith("funasr recorded/*") for k in cells)  # one path: no overall row repeating it
    rows = [ln.split(" | ")[0] for ln in text.splitlines() if ln.startswith("| doubao recorded/") and "| dev |" in ln]
    assert rows[:3] == ["| doubao recorded/*", "| doubao recorded/chunked", "| doubao recorded/whole"]
    assert "| doubao recorded/* | funasr recorded/whole |" not in text  # an overall pairs only with overalls


def test_score_by_device_class(profile, tmp_path, capsys):
    cfg, data = profile

    def take(i, cls, hyp):
        return {"id": f"dir:c{i}", "split": {"tag": "dev"}, "lang": {"tag": "zh"},
                "device": {"known": False, "class": cls}, "reference": {"text": "今天天气很好", "tier": "reviewed"},
                "outputs": [{"engine": "funasr", "kind": "decoded", "path": "whole", "text": hyp}]}

    record.merge(data, [take(1, "close-talk", "今天天气很好"), take(2, "far-field", "今天天汽很好"),
                        take(3, "far-field", "今天天气很好")])
    out = tmp_path / "cells.json"
    assert cli.main(["--config", str(cfg), "score", "--by", "class", "--mode", "normalized", "--resamples", "50",
                     "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Per device class, `text`, normalized" in text and "| output | split | close-talk | far-field |" in text
    cells = json.loads(out.read_text(encoding="utf-8"))
    assert cells["funasr decoded/whole|text|normalized|dev|close-talk"]["errors"] == 0
    assert cells["funasr decoded/whole|text|normalized|dev|far-field"]["rate"] == pytest.approx(1 / 12)
