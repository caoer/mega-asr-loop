import pytest

from mega_asr_loop import lang as L


@pytest.mark.parametrize("text, tag, ratio", [
    ("帮我看一下 Zephyr 的部署", "mixed", 0.111),
    ("今天下午开会", "zh", 0.0),
    ("ship the Zephyr build", "en", 1.0),
    ("嗯。", "zh", 0.0),
    ("", "none", None),
    ("123 ？", "none", None),
])
def test_tag_text(text, tag, ratio):
    assert L.tag_text(text) == {"tag": tag, "latin_ratio": ratio}


def out(text, engine="e", kind="recorded", **kw):
    return {"engine": engine, "model": "m", "kind": kind, "path": "whole", "config_sha": None, "text": text, **kw}


def test_reference_wins():
    row = {"id": "mv:1", "reference": {"text": "部署 Zephyr"}, "outputs": [out("deploy it")]}
    assert L.tag_row(row) == {"tag": "mixed", "latin_ratio": 0.333, "source": "reference", "rule": L.RULE}


def test_majority_of_outputs_and_tie_to_the_earliest_recorded():
    row = {"id": "sp:1", "outputs": [out("please translate", "gpt"), out("请翻译一下", "a"), out("请翻译", "b")]}
    assert L.tag_row(row)["tag"] == "zh" and L.tag_row(row)["source"] == "majority of 3 outputs"
    tie = {"id": "mv:1", "outputs": [out("你好", "funasr", kind="decoded"), out("hello", "label")]}
    assert L.tag_row(tie)["tag"] == "en"  # recorded before decoded


def test_single_output_names_its_engine_and_empty_is_none():
    assert L.tag_row({"id": "mv:1", "outputs": [out("你好 Alex", "doubao")]})["source"] == "doubao"
    assert L.tag_row({"id": "mv:1", "outputs": [out(""), out("x", error="timeout")]}) == \
        {"tag": "none", "latin_ratio": None, "source": "no text", "rule": L.RULE}
