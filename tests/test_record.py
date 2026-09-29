import json
import re
import stat

import pytest

from mega_asr_loop import record as R


def row(i, **kw):
    return {"id": f"mv:2026010{i}-120000", **kw}


def test_merge_keeps_fields_a_rerun_did_not_touch(tmp_path):
    first = row(1, audio={"dur_s": 3.2, "sr": 16000, "sha256": "ab"},
                device={"known": False},
                quality={"snr_db": 12.0, "srmr": 2.1, "method": "q1"},
                outputs=[{"engine": "funasr", "model": "nano", "kind": "recorded", "path": "whole",
                          "config_sha": None, "text": "你好 world"}],
                flags=["mic-test"])
    assert R.merge(tmp_path, [first, row(2, audio={"dur_s": 1.0})]) == {"added": 2, "updated": 0, "total": 2}

    rerun = row(1, quality={"snr_db": 12.5},
                outputs=[{"engine": "funasr", "model": "nano", "kind": "recorded", "path": "whole",
                          "config_sha": None, "latency_ms": 310},
                         {"engine": "doubao", "model": "seed-asr-2", "kind": "decoded", "path": "whole",
                          "config_sha": "c1", "text": "你好，world。"}],
                flags=["after-snapshot", "mic-test"], lang={"tag": "mixed"})
    assert R.merge(tmp_path, [rerun, row(3)]) == {"added": 1, "updated": 1, "total": 3}

    rows = R.load(tmp_path)
    assert list(rows) == ["mv:20260101-120000", "mv:20260102-120000", "mv:20260103-120000"]
    got = rows["mv:20260101-120000"]
    assert got["audio"] == {"dur_s": 3.2, "sr": 16000, "sha256": "ab"}
    assert got["device"] == {"known": False}
    assert got["quality"] == {"snr_db": 12.5, "srmr": 2.1, "method": "q1"}
    assert got["lang"] == {"tag": "mixed"}
    assert got["outputs"] == [
        {"engine": "funasr", "model": "nano", "kind": "recorded", "path": "whole", "config_sha": None,
         "text": "你好 world", "latency_ms": 310},
        {"engine": "doubao", "model": "seed-asr-2", "kind": "decoded", "path": "whole", "config_sha": "c1",
         "text": "你好，world。"},
    ]
    assert got["flags"] == ["mic-test", "after-snapshot"]
    assert rows["mv:20260102-120000"] == {**row(2, audio={"dur_s": 1.0}), "v": 2}


def test_a_reference_is_never_replaced_by_a_weaker_tier(tmp_path):
    ref = lambda text, tier: {"text": text, "uncertain": [], "tier": tier}
    R.merge(tmp_path, [row(1, reference=ref("Zephyr 布署好了", "edit")), row(2, reference=ref("我说的", "label"))])
    R.merge(tmp_path, [row(1, reference=ref("Zephyr 部署好了吗", "reviewed")),
                       row(2, reference=ref("注释者读的", "reviewed"))])
    R.merge(tmp_path, [row(1, reference=ref("Zephyr 布署好了", "edit"))])  # the source's rerun
    got = R.load(tmp_path)
    assert got[row(1)["id"]]["reference"] == ref("Zephyr 部署好了吗", "reviewed")
    assert got[row(2)["id"]]["reference"] == ref("我说的", "label")


def test_identical_rerun_updates_nothing(tmp_path):
    r = row(1, audio={"dur_s": 2.0})
    R.merge(tmp_path, [r])
    before = R.path(tmp_path).read_bytes()
    assert R.merge(tmp_path, [r]) == {"added": 0, "updated": 0, "total": 1}
    assert R.path(tmp_path).read_bytes() == before


def test_store_is_jsonl_mode_600(tmp_path):
    R.merge(tmp_path, [{"id": "sp:6f1c-uuid", "audio": {"dur_s": 1.5}}, {"id": "dir:20260301 standup"}])
    p = R.path(tmp_path)
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert [json.loads(line)["id"] for line in p.read_text().splitlines()] == ["sp:6f1c-uuid", "dir:20260301 standup"]
    assert sorted(f.name for f in tmp_path.iterdir()) == ["dataset.json", "takes.jsonl", "takes.jsonl.lock"]  # no temp
    assert json.loads((tmp_path / "dataset.json").read_text())["schema"] == 2  # a fresh root is born schema 2


@pytest.mark.parametrize("bad, msg", [
    ({"id": "take-1"}, "take id must be"),
    ({"id": "mv:1", "qualty": {}}, "unknown field(s) qualty"),
    ({"id": "mv:1", "outputs": {"engine": "x"}}, "outputs must be a list"),
    ({"id": "mv:1", "flags": "empty"}, "flags must be a list"),
])
def test_bad_rows_refused_before_writing(tmp_path, bad, msg):
    with pytest.raises(R.RecordError, match=re.escape(msg)):
        R.merge(tmp_path, [row(1), bad])
    assert R.load(tmp_path) == {}


def test_corrupt_store_names_the_line(tmp_path):
    R.merge(tmp_path, [])
    R.path(tmp_path).write_text('{"id": "mv:1", "v": 2}\n{"id": "mv:1", "v": 2}\n')
    with pytest.raises(R.RecordError, match=r"takes.jsonl:2: duplicate id mv:1"):
        R.load(tmp_path)
