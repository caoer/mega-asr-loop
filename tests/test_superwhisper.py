import os
import shutil
import time
from pathlib import Path

import pytest

from fakewav import write_wav
from mega_asr_loop import cli, select, split
from mega_asr_loop import config as C
from mega_asr_loop import record as R
from mega_asr_loop import sources as S
from mega_asr_loop.sources import superwhisper as SW

FIX = Path(__file__).resolve().parent / "fixtures" / "superwhisper"
EMPTY, NO_AUDIO, POST, DEVICE, SHORT, DATALESS = ("1767225600", "1767229200", "1767232800", "1767236400",
                                                  "1767312000", "1767315600")


@pytest.fixture(autouse=True)
def tz(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def rec(tmp_path, monkeypatch):
    """The six-take fixture: an empty folder, one without WAV, generated WAVs, and one whose files are dataless."""
    d = tmp_path / "recordings"
    shutil.copytree(FIX, d)
    (d / EMPTY).mkdir()
    for f, s in ((POST, 3.0), (DEVICE, 2.0), (SHORT, 0.2), (DATALESS, 1.5)):
        write_wav(d / f / "output.wav", s)
    gone = {str(d / DATALESS / "meta.json"), str(d / DATALESS / "output.wav")}
    monkeypatch.setattr(SW, "dataless", lambda p: str(p) in gone)
    return d


def profile(tmp_path, d):
    p = tmp_path / "config.toml"
    p.write_text(f"[profile]\ndata = '{tmp_path / 'root'}'\n[[source]]\nkind = 'superwhisper'\npath = '{d}'\n")
    return C.load(p)


def read(tmp_path, d):
    cfg = profile(tmp_path, d)
    rows, notes = SW.rows(cfg["source"][0], cfg, {})
    return {r["id"]: r for r in rows}, notes, cfg


def test_every_flag(tmp_path, rec):
    rows, notes, _ = read(tmp_path, rec)
    assert list(rows) == [f"sw:{f}" for f in (NO_AUDIO, POST, DEVICE, SHORT, DATALESS)]  # the empty one skipped
    for r in rows.values():
        R.validate(r)
    assert notes[0].startswith("5 take folder(s); 1 empty folder(s) skipped")
    flags = {k.split(":")[1]: v["flags"] for k, v in rows.items()}
    assert flags == {NO_AUDIO: ["no-audio"], POST: [], DEVICE: [], SHORT: ["empty", "cancelled"], DATALESS: []}
    (rec / POST / "meta.json").write_text("{not json")
    (rec / DEVICE / "meta.json").unlink()
    rows, _, _ = read(tmp_path, rec)
    assert rows[f"sw:{POST}"]["flags"] == ["bad-meta"] and "outputs" not in rows[f"sw:{POST}"]
    assert rows[f"sw:{DEVICE}"]["flags"] == ["no-meta"]
    r = rows[f"sw:{SHORT}"]
    assert r["source"]["day"] == "2026-01-02" and r["source"]["recorded_at"] == "2026-01-02T00:00:00+00:00"
    assert r["source"]["duration_s"] == 0.2 and r["audio"]["dur_s"] == 0.2 and r["audio"]["resident"] is True


def test_a_folder_without_wav_keeps_its_labels(tmp_path, rec):
    cfg = profile(tmp_path, rec)
    S.ingest(cfg)
    root = cfg["profile"]["data"]
    t = R.load(root)[f"sw:{NO_AUDIO}"]
    assert t["source"]["wav"] is None and t["audio"]["error"].startswith("audio missing")
    assert t["outputs"][0]["text"] == "remind me to water the ferns"
    labs = [x for x in R.load_labels(root).values() if x["target"] == f"sw:{NO_AUDIO}"]
    assert len(labs) == 1
    lab = labs[0]
    assert (lab["tier"], lab["text"], lab["provenance"]["family"], lab["convention"]) == (
        "engine", "remind me to water the ferns", "whisper", "superwhisper/Ultra V3 Turbo/recorded")
    assert "reference" not in t  # an engine label never becomes the reference view
    n = len(R.load_labels(root))
    assert n == 3  # every take with raw text: not the empty one, not the unread dataless one
    S.ingest(cfg)
    assert len(R.load_labels(root)) == n  # a rerun is a no-op


def test_postprocessed_only_when_it_differs(tmp_path, rec):
    rows, _, _ = read(tmp_path, rec)
    outs = rows[f"sw:{POST}"]["outputs"]
    assert [(o["path"], o.get("postprocessed", False), o["text"]) for o in outs] == [
        (None, False, "um so the parser should uh skip blank lines"),
        ("result", True, "Um, so the parser should, uh, skip blank lines."),
        ("llmResult", True, "The parser should skip blank lines.")]
    raw = outs[0]
    assert (raw["engine"], raw["model"], raw["kind"], raw["mode"], raw["family"]) == (
        "superwhisper", "Ultra (Cloud)", "recorded", "lockin (Custom)", "whisper")
    assert raw["timing"] == [{"start": 0.0, "end": 1.5, "text": "um so the parser"},
                             {"start": 1.5, "end": 2.9, "text": "should uh skip blank lines"}]
    assert [o["path"] for o in rows[f"sw:{DEVICE}"]["outputs"]] == [None]  # result == rawResult, no llmResult
    rewrites = rows[f"sw:{POST}"]  # a rewrite never votes
    assert select.voters(rewrites, {"superwhisper": "whisper"}) == {"whisper": raw["text"]}


def test_the_device_is_parsed(tmp_path, rec):
    rows, _, _ = read(tmp_path, rec)
    assert rows[f"sw:{DEVICE}"]["device"] == {
        "known": True, "name": "Acme Desk Display", "uid": "AppleUSBAudioEngine:Acme Inc.:Acme Desk Display:00000001:6",
        "record": "superwhisper meta", "raw": "AppleUSBAudioEngine:Acme Inc.:Acme Desk Display:00000001:6"}
    assert rows[f"sw:{POST}"]["device"] == {"known": False}
    assert SW.device("Desk Mic (BuiltInMicrophoneDevice)")[
        "name"] == "Desk Mic" and SW.device("Desk Mic (BuiltInMicrophoneDevice)")["uid"] == "BuiltInMicrophoneDevice"


def test_a_dataless_meta_is_counted_not_read(tmp_path, rec, monkeypatch):
    seen = []
    real = SW._read_meta
    monkeypatch.setattr(SW, "_read_meta", lambda p: seen.append(p) or real(p))
    rows, notes, _ = read(tmp_path, rec)
    r = rows[f"sw:{DATALESS}"]
    assert str(rec / DATALESS / "meta.json") not in seen and len(seen) == 4
    assert "outputs" not in r and r["source"]["meta_resident"] is False and r["device"] == {"known": False}
    assert r["audio"]["resident"] is False and r["source"]["wav"] is None and r["audio"]["error"].startswith(
        "audio dataless")
    assert r["source"]["recorded_at"] == "2026-01-02T01:00:00+00:00"  # the folder name, no read needed
    assert "dataless (in iCloud, not read): 1 meta.json, 1 output.wav" in notes[1]


def test_materialize_refuses_without_yes_prints_bytes_and_points_at_the_copy(tmp_path, rec, capsys):
    cfg = profile(tmp_path, rec)
    S.ingest(cfg)
    cfgp = tmp_path / "config.toml"
    assert cli.main(["--config", str(cfgp), "inventory", "--no-quality", "--materialize"]) == 2
    out = capsys.readouterr().out
    wav = os.path.getsize(rec / DATALESS / "output.wav")
    meta = os.path.getsize(rec / DATALESS / "meta.json")
    total = sum(os.path.getsize(p) for p in rec.rglob("*") if p.is_file())
    assert f"4 output.wav and 5 meta.json to copy into {tmp_path / 'root' / 'audio' / 'sw'}: {total} bytes" in out
    assert f"{wav + meta} bytes" in out and "brctl evict" in out and "rerun with --yes" in out
    assert not (tmp_path / "root" / "audio").exists()
    before = R.load(cfg["profile"]["data"])[f"sw:{DATALESS}"]
    assert before["audio"]["resident"] is False

    assert cli.main(["--config", str(cfgp), "inventory", "--no-quality", "--materialize", "--yes"]) == 0
    assert "materialized 9, still dataless 0" in capsys.readouterr().out
    copy = tmp_path / "root" / "audio" / "sw" / DATALESS / "output.wav"
    assert (copy.stat().st_mode & 0o777) == 0o600 and (copy.parent.stat().st_mode & 0o777) == 0o700
    t = R.load(cfg["profile"]["data"])[f"sw:{DATALESS}"]
    assert t["source"]["wav"] == str(copy) and t["source"]["files"]["wav"] == str(rec / DATALESS / "output.wav")
    assert t["audio"]["resident"] is True and t["audio"]["error"] is None and t["audio"]["dur_s"] == 1.5
    assert t["source"]["meta_resident"] is True and t["outputs"][0]["text"] == "this text is in the cloud only"
    assert SW.plan(cfg["source"][0], cfg) == []  # a rerun copies nothing
    shutil.rmtree(rec / POST)  # the source may be evicted or gone: the copy still reads
    rows, _, _ = read(tmp_path, rec)
    assert rows[f"sw:{POST}"]["source"]["wav"].startswith(str(tmp_path / "root"))


def test_split_is_by_day_under_its_own_salt(tmp_path, rec):
    cfg = profile(tmp_path, rec)
    assert split.params(cfg, "superwhisper") == ("v1", 0.20)
    cfg["split"]["salt_superwhisper"] = "sw-v1"
    got = split.assign([{"id": f"sw:{f}", "source": {"kind": "superwhisper", "day": d}}
                        for f, d in ((POST, "2026-01-01"), (DEVICE, "2026-01-01"), (SHORT, "2026-01-02"))], cfg)
    assert {v["rule"] for v in got.values()} == {"day/sw-v1/0.2"}
    assert got[f"sw:{POST}"]["tag"] == got[f"sw:{DEVICE}"]["tag"]  # one day, one side


def test_a_stalled_download_times_out_and_a_rerun_resumes(tmp_path, rec, monkeypatch):
    cfg = profile(tmp_path, rec)
    monkeypatch.setattr(SW, "_COPY", "import time; time.sleep(30)")
    lines = []
    res = SW.materialize(cfg, yes=True, out=lines.append, timeout=0.3)
    assert res["materialized"] == 0 and res["still_dataless"] == 2
    assert "materialized 0, still dataless 2, failed 9" in lines
    assert not list((tmp_path / "root" / "audio" / "sw").rglob("*.part"))
    monkeypatch.undo()
    monkeypatch.setattr(SW, "dataless", lambda p: False)
    assert SW.materialize(cfg, yes=True, out=lines.append)["materialized"] == 9
