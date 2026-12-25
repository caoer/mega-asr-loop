import datetime
import json
import os
import shutil
import struct
import time
from pathlib import Path

import pytest

from fakewav import write_wav
from mega_asr_loop import config as C
from mega_asr_loop import devices, export, inventory, predict, report
from mega_asr_loop import record as R
from mega_asr_loop import sources as S
from mega_asr_loop.sources import folder, link, megavoice, spokenly

FIX = Path(__file__).resolve().parent / "fixtures"
SP = "sp:0A1B2C3D-0000-4000-8000-00000000000"


@pytest.fixture(autouse=True)
def tz(monkeypatch):
    """The fixtures' take stamps are local times in UTC+8; their transcripts are UTC."""
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def data(tmp_path):
    """The fixtures copied, with their WAVs generated."""
    d = tmp_path / "fx"
    shutil.copytree(FIX, d)
    u = d / "store-megavoice" / "utterances"
    for stamp, s in (("20260301-091500", 4.0), ("20260301-093000", 3.5), ("20260302-101500", 6.0),
                     ("20260302-110000", 0.5)):
        write_wav(u / f"{stamp}.wav", s)
    h = d / "history-spokenly"
    write_wav(h / "2026-03-01" / "0A1B2C3D-0000-4000-8000-000000000001.wav", 3.0)
    write_wav(h / "2026-03-01" / "0A1B2C3D-0000-4000-8000-000000000002.wav", 1.0, amp=0.0)
    write_wav(h / "2026-03-02" / "0A1B2C3D-0000-4000-8000-000000000003.wav", 2.0)
    f = d / "folder"
    write_wav(f / "20260303-standup.wav", 2.0)
    write_wav(f / "20260304-093000 notes.wav", 1.5, sr=44100, channels=2)
    (f / "sub").mkdir()
    write_wav(f / "sub" / "voice memo.wav", 1.0)
    return d


def profile(tmp_path, d, transcripts=True):
    mv = d / "store-megavoice"
    text = (f"[profile]\ndata = '{tmp_path / 'root'}'\n"
            f"[[source]]\nkind = 'megavoice'\nstore = '{mv / 'utterances'}'\nlog = '{mv / 'megavoice.log'}'\n"
            + (f"transcripts = ['{mv / 'transcripts'}']\n" if transcripts else "")
            + f"[[source]]\nkind = 'spokenly'\nhistory = '{d / 'history-spokenly'}'\n"
            f"[[source]]\nkind = 'folder'\npath = '{d / 'folder'}'\ntext = true\n")
    p = tmp_path / "config.toml"
    p.write_text(text)
    return C.load(p)


def megavoice_rows(tmp_path, d, **kw):
    cfg = profile(tmp_path, d, **kw)
    rows, notes = megavoice.rows(cfg["source"][0], cfg, {}, workers=1)
    return {r["id"]: r for r in rows}, notes


def test_megavoice_every_field(tmp_path, data):
    rows, notes = megavoice_rows(tmp_path, data)
    assert notes == []
    assert list(rows) == ["mv:20260301-091500", "mv:20260301-093000", "mv:20260302-101500", "mv:20260302-110000"]
    for r in rows.values():
        R.validate(r)
    r1 = rows["mv:20260301-091500"]
    u = data / "store-megavoice" / "utterances"
    assert r1["source"] == {"kind": "megavoice", "wav": str(u / "20260301-091500.wav"), "day": "2026-03-01",
                            "recorded_at": "2026-03-01T09:15:00+08:00",
                            "files": {k: str(u / f"20260301-091500{e}") for k, e in
                                      (("wav", ".wav"), ("txt", ".txt"), ("raw", ".raw.txt"),
                                       ("input", ".input.json"))}}
    assert r1["audio"]["dur_s"] == 4.0 and r1["audio"]["sr"] == 16000 and r1["audio"]["channels"] == 1
    assert len(r1["audio"]["sha256"]) == 64
    assert r1["context"]["target"] == "Terminal"
    assert r1["outputs"] == [{"engine": "funasr", "model": "qwen3-0.6b-q8_0.gguf", "kind": "recorded", "path": None,
                              "config_sha": None, "text": "把 Nimbus 的部署脚本改一下",
                              "text_raw": "把 nimbus 的部署脚本改一下", "delivered": True}]
    assert "reference" not in r1  # labelled, then cleared; linked unedited
    assert r1["flags"] == []


def test_megavoice_device_is_the_input_record_the_log_or_unknown(tmp_path, data):
    rows, _ = megavoice_rows(tmp_path, data)
    assert rows["mv:20260301-091500"]["device"] == {
        "source": "local", "name": "Studio Mic Pro", "uid": "AppleUSBAudioEngine:Acme:StudioMic:1234:1",
        "transport": "usb", "channel": 0, "known": True}  # .input.json wins over the log's "from Studio Mic Pro"
    assert rows["mv:20260301-093000"]["device"] == {"source": "ssh", "host": "alex@studio-box", "pcm": "hw:1,0",
                                                    "channel": 1, "known": True}
    assert rows["mv:20260302-101500"]["device"]["source"] == "remote"
    assert rows["mv:20260302-110000"]["device"] == {"known": False}  # neither record: unknown, not guessed
    (data / "store-megavoice" / "utterances" / "20260302-101500.input.json").unlink()
    rows, _ = megavoice_rows(tmp_path, data)
    dev = rows["mv:20260302-101500"]["device"]  # an older take: the log's `from <dev>` is its record
    assert dev == {"name": "remote mic meeting-room", "record": "serve log", "known": True}
    assert devices.is_known(dev) and devices.derive({"device": dev}, (), {"remote mic meeting-room": "far-field"})[
        "class"] == "far-field"
    assert report.device_label({"device": dev}) == "remote mic meeting-room (serve log)"


def test_megavoice_engine_of_a_serve_start_that_names_none(tmp_path):
    log = tmp_path / "megavoice.log"
    log.write_text("2026/03/01 09:00:00.000000 serve: pid 11, /Applications/MegaVoice.app, tap key right_shift\n"
                   "2026/03/01 10:00:00.000000 serve: pid 12, /Applications/MegaVoice.app, tap key right_shift\n"
                   "2026/03/01 10:00:00.100000 serve: asr doubao (wss://asr.example.com/api, two-pass true)\n"
                   "2026/03/01 10:00:00.200000 serve: asr funasr resident (llm /opt/m/qwen3-0.6b-q8_0.gguf, gpu 0)\n")
    _, timeline = megavoice.read_log(log)
    at = lambda h: megavoice.in_force(timeline, datetime.datetime(2026, 3, 1, h, 30))  # noqa: E731
    assert at(8) == (None, None)  # before any serve start in the log: unknown
    assert at(9) == ("funasr", None)  # a build that logged no engine: FunASR was megavoice's only one
    assert at(10) == ("doubao", "qwen3-0.6b-q8_0.gguf")  # the start's own lines win


def test_megavoice_compare_record_labels_and_log(tmp_path, data):
    rows, _ = megavoice_rows(tmp_path, data)
    r2 = rows["mv:20260301-093000"]
    assert [(o["engine"], o["model"], o["delivered"], o["latency_ms"]) for o in r2["outputs"]] == [
        ("doubao", None, True, 420), ("funasr", "qwen3-0.6b-q8_0.gguf", False, 910)]
    assert r2["outputs"][0]["text_raw"] == "请把orbitly的日志级别调成debug。"
    assert r2["reference"]["tier"] == "label" and r2["reference"]["text"] == "请把 Orbitly 的日志级别调成 debug"
    assert r2["source"]["label_note"] == "product name is Orbitly"
    assert r2["context"]["target"] == "Claude Code"
    r3 = rows["mv:20260302-101500"]
    assert r3["outputs"][0]["model"] == "lora-run3.gguf"  # the serve start in force at the take
    r4 = rows["mv:20260302-110000"]
    assert r4["flags"] == ["cancelled", "empty"] and r4["context"]["target"] == "Notes"


def test_megavoice_link_exact_enqueue_and_edited(tmp_path, data):
    rows, _ = megavoice_rows(tmp_path, data)
    c1 = rows["mv:20260301-091500"]["context"]
    assert c1["link"]["status"] == "matched" and c1["link"]["kind"] == "exact"
    assert c1["link"]["uuid"] == "u1" and c1["link"]["prompt_source"] == "typed"  # not the meta or tool-result copy
    assert c1["edited"] is False and c1["link"]["whole_turn"] is True
    assert c1["prev_turn"] == "The deploy script lives in ops/deploy.sh."
    c2 = rows["mv:20260301-093000"]["context"]
    assert (c2["link"]["kind"], c2["link"]["prompt_source"], c2["edited"]) == ("exact", "enqueue", False)
    r3 = rows["mv:20260302-101500"]
    c3 = r3["context"]
    assert c3["link"]["kind"] == "fuzzy" and c3["link"]["uuid"] == "u3"  # the exact sidechain copy is not a human turn
    assert c3["edited"] is True and c3["link"]["lag_s"] == 59.0
    assert c3["sent_text"] == "明天下午三点和 Acme 团队开会，讨论 Q3 roadmap。"
    assert c3["prev_turn"] == "Want me to book the room for the Acme sync?"
    assert r3["reference"] == {"text": "明天下午三点和 Acme 团队开会，讨论 Q3 roadmap", "uncertain": [], "tier": "edit",
                               "convention": "user-edit", "batch": None, "reviewed": False, "agreement": None}
    assert rows["mv:20260302-110000"]["context"]["link"] == {"status": "no-text"}


def test_megavoice_without_transcripts_or_log(tmp_path, data):
    rows, _ = megavoice_rows(tmp_path, data, transcripts=False)
    assert "link" not in rows["mv:20260301-091500"]["context"]
    assert rows["mv:20260302-101500"].get("reference") is None  # tier edit only from a link
    os.unlink(data / "store-megavoice" / "megavoice.log")
    rows, notes = megavoice_rows(tmp_path, data, transcripts=False)
    assert notes == [f"log not found: {data / 'store-megavoice' / 'megavoice.log'}"]
    assert rows["mv:20260301-091500"]["outputs"][0]["engine"] == "unknown"
    assert rows["mv:20260301-093000"]["outputs"][0]["engine"] == "doubao"  # the compare record still names it


EV = "20200504-"  # tests/fixtures/store-megavoice/events: one take per final state, each with its record


@pytest.fixture
def events_store(tmp_path):
    """The record fixture copied, with its WAVs generated, and a profile reading it."""
    d = tmp_path / "ev"
    shutil.copytree(FIX / "store-megavoice" / "events", d)
    stamps = {p.name.split(".")[0] for p in (d / "utterances").iterdir()}
    for stamp in stamps:
        write_wav(d / "utterances" / f"{stamp}.wav", 1.0)
    p = tmp_path / "config.toml"
    p.write_text(f"[profile]\ndata = '{tmp_path / 'root'}'\n"
                 f"[[source]]\nkind = 'megavoice'\nstore = '{d / 'utterances'}'\nlog = '{d / 'megavoice.log'}'\n")
    return d, C.load(p)


def event_rows(events_store):
    d, cfg = events_store
    rows, notes = megavoice.rows(cfg["source"][0], cfg, {}, workers=1)
    return {r["id"][len("mv:" + EV):]: r for r in rows}, notes


def outcome(stop, delivered, held, resends=0):
    return {"stop": stop, "delivered": delivered, "held": held, "resends": resends}


def test_megavoice_record_every_event_kind_lands_in_context_events(events_store):
    rows, notes = event_rows(events_store)
    assert notes == [f"mv:{EV}103000: 1 unreadable line(s) in its record, skipped"]
    u = events_store[0] / "utterances"
    for t, r in rows.items():
        R.validate(r)
        if t != "104000":
            lines = (u / f"{EV}{t}.events.jsonl").read_text(encoding="utf-8").splitlines()
            assert r["context"]["events"] == [json.loads(x) for x in lines[:3 if t == "103000" else None]]
            assert r["source"]["files"]["events"] == str(u / f"{EV}{t}.events.jsonl")
    kinds = {e["ev"] for r in rows.values() for e in r["context"].get("events", [])}
    assert kinds == {"start", "mic_live", "no_signal", "backup_on", "stop", "send_on", "text", "hold", "deliver",
                     "recover", "retranscribe", "seen", "doubao_filter", "input_changed"}
    got = {t: (r["context"].get("outcome"), r["flags"]) for t, r in rows.items()}
    assert got == {
        "090000": (outcome("tap", True, None), []),  # sent
        "091000": (outcome("tap", True, None), []),  # pasted
        "092000": (outcome("cancel", False, "cancelled"), ["cancelled"]),
        "093000": (outcome("cancel", True, None, 1), ["cancelled", "resent"]),
        "094000": (outcome("tap", False, "empty"), ["empty"]),
        "095000": (outcome("tap", False, "deliver_failed"), ["deliver-failed"]),
        "100000": (outcome("tap", False, "asr_failed"), []),
        "101000": (outcome(None, False, "interrupted"), ["recovered"]),
        "102000": (outcome("auto", False, "incomplete"), []),
        "103000": (outcome("tap", False, None), []),  # torn before its delivery: still transcribing
        "104000": (None, ["cancelled"]),  # no record
    }
    # context.target stays the string megavoice logs; a take the log does not name takes it from the start line
    assert rows["090000"]["context"]["target"] == "herdr pane p-3"
    assert rows["091000"]["context"]["target"] == 'Notes (com.example.notes) "Groceries"'
    assert rows["101000"]["outputs"][0]["engine"] == "funasr"


def test_megavoice_torn_record_reads_up_to_the_torn_line(events_store):
    rows, _ = event_rows(events_store)
    r = rows["103000"]
    assert [e["ev"] for e in r["context"]["events"]] == ["start", "stop", "text"]
    assert r["outputs"][0]["text"] == "晚饭做了番茄炒蛋。"


def test_megavoice_cancelled_then_resent_is_exported(events_store):
    rows, _ = event_rows(events_store)
    resent, held = rows["093000"], rows["092000"]
    for r in (resent, held):
        r.update(split={"tag": "dev"}, reference={"text": "春天的公园开满了花。", "tier": "label"})
    assert "cancelled" in resent["flags"] and "resent" in resent["flags"]
    assert export.why_not(resent, "any") is None and predict.eligible(resent, "label") and report.has_text(resent)
    assert export.why_not(held, "any") == "cancelled" and not predict.eligible(held, "label")
    assert not report.has_text(held)


def test_megavoice_inventory_does_not_count_a_resent_take_cancelled(events_store):
    rows, _ = event_rows(events_store)
    md = report.inventory_md(rows.values())
    head = next(x for x in md.splitlines() if x.startswith("| Source |")).split(" | ")
    line = next(x for x in md.splitlines() if x.startswith("| megavoice |")).split(" | ")
    # 092000 (held) and 104000 (logged cancel, no record); 093000 was cancelled and then resent
    assert line[head.index("Cancelled")] == "2"


def test_megavoice_resend_after_its_own_incomplete_delivery_is_resent(events_store):
    d, _ = events_store
    with open(d / "utterances" / f"{EV}102000.events.jsonl", "a", encoding="utf-8") as f:
        f.write('{"v":1,"at":"2020-05-04T10:21:30.000+08:00","ev":"deliver","n":1,"via":"hotkey",'
                '"target":{"kind":"clipboard"},"ok":true,"chars":30,"submit":"none","source":"delivered"}\n')
    rows, _ = event_rows(events_store)
    r = rows["102000"]
    assert r["context"]["outcome"] == outcome("auto", True, None, 1)
    assert r["flags"] == ["resent"]


def test_megavoice_log_target_line_wins_over_the_record_start_target(events_store):
    d, _ = events_store
    log = d / "megavoice.log"
    rec = "2020/05/04 09:10:00.000100 session: recording 20200504-091000 from Desk Mic\n"
    locked = ('2020/05/04 09:10:00.150000 session: 20200504-091000: target locked: '
              'Notes (com.example.notes) "Shopping list", 150 ms after the tap\n')
    text = log.read_text(encoding="utf-8")
    assert text.count(rec) == 1
    log.write_text(text.replace(rec, rec + locked), encoding="utf-8")
    rows, _ = event_rows(events_store)
    # the record's start line names the window "Groceries"; the log's two-line form names what megavoice locked
    assert rows["091000"]["context"]["events"][0]["target"]["title"] == "Groceries"
    assert rows["091000"]["context"]["target"] == 'Notes (com.example.notes) "Shopping list"'


def test_megavoice_rerun_after_a_resend_replaces_the_outcome_whole(events_store):
    d, cfg = events_store
    S.ingest(cfg, workers=1)
    rid = f"mv:{EV}092000"
    before = R.load(cfg["profile"]["data"])[rid]
    assert before["context"]["outcome"] == outcome("cancel", False, "cancelled")
    with open(d / "utterances" / f"{EV}092000.events.jsonl", "a", encoding="utf-8") as f:
        f.write('{"v":1,"at":"2020-05-04T09:25:00.000+08:00","ev":"deliver","n":1,"via":"page",'
                '"target":{"kind":"clipboard"},"ok":true,"chars":12,"submit":"none","source":"delivered"}\n')
    S.ingest(cfg, workers=1)
    after = R.load(cfg["profile"]["data"])[rid]
    assert after["context"]["outcome"] == outcome("cancel", True, None, 1)
    assert [e["ev"] for e in after["context"]["events"]] == ["start", "stop", "hold", "text", "deliver"]
    assert after["flags"] == ["cancelled", "resent"]


def test_megavoice_retranscribe_is_a_recorded_output_of_its_own(events_store):
    d, cfg = events_store
    rows, _ = event_rows(events_store)
    re1 = {"engine": "doubao", "model": "bigmodel", "kind": "recorded", "path": "retranscribe", "config_sha": None,
           "text": "春天的公园开满了花。", "text_raw": "春天的公园开满了花。", "latency_ms": 620, "error": None,
           "at": "2020-05-04T09:32:00.000+08:00", "delivered": False}
    assert [o["path"] for o in rows["093000"]["outputs"]] == [None, "retranscribe"]
    assert rows["093000"]["outputs"][1] == re1
    S.ingest(cfg, workers=1)
    with open(d / "utterances" / f"{EV}093000.events.jsonl", "a", encoding="utf-8") as f:
        f.write('{"v":1,"at":"2020-05-04T09:40:00.000+08:00","ev":"retranscribe","n":2,"engine":"doubao",'
                '"model":"bigmodel","latency_ms":700,"err":"connection reset"}\n')
    S.ingest(cfg, workers=1)
    outs = R.load(cfg["profile"]["data"])[f"mv:{EV}093000"]["outputs"]
    assert [o["path"] for o in outs] == [None, "retranscribe", "retranscribe 2"] and outs[1] == re1
    assert outs[2]["error"] == "connection reset" and outs[2]["text"] is None


def test_megavoice_take_without_a_record_reads_as_today(events_store):
    rows, _ = event_rows(events_store)
    r = rows["104000"]
    assert r["context"] == {"target": "Notes"} and r["flags"] == ["cancelled"]
    assert "events" not in r["source"]["files"] and r["device"] == {"name": "Desk Mic", "record": "serve log",
                                                                    "known": True}


def test_spokenly(tmp_path, data):
    cfg = profile(tmp_path, data)
    got, notes = spokenly.rows(cfg["source"][1], cfg, {})
    rows = {r["id"]: r for r in got}
    assert notes == ["1 file or meeting transcription(s) skipped"]
    assert list(rows) == [SP + "1", SP + "2", SP + "3"]
    for r in rows.values():
        R.validate(r)
        assert r["device"] == {"known": False}
    a = rows[SP + "1"]
    assert a["source"]["day"] == "2026-03-01" and a["source"]["created"] == "2026-03-01T09:00:05+08:00"
    assert a["source"]["recorded_at"] == "2026-03-01T09:00:02+08:00"  # created is the clip's end
    assert a["source"]["usable"] is True and a["source"]["text_post"] == "Hello Orbitly team, 今天发版。"
    assert a["outputs"] == [{"engine": "spokenly", "model": "soniox-stt", "kind": "recorded", "path": None,
                             "config_sha": None, "text": "Hello Orbitly team,今天发版", "text_raw": "Hello Orbitly team,今天发版"}]
    assert a["audio"]["dur_s"] == 3.0 and a["flags"] == []
    b = rows[SP + "2"]
    assert b["flags"] == ["cancelled"] and "outputs" not in b and b["source"]["voiced_s"] == 0.0
    c = rows[SP + "3"]
    assert c["flags"] == ["duration-mismatch"] and c["audio"]["dur_s"] == 2.0
    assert c["source"]["duration_claimed_s"] == 7200.0


def test_folder(tmp_path, data):
    cfg = profile(tmp_path, data)
    got, notes = folder.rows(cfg["source"][2], cfg, {}, labels_are_truth=True)
    rows = {r["id"]: r for r in got}
    assert list(rows) == ["dir:20260303-standup", "dir:20260304-093000 notes", "dir:sub/voice memo"]
    s = rows["dir:20260303-standup"]
    assert s["source"]["day"] == "2026-03-03" and s["source"]["recorded_at"] is None
    assert s["source"]["wav"] == str(data / "folder" / "20260303-standup.wav")  # already 16 kHz mono: used as is
    assert s["outputs"][0]["text"] == "Standup: Nimbus deploy is green, Orbitly logs next."
    assert s["reference"]["tier"] == "label" and s["device"] == {"known": False}
    m = rows["dir:sub/voice memo"]
    assert m["source"]["day"] is None and "outputs" not in m and "reference" not in m
    n = rows["dir:20260304-093000 notes"]
    assert n["source"]["recorded_at"] == "2026-03-04T09:30:00+08:00"
    if not shutil.which("ffmpeg"):
        assert n["audio"]["error"].startswith("ffmpeg is not installed") and notes
        return
    assert notes == []
    conv = tmp_path / "root" / "audio" / "dir" / "20260304-093000 notes.wav"
    assert n["source"]["wav"] == str(conv)
    assert (n["audio"]["sr"], n["audio"]["channels"], n["audio"]["bits"]) == (16000, 1, 16)
    assert abs(n["audio"]["dur_s"] - 1.5) < 0.01


def test_ingest_merges_and_reruns_idempotently(tmp_path, data):
    cfg = profile(tmp_path, data)
    first = S.ingest(cfg, workers=1)
    assert [(s["kind"], s["rows"], s["added"]) for s in first] == [("megavoice", 4, 4), ("spokenly", 3, 3),
                                                                  ("folder", 3, 3)]
    store = R.load(cfg["profile"]["data"])
    assert len(store) == 10
    again = S.ingest(cfg, workers=1)
    assert [(s["added"], s["updated"]) for s in again] == [(0, 0)] * 3
    write_wav(data / "folder" / "20260305 retro.wav", 1.0)  # a new recording is added, nothing else moves
    third = S.ingest(cfg, workers=1)
    assert [(s["added"], s["updated"]) for s in third] == [(0, 0), (0, 0), (1, 0)]
    assert R.load(cfg["profile"]["data"])["dir:20260305 retro"]["source"]["day"] == "2026-03-05"


def test_ingest_skips_a_missing_source_and_goes_on(tmp_path, data):
    cfg = profile(tmp_path, data)
    shutil.rmtree(data / "history-spokenly")
    out = S.ingest(cfg, workers=1)
    assert out[1]["rows"] == 0 and out[1]["notes"] == [f"history not found: {data / 'history-spokenly'}"]
    assert out[0]["rows"] == 4 and out[2]["rows"] == 3


def test_audio_facts_survive_bad_files(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    assert S.audio_facts(str(empty))["error"].startswith("audio unreadable")
    cut = tmp_path / "cut.wav"
    write_wav(cut, 2.0)
    b = bytearray(cut.read_bytes())
    i = b.index(b"data")
    b[i + 4:i + 8] = struct.pack("<I", 0)  # a writer cut before it patched the size
    cut.write_bytes(bytes(b))
    assert S.audio_facts(str(cut))["dur_s"] == 2.0
    assert S.audio_facts(str(tmp_path / "gone.wav"))["error"].startswith("audio missing")


def test_link_prefers_the_earliest_best_turn():
    start = datetime.datetime(2026, 3, 1, 9, 0).astimezone()
    turns = [{"at": start + datetime.timedelta(seconds=s), "n": link.norm(t), "text": t, "file": "f", "root": "r",
              "uuid": u, "ts": "", "prompt_source": "typed"} for s, t, u in
             ((30, "ship the nimbus build", "first"), (90, "ship the nimbus build", "second"))]
    assert link.match("Ship the Nimbus build", start, 5, turns)["uuid"] == "first"
    assert link.match("Ship the Nimbus build", start + datetime.timedelta(minutes=5), 5, turns) == {
        "status": "unmatched"}


def test_inventory_verb_reads_the_sources(tmp_path, data, capsys):
    from mega_asr_loop import cli
    cfg = profile(tmp_path, data)
    assert cli.main(["--config", cfg["_path"], "inventory", "--no-quality", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "source[0] (megavoice): 4 take(s), 4 new, 0 updated" in out
    assert "  1 file or meeting transcription(s) skipped" in out
    assert len(R.load(cfg["profile"]["data"])) == 10


def test_device_hint_lands_per_source_and_day_and_never_sets_known(tmp_path, data):
    mv = data / "store-megavoice"
    spokenly_hint = "[[source.device_hint]]\nhint = 'Kitchen Tablet'\nfrom = '2026-03-01'\nto = '2026-03-01'\n"
    text = (f"[profile]\ndata = '{tmp_path / 'root'}'\n"
            f"[[source]]\nkind = 'megavoice'\nstore = '{mv / 'utterances'}'\n"
            "[[source.device_hint]]\nhint = 'Old Headset'\n"
            f"[[source]]\nkind = 'spokenly'\nhistory = '{data / 'history-spokenly'}'\n" + spokenly_hint +
            f"[[source]]\nkind = 'folder'\npath = '{data / 'folder'}'\n"
            "[[source.device_hint]]\nhint = 'Gaming Headset'\nclass = 'close-talk'\n"
            "[devices]\n'Studio Mic Pro' = 'close-talk'\n'Kitchen Tablet' = 'far-field'\n")
    p = tmp_path / "config.toml"

    def run(text):
        p.write_text(text)
        cfg = C.load(p)
        S.ingest(cfg, workers=1)
        inventory.run(cfg["profile"]["data"], measure_audio=False, cfg=cfg)
        return {rid: r["device"] for rid, r in R.load(cfg["profile"]["data"]).items()}

    dev = run(text)
    desk = {"known": False, "hint": "Kitchen Tablet", "hint_source": "user recollection",
            "basis": "day 2026-03-01 to 2026-03-01", "class": "far-field"}  # the class from [devices]
    assert dev[SP + "1"] == desk and dev[SP + "2"] == desk
    assert dev[SP + "3"] == {"known": False, "class": "unknown"}  # 2026-03-02: outside the range
    for rid in ("dir:20260303-standup", "dir:20260304-093000 notes", "dir:sub/voice memo"):  # dated or not
        assert dev[rid] == {"known": False, "hint": "Gaming Headset", "hint_source": "user recollection",
                            "basis": "every take of the source", "class": "close-talk"}
    assert dev["mv:20260301-091500"] == {"source": "local", "name": "Studio Mic Pro", "transport": "usb",
                                         "uid": "AppleUSBAudioEngine:Acme:StudioMic:1234:1", "channel": 0,
                                         "known": True, "class": "close-talk"}  # a record is never hinted
    assert "hint" not in dev["mv:20260301-093000"] and dev["mv:20260301-093000"]["class"] == "unknown"
    assert dev["mv:20260302-110000"]["hint"] == "Old Headset"  # no .input.json: the source's hint
    assert all(d["known"] is False for d in dev.values() if "hint" in d)

    inv = (tmp_path / "root" / "reports" / "inventory.md").read_text()
    assert "| megavoice | 3 | 1 | 0 |" in inv and "| spokenly | 0 | 2 | 1 |" in inv and "| folder | 0 | 3 | 0 |" in inv
    assert "| spokenly | Kitchen Tablet | day 2026-03-01 to 2026-03-01 | far-field | 2 |" in inv
    assert "| megavoice | Studio Mic Pro (local) | close-talk | 1 |" in inv

    dev = run(text.replace(spokenly_hint, ""))  # the profile drops the hint: the takes are unknown again
    assert dev[SP + "1"] == {"known": False, "class": "unknown"}
