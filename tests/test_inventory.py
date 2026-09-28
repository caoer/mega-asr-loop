import math
import stat

from mega_asr_loop import cli, devices, inventory, record, report
from mega_asr_loop import config as C
from synthaudio import empty, speechlike

ARRAY = {"source": "ssh", "host": "room-box", "pcm": "hw:Ceiling", "channel": 0, "known": True}
LAPEL = {"source": "local", "name": "Collar Mic", "uid": "u1", "transport": "usb", "channel": 0, "known": True}


def take(rid, wav, dur, day, at=None, device=None, text="部署 Zephyr", flags=()):
    kind = {"mv": "megavoice", "sp": "spokenly", "dir": "folder"}[rid.split(":")[0]]
    return {"id": rid, "source": {"kind": kind, "wav": str(wav) if wav else None, "day": day,
                                  "recorded_at": at or f"{day}T10:00:00-04:00"},
            "audio": {"dur_s": dur, "sr": 16000, "channels": 1},
            "device": device or {"known": False},
            "outputs": [{"engine": "label", "model": "m", "kind": "recorded", "path": "whole", "config_sha": None,
                         "text": text}] if text else [],
            "flags": list(flags)}


def test_histogram_bins_are_the_sessions():
    edges = [lo for lo, _ in report.DUR_BINS] + [report.DUR_BINS[-1][1]]
    assert edges == [0, 3, 10, 30, 60, 120, math.inf]
    rows = [take(f"dir:{i}", None, d, "2026-01-01") for i, d in
            enumerate([0.4, 2.99, 3, 9.99, 10, 29.9, 30, 59.9, 60, 119.9, 120, 629])]
    assert report.histogram(rows) == [("0–3 s", 2, (0.4 + 2.99) / 3600), ("3–10 s", 2, 12.99 / 3600),
                                      ("10–30 s", 2, 39.9 / 3600), ("30–60 s", 2, 89.9 / 3600),
                                      ("60–120 s", 2, 179.9 / 3600), ("> 120 s", 2, 749 / 3600)]
    md = report.inventory_md(rows)
    for label in ("0–3 s", "3–10 s", "10–30 s", "30–60 s", "60–120 s", "> 120 s", "median / max"):
        assert f"| {label} |" in md


def test_percentile_is_linear():
    assert report.pct(range(1, 11), 10) == 1.9 and report.pct(range(1, 11), 50) == 5.5
    assert report.pct([7.0], 90) == 7.0 and report.pct([], 50) is None


def store(tmp_path):
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    a = tmp_path / "audio"
    a.mkdir()
    rows = [
        take("mv:20260112-100000", speechlike(a / "m1.wav", 15, seed=1), 12.0, "2026-01-12", device=ARRAY),
        take("mv:20260112-100100", speechlike(a / "m2.wav", 16, seed=2), 12.0, "2026-01-12",
             at="2026-01-12T10:01:00-04:00", device=ARRAY),
        take("mv:20260113-090000", speechlike(a / "m3.wav", 26, seed=3, noise_dbfs=-52), 12.0, "2026-01-13",
             at="2026-01-13T09:00:00-04:00", device=LAPEL, text="ship it"),
        take("mv:20260113-090500", speechlike(a / "m4.wav", 10, seed=4), 12.0, "2026-01-13",
             at="2026-01-13T09:05:00-04:00", device=ARRAY, text=None, flags=["cancelled"]),
        # a Spokenly clip that started 5 s into the first megavoice take: 7 s in common
        take("sp:0f7c", speechlike(a / "s1.wav", 20, seed=5), 12.0, "2026-01-12", at="2026-01-12T10:00:05-04:00"),
        take("sp:1a2b", empty(a / "s2.wav"), 0.0, "2026-01-05", at="2026-01-05T08:00:00-04:00"),
    ]
    record.merge(data, rows)
    return data


def test_inventory_measures_tags_flags_and_reports(tmp_path):
    data = store(tmp_path)
    s = inventory.run(data, workers=1)
    assert s["rows"] == 6 and s["measured"] == 6 and s["failed"] == 1
    assert s["overlap"] == {"pairs": 1, "rows": 2, "seconds": 7.0}
    rows = record.load(data)
    assert rows["sp:1a2b"]["quality"]["error"] == "too short: 0 samples"
    assert abs(rows["mv:20260113-090000"]["quality"]["snr_db"] - 26) <= 1
    assert rows["mv:20260112-100000"]["lang"]["tag"] == "mixed"
    assert rows["mv:20260113-090000"]["lang"]["tag"] == "en"
    assert rows["mv:20260113-090500"]["lang"] == {"tag": "none", "latin_ratio": None, "source": "no text",
                                                  "rule": "l1"}
    assert [r for r in rows if "overlap" in rows[r]["flags"]] == ["mv:20260112-100000", "sp:0f7c"]
    assert rows["mv:20260112-100000"]["device"] == {**ARRAY, "class": "unknown"}  # the record kept, a class added

    inv = (data / "reports" / "inventory.md").read_text()
    assert "| megavoice | 4 | 0.01 | 2026-01-12 → 2026-01-13 | 3 / 0.01 | 1 | 0 |" in inv
    assert "| spokenly | 2 | 0.00 | 2026-01-05 → 2026-01-12 | 2 / 0.00 | 0 | 0 |" in inv
    assert "Counted once: 6 recordings" in inv
    assert "| megavoice | 4 | 0 | 0 |" in inv and "| spokenly | 0 | 0 | 2 |" in inv  # known / hinted / unknown
    assert "| megavoice | hw:Ceiling (ssh) | unknown | 3 | 0.01 |" in inv
    assert "megavoice by day: 01-12 2 · 01-13 2" in inv
    assert "| megavoice | 2 | 0 | 1 | 1 | 0 |" in inv  # language: mixed zh en none untagged
    q = (data / "reports" / "quality.md").read_text()
    assert "Measured: 5 of 6 files." in q
    assert "| megavoice hw:Ceiling (ssh) | 3 |" in q and "| megavoice Collar Mic (local) | 1 |" in q
    assert "| spokenly (device unknown) | 1 |" in q
    assert "| spokenly | too short: 0 samples | 1 |" in q
    for p in (data / "reports").iterdir():
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    for t in ("部署", "Zephyr", "ship it"):  # reports never carry a take's text
        assert t not in inv and t not in q

    again = inventory.run(data, workers=1)  # a rerun measures only what failed; nothing is dropped
    assert again["measured"] == 1 and again["rows"] == 6
    assert record.load(data)["mv:20260112-100000"]["quality"] == rows["mv:20260112-100000"]["quality"]


def test_empty_store_reports_zero(tmp_path):
    s = inventory.run(tmp_path, workers=1)
    assert s["rows"] == 0
    assert "the store is empty" in (tmp_path / "reports" / "inventory.md").read_text()
    assert "Measured: 0 of 0 files." in (tmp_path / "reports" / "quality.md").read_text()


def test_cli_inventory(tmp_path, capsys):
    data = store(tmp_path)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[profile]\ndata = "{data}"\n')
    assert cli.main(["--config", str(cfg), "inventory", "--workers", "2"]) == 0
    out = capsys.readouterr().out
    assert "inventory: 6 take(s); quality measured 6, failed 1; overlap 1 pair(s), 7.0 s" in out
    assert f"report: {data}/reports/inventory.md" in out
    assert cli.main(["--config", str(cfg), "inventory", "--no-quality"]) == 0
    assert "quality measured 0" in capsys.readouterr().out


def test_the_first_hint_that_holds_wins():
    def h(hint, **kw):
        return {"hint": hint, "class": "", "from": "", "to": "", "rule": "", **kw}

    def row(day, **q):
        return {"id": "sp:x", "source": {"day": day}, "device": {"known": False}, "quality": q}

    hints = [h("A", rule="snr_db >= 30 and srmr > 2"), h("B", to="2026-05-01"), h("C", **{"from": "2026-06-01"})]
    assert devices.derive(row("2026-04-01", snr_db=31, srmr=2.5), hints)["hint"] == "A"
    assert devices.derive(row("2026-04-01", snr_db=31, srmr=None), hints)["hint"] == "B"  # a missing value fails
    assert devices.derive(row("2026-04-01", snr_db=31, srmr=2.5, error="x"), hints)["hint"] == "B"
    assert devices.derive(row("2026-06-01"), hints)["basis"] == "day from 2026-06-01"
    assert devices.derive(row(None), hints) == {"known": False, "class": "unknown"}  # no day, no measurement


def test_a_quality_rule_keys_a_hint_and_reports_keep_hinted_apart(tmp_path):
    hist = tmp_path / "History"
    (hist / "2026-01-05").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir(mode=0o700)

    def sp(uuid, snr, seed):
        wav = speechlike(hist / "2026-01-05" / f"{uuid}.wav", snr, seed=seed)
        r = take(f"sp:{uuid}", wav, 12.0, "2026-01-05")
        r["source"]["files"] = {"wav": str(wav)}
        return r

    record.merge(data, [sp("close", 40, 1), sp("far", 12, 2),
                        take("mv:20260112-100000", speechlike(tmp_path / "m.wav", 15, seed=3), 12.0, "2026-01-12",
                             device=ARRAY)])
    cfg = C.parse(f"[profile]\ndata = '{data}'\n[[source]]\nkind = 'spokenly'\nhistory = '{hist}'\n"
                  "[[source.device_hint]]\nhint = 'Gaming Headset'\nclass = 'close-talk'\nrule = 'snr_db >= 30'\n"
                  "[devices]\n'hw:Ceiling' = 'far-field'\n")
    inventory.run(data, workers=1, cfg=cfg)
    rows = record.load(data)
    assert rows["sp:close"]["device"] == {"known": False, "hint": "Gaming Headset", "hint_source": "user recollection",
                                          "basis": "snr_db >= 30", "class": "close-talk"}
    assert rows["sp:far"]["device"] == {"known": False, "class": "unknown"}  # measured below the rule's SNR
    assert rows["mv:20260112-100000"]["device"] == {**ARRAY, "class": "far-field"}

    q = (data / "reports" / "quality.md").read_text()
    assert "Their device: known 1 · hinted 1 · unknown 1" in q
    assert "| spokenly hint: Gaming Headset | 1 |" in q and "| spokenly (device unknown) | 1 |" in q
    assert "| spokenly close-talk | 1 |" in q and "| megavoice far-field | 1 |" in q
    inv = (data / "reports" / "inventory.md").read_text()
    assert "| spokenly | 0 | 1 | 1 |" in inv and "| megavoice | 1 | 0 | 0 |" in inv
    assert "| spokenly | 1 / 0.00 | 0 / 0.00 | 1 / 0.00 |" in inv  # by class: close-talk, far-field, unknown
