import json
import stat
from pathlib import Path

import pytest

from mega_asr_loop import cli
from mega_asr_loop import config as C

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "config.toml"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv(C.ENV_CONFIG, raising=False)
    return h


def write(tmp_path, text):
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    return p


def refused(tmp_path, text):
    with pytest.raises(C.ConfigError) as e:
        C.load(write(tmp_path, text))
    return str(e.value)


def test_example_is_valid_and_fills_defaults(home):
    cfg = C.load(EXAMPLE)
    assert [s["kind"] for s in cfg["source"]] == ["megavoice", "spokenly", "folder", "superwhisper"]
    assert cfg["engine"]["doubao"]["cloud"] is True
    assert cfg["profile"]["data"] == str(home / ".local/share/mega-asr-loop/default")
    assert cfg["source"][2]["path"] == str(home / "recordings")
    json.dumps(cfg)  # config show needs it JSON-able


def test_defaults_follow_xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    cfg = C.load(write(tmp_path, ""))
    assert cfg["profile"]["data"] == str(tmp_path / "xdg" / "mega-asr-loop" / "default")
    assert (cfg["split"]["salt"], cfg["split"]["heldout"], cfg["split"]["salt_spokenly"]) == ("v1", 0.30, "")
    assert cfg["source"] == [] and cfg["engine"] == {}


@pytest.mark.parametrize("text, key, line", [
    ("[profile]\ndata = '~/d'\ndatta = 1\n", "profile.datta", 3),
    ("[selectt]\ntau = 0.2\n", "selectt", 1),
    ("[[source]]\nkind = 'folder'\npath = '~/r'\ntxt = true\n", "source[0].txt", 4),
    ("[engine.fa]\nkind = 'megavoice'\nengine = 'funasr'\nparalel = 2\n", "engine.fa.paralel", 4),
    ("[[source]]\nkind = 'spokenly'\nhistory = '~/h'\n[[source.device_hint]]\nhint = 'x'\nclas = 'far-field'\n",
     "source[0].device_hint[0].clas", 6),
])
def test_unknown_key_refused_with_key_and_line(tmp_path, text, key, line):
    msg = refused(tmp_path, text)
    assert f"unknown key '{key}'" in msg and f"config.toml:{line}:" in msg


def test_wrong_type_and_bad_kinds_refused(tmp_path):
    assert "'split.heldout' must be a number" in refused(tmp_path, "[split]\nheldout = 'x'\n")
    assert "'source[0].kind' must be one of" in refused(tmp_path, "[[source]]\nkind = 'itunes'\n")
    assert "'source[0].path' is required" in refused(tmp_path, "[[source]]\nkind = 'folder'\n")
    assert "'engine.x.kind' must be one of" in refused(tmp_path, "[engine.x]\nkind = 'nope'\n")
    assert "'engine.x.engine' must be one of" in refused(tmp_path, "[engine.x]\nkind = 'megavoice'\nengine = 'dubao'\n")


@pytest.mark.parametrize("engine", [
    "kind = 'megavoice'\nengine = 'doubao'\n",
    "kind = 'volc-seedasr'\nkey_file = '~/k'\n",
    "kind = 'spokenly-app'\n",
])
def test_cloud_engine_without_opt_in_refused(tmp_path, engine):
    msg = refused(tmp_path, f"[engine.c]\n{engine}")
    assert "sends audio to a cloud service" in msg and "cloud = true" in msg
    cfg = C.load(write(tmp_path, f"[engine.c]\n{engine}cloud = true\n"))
    assert C.is_cloud(cfg["engine"]["c"])


def test_local_engine_needs_no_opt_in(tmp_path):
    cfg = C.load(write(tmp_path, "[engine.f]\nkind = 'megavoice'\nengine = 'funasr'\n"))
    assert not C.is_cloud(cfg["engine"]["f"])


def test_check_refuses_missing_source_paths(tmp_path, home):
    (home / "recordings").mkdir()
    text = ("[[source]]\nkind = 'folder'\npath = '~/recordings'\n"
            "[[source]]\nkind = 'megavoice'\nstore = '~/nostore'\nlog = '~/no.log'\n"
            "[[source]]\nkind = 'spokenly'\nhistory = '~/nohistory'\n"
            "[vocabulary]\nhotwords = '~/nohot.txt'\n")
    errors = [m for lvl, m in C.check(C.load(write(tmp_path, text))) if lvl == "error"]
    assert errors == [
        f"source[1] (megavoice): store not found: {home}/nostore",
        f"source[1] (megavoice): log not found: {home}/no.log",
        f"source[2] (spokenly): history not found: {home}/nohistory",
        f"vocabulary.hotwords not found: {home}/nohot.txt",
    ]


def test_config_check_exit_codes(tmp_path, home, capsys):
    (home / "recordings").mkdir()
    ok = write(tmp_path, "[[source]]\nkind = 'folder'\npath = '~/recordings'\n")
    assert cli.main(["--config", str(ok), "config", "init"]) == 0
    assert cli.main(["--config", str(ok), "config", "check"]) == 0
    bad = tmp_path / "bad.toml"
    bad.write_text("[[source]]\nkind = 'folder'\npath = '~/gone'\n")
    assert cli.main(["--config", str(bad), "config", "check"]) == 1
    assert "path not found" in capsys.readouterr().out
    typo = tmp_path / "typo.toml"
    typo.write_text("[profil]\n")
    with pytest.raises(SystemExit) as e:
        cli.main(["--config", str(typo), "config", "check"])
    assert "unknown key 'profil'" in str(e.value)


def test_init_creates_data_root_700_and_fixes_mode(tmp_path, home):
    cfg_path = home / ".config" / "mega-asr-loop" / "config.toml"
    assert cli.main(["config", "init"]) == 0
    assert cfg_path.exists()
    data = Path(C.load(cfg_path)["profile"]["data"])
    assert data == home / ".local/share/mega-asr-loop/default"
    assert stat.S_IMODE(data.stat().st_mode) == 0o700
    data.chmod(0o755)
    assert ("error", f"profile.data: {data} is mode 755, not 700 (`mega-asr-loop config init` fixes it)") in C.check(
        C.load(cfg_path))
    before = cfg_path.read_text()
    assert cli.main(["config", "init"]) == 0  # an existing profile is kept, the mode fixed
    assert cfg_path.read_text() == before
    assert stat.S_IMODE(data.stat().st_mode) == 0o700


def test_synced_data_root_is_a_warning(tmp_path, home):
    root = home / "Library" / "Mobile Documents" / "loop"
    cfg = C.load(write(tmp_path, f"[profile]\ndata = '{root}'\n"))
    C.ensure_data_root(root)
    assert [lvl for lvl, m in C.check(cfg) if "synced folder" in m] == ["warn"]


def test_private_tokens_from_list_and_file(tmp_path):
    f = tmp_path / "tokens.txt"
    f.write_text("# names\nAlex Chen\n\nexample-host  # a host\n")
    cfg = C.load(write(tmp_path, f"[private]\ntokens = ['陈亚力']\ntokens_file = '{f}'\n"))
    assert C.private_tokens(cfg) == ["陈亚力", "Alex Chen", "example-host"]


HINTED = ("[[source]]\nkind = 'spokenly'\nhistory = '~/h'\n"
          "[[source.device_hint]]\nhint = 'Gaming Headset'\nclass = 'close-talk'\nrule = 'snr_db >= 30'\n"
          "[[source.device_hint]]\nhint = 'Kitchen Tablet'\nfrom = 2026-01-10\nto = '2026-02-20'\n"
          "[devices]\n'Kitchen Tablet' = 'far-field'\n")


def test_device_hints_and_classes_parse(tmp_path):
    cfg = C.load(write(tmp_path, HINTED))
    h = cfg["source"][0]["device_hint"]
    assert h[0] == {"hint": "Gaming Headset", "class": "close-talk", "from": "", "to": "", "rule": "snr_db >= 30"}
    assert (h[1]["from"], h[1]["to"], h[1]["class"]) == ("2026-01-10", "2026-02-20", "")  # a TOML date is a day
    assert cfg["devices"] == {"Kitchen Tablet": "far-field"}
    json.dumps(cfg)


@pytest.mark.parametrize("extra, msg", [
    ("[[source.device_hint]]\nclass = 'far-field'\n", "'source[0].device_hint[0].hint' is required"),
    ("[[source.device_hint]]\nhint = 'x'\nclass = 'lapel'\n",
     "'source[0].device_hint[0].class' must be one of close-talk, far-field, unknown"),
    ("[[source.device_hint]]\nhint = 'x'\nfrom = '2026-13-01'\n", "'source[0].device_hint[0].from' must be a day"),
    ("[[source.device_hint]]\nhint = 'x'\nfrom = '2026-06-01'\nto = '2026-03-01'\n",
     "'source[0].device_hint[0].to' is before"),
    ("[[source.device_hint]]\nhint = 'x'\nrule = 'noise < -50'\n", "'noise' is not a quality field"),
    ("[[source.device_hint]]\nhint = 'x'\nrule = 'snr_db ~ 30'\n", "is not '<quality field>"),
    ("device_hint = 'Kitchen Tablet'\n", "'source[0].device_hint' must be an array of tables"),
    ("[devices]\n'Lapel' = 'near'\n", "'devices.\"Lapel\"' must be one of close-talk, far-field, unknown"),
])
def test_device_hint_and_class_refusals(tmp_path, extra, msg):
    assert msg in refused(tmp_path, "[[source]]\nkind = 'spokenly'\nhistory = '~/h'\n" + extra)
