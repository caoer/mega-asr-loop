import subprocess

import pytest

from mega_asr_loop import cli
from mega_asr_loop import private as P

# Built by concatenation so this file does not trip the check it tests.
HOME_PATH = "/" + "Users/alex/recordings"
AWS_KEY = "AKIA" + "Q" * 16
TOKEN = "陈" + "亚力"


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    (r / ".gitignore").write_text("*.wav\n!/tests/fixtures/**\n")
    (r / "README.md").write_text("Clone it into ~/src and run it.\n")
    (r / "tests" / "fixtures").mkdir(parents=True)
    (r / "tests" / "fixtures" / "tone.wav").write_bytes(b"RIFF\0\0\0\0WAVE" + b"\0" * 32)
    return r


def kinds(repo, tokens=()):
    return sorted({k for _, _, k, _ in P.scan(repo, tokens)})


def test_clean_tree_passes(repo):
    assert P.scan(repo, [TOKEN]) == []


def test_home_path_key_and_token_are_hits(repo):
    (repo / "notes.md").write_text(f"data in {HOME_PATH}\nkey {AWS_KEY}\nspeaker {TOKEN}\n")
    hits = P.scan(repo, [TOKEN])
    assert [(f, n, k) for f, n, k, _ in hits] == [
        ("notes.md", 1, "home path"), ("notes.md", 2, "aws key"), ("notes.md", 3, "private token")]


def test_secret_assignment_and_private_key(repo):
    (repo / "a.py").write_text('api_key = "' + "x1" * 12 + '"\n' + "-----BEGIN OPENSSH " + "PRIVATE KEY-----\n")
    assert kinds(repo) == ["private key", "secret assignment"]


def test_data_file_outside_fixtures_even_when_forced(repo):
    (repo / "take.wav").write_bytes(b"RIFF")
    assert kinds(repo) == []  # ignored, so not committable
    git(repo, "add", "-f", "take.wav")
    assert kinds(repo) == ["data file"]


def test_staged_diff_is_scanned(repo):
    (repo / "notes.md").write_text(f"{HOME_PATH}\n")
    git(repo, "add", "notes.md")
    (repo / "notes.md").write_text("clean now\n")  # the index still carries the hit
    assert [(f, k) for f, _, k, _ in P.scan(repo)] == [("(staged diff)", "home path")]


def test_published_string_passes_and_bare_token_on_the_same_line_hits(repo, tmp_path, capsys):
    author = "Alex Chen of example.org"
    (repo / "m.toml").write_text(f'author = "{author.upper()}"\nowner = "{author}" # alex, example.org\n')
    assert P.scan(repo, ["Alex", "example.org"], [author]) == [
        ("m.toml", 2, "private token", "Alex"), ("m.toml", 2, "private token", "example.org")]
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"[private]\ntokens = ['Alex', 'example.org']\npublic = ['{author}']\n")
    (repo / "m.toml").write_text(f'author = "{author}"\n')
    assert cli.main(["--config", str(cfg), "check", "private", "--repo", str(repo)]) == 0
    assert "clean" in capsys.readouterr().out


def test_cli_exit_codes_and_profile_tokens(repo, tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"[private]\ntokens = ['{TOKEN}']\n")
    assert cli.main(["--config", str(cfg), "check", "private", "--repo", str(repo)]) == 0
    (repo / "b.md").write_text(f"by {TOKEN}\n")
    assert cli.main(["--config", str(cfg), "check", "private", "--repo", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "b.md:1: private token" in out and "FAIL (1 hit(s), 1 private token(s))" in out


def test_every_committed_wav_is_synthetic():
    """No real speech in the repo: a WAV may be committed only under tests/fixtures/ or examples/, and only one
    tests/fakewav.py generated (its INFO tag), never a recording."""
    from pathlib import Path

    from fakewav import TAG
    root = Path(__file__).resolve().parent.parent
    wavs = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", "*.wav", "*.WAV"], check=True,
                          capture_output=True).stdout.decode().split("\0")
    real = [w for w in wavs if w and TAG not in (root / w).read_bytes()[:4096]]
    assert real == []
