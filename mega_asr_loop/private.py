"""`check private`: nothing private may reach the repo.

It scans every file git would commit (tracked plus untracked-not-ignored, as they are in the working tree) and
the lines the staged diff adds, for absolute home paths, key-looking strings and the profile's private tokens
(names, hosts: read from the profile at run time, never stored in the repo). A string the owner has published
([private] public, e.g. the commit author) is removed from a line, case-insensitively, before the token match: that
exact string passes, and a token anywhere else on the line still hits. It also refuses audio, JSONL and TSV
files outside tests/fixtures/ and examples/. Any hit exits 1; gate the commit on it:

    if mega-asr-loop check private; then git commit ...; fi
"""
import re
import subprocess
from pathlib import Path

PATTERNS = [
    ("home path", re.compile(r"(?<![\w.-])/(?:Users|home)/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._ -]+")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")),
    ("age key", re.compile(r"AGE-SECRET-KEY-1[0-9A-Z]{20,}")),
    ("aws key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("api token", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|glpat-[A-Za-z0-9_-]{20,}"
                             r"|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})")),
    ("secret assignment", re.compile(r"(?i)\b(?:api[_-]?key|secret|token|passw(?:or)?d|access[_-]?key)\w*\s*[:=]\s*"
                                     r"['\"][A-Za-z0-9/+_.=-]{16,}['\"]")),
]
DATA_EXT = (".wav", ".jsonl", ".tsv")
DATA_OK = ("tests/fixtures/", "examples/")


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout


def _published(public):
    """A pattern for the published strings, longest first, or None."""
    public = sorted({p for p in public if p.strip()}, key=len, reverse=True)
    return re.compile("|".join(map(re.escape, public)), re.IGNORECASE) if public else None


def _scan_text(where, text, tokens, public=None):
    hits = []
    low = [(t, t.lower()) for t in tokens]
    for n, line in enumerate(text.splitlines(), 1):
        for kind, rx in PATTERNS:
            m = rx.search(line)
            if m:
                hits.append((where, n, kind, m.group(0)[:60]))
        ll = (public.sub("\0", line) if public else line).lower()  # NUL: no token spans a removed string
        for t, tl in low:
            if tl in ll:
                hits.append((where, n, "private token", t))
    return hits


def scan(repo, tokens=(), public=()):
    """[(file, line, kind, match)] for the working tree's committable files and the staged diff's added lines."""
    repo = Path(repo)
    pub = _published(public)
    hits = []
    files = sorted(set(_git(repo, "ls-files", "-z", "-co", "--exclude-standard").decode().split("\0")) - {""})
    staged = set(_git(repo, "diff", "--cached", "--name-only", "-z", "--diff-filter=d").decode().split("\0")) - {""}
    for f in sorted(set(files) | staged):
        if f.lower().endswith(DATA_EXT) and not f.startswith(DATA_OK):
            hits.append((f, 0, "data file", f"{Path(f).suffix} outside {' and '.join(DATA_OK)}"))
        p = repo / f
        if not p.is_file():
            continue
        b = p.read_bytes()
        if b"\0" in b[:8192]:
            continue
        hits += _scan_text(f, b.decode("utf-8", "replace"), tokens, pub)
    diff = _git(repo, "diff", "--cached", "-U0", "--no-color", "--no-ext-diff").decode("utf-8", "replace")
    added = "\n".join(line[1:] for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++"))
    hits += [("(staged diff)", n, k, m) for _, n, k, m in _scan_text("", added, tokens, pub)]
    return hits
