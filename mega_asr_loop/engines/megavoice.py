"""The megavoice engine: `megavoice replay`, the app's own decode path (contract I2 in docs/megavoice.md).

Every call pins the engine (`--set asr.engine=<e> --set compare.on=false`), so an unpinned replay can never send
audio to a cloud backend the profile did not name. Each process gets its own `-data` dir, locked while it runs:
two processes sharing one corrupt it. The WAVs go in as `t000000.wav`... links, so any source name is safe; the
text comes back as `-out/<name>.txt` and the stdout row, and the log line `session: <ts>: target locked: replay
<name>, <n> ms after the tap` (an older build: `session: recording <ts>; target locked: replay <name>`) maps the
replay's own take back to the row, for its `.raw.txt`. Vocabulary files are read from
`$XDG_CONFIG_HOME/megavoice/`, so a decode runs with XDG_CONFIG_HOME at a copy of the variant's files. The live
app is never touched: replay does not talk to the running agent. `-chunks` has replay write each take's chunks
(`<name>/chunks.tsv`: sample offsets, both edge reasons, raw and final text), kept on the output as `segments`; a
megavoice without `megavoice version` has no `-chunks` either, and its outputs carry no segments.
"""
import datetime
import hashlib
import os
import re
import shutil
import subprocess
import threading
import tomllib
from pathlib import Path

from .. import config as C
from .base import BASE, Engine, EngineError, Unavailable, file_id, file_sha, go_duration, vocabulary

DECODE_TABLES = ("asr", "take", "post")
REPLAY_RE = (re.compile(r"session: (\d{8}-\d{6}(?:-\d+)?): target locked: replay (\S+?), -?\d+ ms after the tap\s*$"),
             re.compile(r"session: recording (\S+?)(?: from .+?)?; target locked: replay (\S+)\s*$"))  # older builds
LLM_DEFAULT = "models/qwen3-0.6b-q8_0.gguf"


def _live_dir(env=None):
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "megavoice"


def lock(d):
    """Take d for this process; refuse a lock a live process holds."""
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    lk = d / ".lock"
    if lk.exists():
        try:
            pid = int(lk.read_text().strip() or 0)
        except ValueError:
            pid = 0
        if pid and pid != os.getpid():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pid = 0
            except PermissionError:
                pass
            if pid:
                raise EngineError(f"replay dir in use: {d} (pid {pid})")
    lk.write_text(str(os.getpid()))


def partition(rows, n):
    """n parts of about equal audio length, longest takes first."""
    parts = [[] for _ in range(max(1, n))]
    load = [0.0] * len(parts)
    for r in sorted(rows, key=lambda r: -((r.get("audio") or {}).get("dur_s") or 0)):
        i = load.index(min(load))
        parts[i].append(r)
        load[i] += (r.get("audio") or {}).get("dur_s") or 0
    return [p for p in parts if p]


class Megavoice(Engine):
    kind = "megavoice"

    def __init__(self, name, ecfg, cfg):
        super().__init__(name, ecfg, cfg)
        self._eff = {}

    def bin(self):
        b = shutil.which(self.ecfg["bin"])
        if not b:
            raise Unavailable(f"engine {self.name}: {self.ecfg['bin']} is not installed")
        return b

    def live_config(self):
        """The app's config file: [engine] config, else $MEGAVOICE_CONFIG, else the default; None when absent."""
        p = self.ecfg.get("config") or os.environ.get("MEGAVOICE_CONFIG") or str(_live_dir() / "config.toml")
        return p if os.path.isfile(p) else None

    def vocab(self, variant):
        d = _live_dir()
        return vocabulary(self.cfg, variant, {"hotwords": str(d / "hotwords.txt"),
                                              "corrections": str(d / "corrections.tsv")})

    def vocab_home(self, variant):
        """An XDG_CONFIG_HOME whose megavoice/ holds copies of the variant's vocabulary files, keyed by content."""
        files = self.vocab(variant)
        shas = {k: file_sha(p) for k, p in files.items()}
        key = hashlib.sha256(repr(sorted(shas.items())).encode()).hexdigest()[:16]
        home = Path(self.cfg["profile"]["data"]) / "vocab" / key
        d = home / "megavoice"
        if not d.is_dir():
            d.mkdir(parents=True, mode=0o700)
            for k, name in (("hotwords", "hotwords.txt"), ("corrections", "corrections.tsv")):
                if shas[k]:
                    shutil.copyfile(files[k], d / name)
                    os.chmod(d / name, 0o600)
        return str(home), shas

    def sets(self, variant):
        for k in ("asr.engine", "compare.on"):
            if k in variant.set:
                raise EngineError(f"variant {variant.name}: {k} is pinned by the engine and cannot be set")
        return [f"asr.engine={self.ecfg['engine']}", "compare.on=false"] + [
            f"{k}={_toml_value(v)}" for k, v in sorted(variant.set.items())]

    def argv(self, variant, *cmd):
        a = [self.bin()]
        live = self.live_config()
        if live:
            a += ["--config", live]
        for s in self.sets(variant):
            a += ["--set", s]
        return a + list(cmd)

    def env(self, xdg):
        e = {k: v for k, v in os.environ.items() if k != "MEGAVOICE_CONFIG"}
        e["XDG_CONFIG_HOME"] = xdg
        return e

    def effective(self, variant=BASE):
        """The app's effective settings under the variant, from `megavoice config show`."""
        key = repr(variant.describe())
        if key not in self._eff:
            xdg, _ = self.vocab_home(variant)
            p = subprocess.run(self.argv(variant, "config", "show"), capture_output=True, text=True,
                               env=self.env(xdg))
            if p.returncode:
                raise Unavailable(f"engine {self.name}: megavoice config show failed: "
                                  f"{(p.stderr or p.stdout).strip()[-300:]}")
            try:
                self._eff[key] = tomllib.loads(p.stdout)
            except tomllib.TOMLDecodeError as e:
                raise EngineError(f"engine {self.name}: unreadable `megavoice config show`: {e}") from None
        return self._eff[key]

    def version(self):
        """`megavoice version` as {key: value}; {} for a megavoice without the verb (and without replay -chunks)."""
        if not hasattr(self, "_version"):
            xdg, _ = self.vocab_home(BASE)
            p = subprocess.run([self.bin(), "version"], capture_output=True, text=True, env=self.env(xdg))
            self._version = dict(ln.split("\t", 1) for ln in p.stdout.splitlines() if "\t" in ln) \
                if p.returncode == 0 else {}
        return self._version

    def llm(self, eff):
        f = eff.get("asr", {}).get("funasr", {})
        return f.get("llm") or os.path.join(f.get("root") or "", LLM_DEFAULT)

    def whole_max(self, eff):
        return go_duration(eff.get("take", {}).get("whole_max", "0s"))

    def describe(self, variant=BASE):
        eff = self.effective(variant)
        e = self.ecfg["engine"]
        return {"name": self.name, "kind": self.kind, "model": os.path.basename(self.llm(eff)) if e == "funasr" else e,
                "cloud": C.MEGAVOICE_ENGINES[e], "hotwords": True, "whole_window": self.whole_max(eff) > 0,
                "applies_corrections": True}

    def config(self, variant=BASE):
        eff = self.effective(variant)
        _, shas = self.vocab_home(variant)
        return {"kind": self.kind, "engine": self.ecfg["engine"], "bin": file_id(self.bin()),
                "effective": {t: eff.get(t) for t in DECODE_TABLES if t in eff}, "llm": file_id(self.llm(eff)),
                "vocabulary": shas, "set": variant.describe()["set"]}

    def decode(self, rows, variant, work, emit, workers=1):
        eff = self.effective(variant)
        whole_max = self.whole_max(eff)
        xdg, _ = self.vocab_home(variant)
        argv = self.argv(variant, "replay")
        env = self.env(xdg)
        chunks = bool(self.version().get("chunker"))
        names = {r["id"]: f"t{i:06d}" for i, r in enumerate(rows)}  # unique across processes
        parts = partition(rows, workers or self.ecfg.get("parallel") or 1)
        dirs = [Path(work) / f"p{k}" for k in range(len(parts))]
        taken = []
        try:
            for d in dirs:
                lock(d)
                taken.append(d)
        except EngineError:
            for d in taken:
                (d / ".lock").unlink(missing_ok=True)
            raise
        errors = []

        def one(d, part):
            try:
                self._replay(d, part, names, argv, env, whole_max, emit, chunks)
            except Exception as e:  # noqa: BLE001 - the batch goes on; the rows get the error
                errors.append(e)
            finally:
                (d / ".lock").unlink(missing_ok=True)

        threads = [threading.Thread(target=one, args=(d, p)) for d, p in zip(dirs, parts)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    def _replay(self, d, part, names, argv, env, whole_max, emit, keep_chunks):
        data, out, inp, chunks = d / "data", d / "out", d / "in", d / "chunks"
        for x in (data, Path(str(data) + "-chunks"), out, inp, chunks):
            shutil.rmtree(x, ignore_errors=True)  # a killed run's leftovers: resume is by id, not replay's recovery
        out.mkdir(parents=True)
        inp.mkdir(parents=True)
        alias = {}
        for r in part:
            a = names[r["id"]]
            os.symlink(os.path.abspath(r["source"]["wav"]), inp / f"{a}.wav")
            alias[a] = r
        logp = d / "replay.log"
        done = set()

        def path(r):
            return "whole" if ((r.get("audio") or {}).get("dur_s") or 0) <= whole_max else "chunked"

        with open(logp, "w") as log:
            p = subprocess.Popen(argv + ["-data", str(data), "-out", str(out)]
                                 + (["-chunks", str(chunks)] if keep_chunks else [])
                                 + [str(inp / f"{a}.wav") for a in alias],
                                 stdout=subprocess.PIPE, stderr=log, text=True, env=env)
            for line in p.stdout:
                f = line.rstrip("\n").split("\t", 4)
                if len(f) < 5 or f[0] not in alias or f[0] in done:
                    continue
                name, _audio_s, after, _load, text = f
                r = alias[name]
                txt = out / f"{name}.txt"
                if txt.is_file():
                    text = txt.read_text(encoding="utf-8").rstrip("\n")
                emit(r["id"], {"text": text, "text_raw": self._raw(logp, data, name), "path": path(r),
                               "latency_ms": None if after == "-" else round(float(after) * 1000),
                               "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                               "error": None, "segments": self._chunks(chunks / name)})
                done.add(name)
            rc = p.wait()
        if len(done) < len(alias):
            last = [ln for ln in logp.read_text(errors="replace").splitlines() if ln.strip()][-1:] or [""]
            for a, r in alias.items():
                if a not in done:
                    emit(r["id"], {"text": None, "text_raw": None, "path": path(r), "latency_ms": None,
                                   "error": f"megavoice replay exited {rc} before this take: {last[0][-200:]}"})
        shutil.rmtree(data, ignore_errors=True)  # the replay's copies of the audio
        shutil.rmtree(Path(str(data) + "-chunks"), ignore_errors=True)
        shutil.rmtree(inp, ignore_errors=True)
        shutil.rmtree(chunks, ignore_errors=True)

    @staticmethod
    def _chunks(d):
        """The take's chunks as replay -chunks wrote them; None when it wrote none (a streaming or too-short take)."""
        from ..segment import RATE, category
        p = d / "chunks.tsv"
        if not p.is_file():
            return None
        lines = p.read_text(encoding="utf-8").splitlines()
        head = lines[0].split("\t")
        out = []
        for n, ln in enumerate(lines[1:], 1):
            c = dict(zip(head, ln.split("\t")))
            start, end = int(c["start"]), int(c["end"])
            out.append({"n": n, "start_s": start / RATE, "end_s": end / RATE,
                        "category": category(c["start_reason"], c["end_reason"]),
                        "origin": {"start": c["start_reason"], "end": c["end_reason"]},
                        "text_raw": c.get("raw", ""), "text": c.get("text", "")})
        shutil.rmtree(d, ignore_errors=True)  # the chunk WAVs: copies of the take's audio
        return out

    @staticmethod
    def _raw(logp, data, name):
        """The replay take's raw text, found through the log line that names the source."""
        for line in logp.read_text(encoding="utf-8", errors="replace").splitlines():
            m = REPLAY_RE[0].search(line) or REPLAY_RE[1].search(line)
            if m and m.group(2) == name:
                raw = data / f"{m.group(1)}.raw.txt"
                return raw.read_text(encoding="utf-8").rstrip("\n") if raw.is_file() else None
        return None


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)
