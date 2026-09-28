"""The funasr-cli engine: `llama-funasr-cli --serve` from a FunASR root, resident (contract I4).

The protocol is megavoice's: one `wav<TAB>hotwords[<TAB>whole]` line in, one text line out on stdout; `[ready]` on
stderr once the models are loaded, a `[stage]` line for a file it transcribed and `[done]` after each reply. A take
of whole_max seconds or less is decoded as one window (`whole`); a longer one is cut by the CLI's VAD (`chunked`).
The engine sees the model's own text; it applies no corrections table (megavoice does, after it). A process that
dies mid-request is restarted once and the take re-sent.
"""
import os
import queue
import re
import subprocess
import threading
import time

from .base import BASE, Engine, EngineError, Unavailable, file_id, file_sha, read_hotwords, vocabulary

READY_S = 60
REPLY_BASE_S = 30
TAG = re.compile(r"\[[A-Za-z_]+\]")


def cjk(ch):
    o = ord(ch)
    return (0x3400 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x3040 <= o <= 0x30FF or 0xAC00 <= o <= 0xD7AF
            or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF or 0x20000 <= o <= 0x2FA1F)


def clean(out):
    """megavoice's asr.Clean: drop [tags] and /sil, rejoin words with a space except between CJK characters."""
    words = TAG.sub(" ", out.replace("/sil", " ")).split()
    s = ""
    for i, w in enumerate(words):
        if i and not (cjk(words[i - 1][-1]) and cjk(w[0])):
            s += " "
        s += w
    return s


class Resident:
    """One --serve process. Its stdout and stderr lines arrive on one queue as (stream, line); None marks EOF."""

    def __init__(self, argv, log, ready_s=READY_S):
        self.argv, self.log, self.p, self.ready_s = argv, log, None, ready_s

    def start(self):
        self.p = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.q = queue.Queue()
        for stream, tag in ((self.p.stdout, "out"), (self.p.stderr, "err")):
            threading.Thread(target=self._pump, args=(stream, tag, self.q), daemon=True).start()
        last = ""
        deadline = time.monotonic() + self.ready_s
        while True:
            tag, line = self._next(deadline, f"no [ready] within {self.ready_s} s")
            if line is None:
                raise EngineError(f"llama-funasr-cli --serve exited before [ready]: {last}")
            if tag == "err":
                self.log.write(line + "\n")
                if line.startswith("[ready]"):
                    return
                if line.strip():
                    last = line

    @staticmethod
    def _pump(stream, tag, q):
        for line in stream:
            q.put((tag, line.rstrip("\n")))
        q.put((tag, None))

    def _next(self, deadline, why):
        try:
            return self.q.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            self.stop()
            raise EngineError(f"llama-funasr-cli: {why}") from None

    def request(self, line, timeout):
        """(reply, None) for a transcribed file; (None, reason) when the CLI could not read it. Raises when the
        process dies or does not answer in time."""
        try:
            self.p.stdin.write(line)
            self.p.stdin.flush()
        except OSError as e:
            raise EngineError(f"llama-funasr-cli: write: {e}") from None
        deadline = time.monotonic() + timeout
        reply, last, replied, done, stage = None, "", False, False, False
        while not (replied and done):
            tag, msg = self._next(deadline, f"no reply within {timeout:.0f} s")
            if msg is None:
                raise EngineError(f"llama-funasr-cli exited mid-request: {last}")
            if tag == "out":
                reply, replied = msg, True
                continue
            self.log.write(msg + "\n")
            if msg.startswith("[stage]"):
                stage = True
            elif msg.startswith("[done]"):
                done = True
            elif msg.strip() and not msg.startswith("["):
                last = msg
        return (reply, None) if stage else (None, last or "the CLI could not read the file")

    def stop(self):
        if self.p and self.p.poll() is None:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()


class FunASRCLI(Engine):
    kind = "funasr-cli"
    SETTABLE = ("llm",)  # a variant may swap the LLM file (a tuned GGUF); nothing else

    def paths(self, variant=BASE):
        bad = sorted(set(variant.set) - set(self.SETTABLE))
        if bad:
            raise EngineError(f"engine {self.name}: a {self.kind} variant sets only {', '.join(self.SETTABLE)}, "
                              f"not {', '.join(bad)}")
        root = self.ecfg["root"]
        return {"cli": os.path.join(root, "bin/llama-funasr-cli"),
                "enc": os.path.join(root, "models/funasr-encoder-f16.gguf"),
                "llm": str(variant.set.get("llm") or "") or self.ecfg["llm"]
                or os.path.join(root, "models/qwen3-0.6b-q8_0.gguf"),
                "vad": os.path.join(root, "models/fsmn-vad.gguf")}

    def argv(self, variant=BASE):
        ps = self.paths(variant)
        if not os.access(ps["cli"], os.X_OK):
            raise Unavailable(f"engine {self.name}: no FunASR CLI at {ps['cli']}")
        a = [ps["cli"], "--enc", ps["enc"], "-m", ps["llm"], "--vad", ps["vad"], "--hotwords-cjk", "--serve"]
        e = self.ecfg
        if e["gpu"] > 0:
            a += ["--gpu", str(e["gpu"])]
        if e["enc_gpu"]:
            a.append("--enc-gpu")
        if e["vad_gpu"]:
            a.append("--vad-gpu")
        if e["threads"] > 0:
            a += ["--threads", str(e["threads"])]
        if e["llm_threads"] > 0:
            a += ["--llm-threads", str(e["llm_threads"])]
        return a

    def describe(self, variant=BASE):
        return {"name": self.name, "kind": self.kind, "model": os.path.basename(self.paths(variant)["llm"]),
                "cloud": False, "hotwords": True, "whole_window": self.ecfg["whole_max"] > 0,
                "applies_corrections": False}

    def config(self, variant=BASE):
        hot = vocabulary(self.cfg, variant)["hotwords"]
        return {"kind": self.kind, "argv": self.argv(variant),
                "files": {k: file_id(v) for k, v in self.paths(variant).items()},
                "whole_max": self.ecfg["whole_max"], "hotwords": file_sha(hot), "set": variant.describe()["set"]}

    def decode(self, rows, variant, work, emit, workers=1):
        argv = self.argv(variant)
        hw = ", ".join(read_hotwords(vocabulary(self.cfg, variant)["hotwords"]))
        hw = hw.replace("\t", " ").replace("\n", " ").replace("\r", " ")
        n = max(1, workers or self.ecfg.get("parallel") or 1)
        os.makedirs(work, mode=0o700, exist_ok=True)

        def one(k, part):
            done = set()

            def em(rid, out):
                done.add(rid)
                emit(rid, out)

            with open(os.path.join(work, f"p{k}.log"), "w") as log:
                res = Resident(argv, log)
                try:
                    res.start()
                    for r in part:
                        self._one(res, r, hw, em)
                except EngineError as e:
                    for r in part:
                        if r["id"] not in done:
                            emit(r["id"], {"text": None, "text_raw": None, "path": self._path(r),
                                           "latency_ms": None, "error": str(e)})
                finally:
                    res.stop()

        threads = [threading.Thread(target=one, args=(k, rows[k::n])) for k in range(n) if rows[k::n]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def _path(self, r):
        return "whole" if ((r.get("audio") or {}).get("dur_s") or 0) <= self.ecfg["whole_max"] else "chunked"

    def _one(self, res, r, hw, emit):
        wav = os.path.abspath(r["source"]["wav"])
        dur = (r.get("audio") or {}).get("dur_s") or 0
        whole = self._path(r) == "whole"
        out = {"path": self._path(r), "latency_ms": None}
        if any(c in wav for c in "\t\n\r"):
            emit(r["id"], {**out, "text": None, "text_raw": None, "error": "the WAV path has a tab or newline"})
            return
        req = f"{wav}\t{hw}" + ("\twhole" if whole else "") + "\n"
        for attempt in (0, 1):
            t0 = time.monotonic()
            try:
                reply, why = res.request(req, REPLY_BASE_S + 2 * dur)
            except EngineError as e:
                res.stop()
                if attempt:
                    raise
                res.log.write(f"# {e}; restarting and re-sending {r['id']}\n")
                res.start()
                continue
            ms = round((time.monotonic() - t0) * 1000)
            if why is not None:
                emit(r["id"], {**out, "text": None, "text_raw": None, "latency_ms": ms, "error": why})
            else:
                emit(r["id"], {**out, "text": clean(reply), "text_raw": reply, "latency_ms": ms, "error": None})
            return
