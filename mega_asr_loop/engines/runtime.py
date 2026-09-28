#!/usr/bin/env python3
"""The local runtimes behind the whisper-cpp, llama-server, mlx-audio, mlx-whisper, qwen-asr and sherpa engines.

    python runtime.py KIND MODEL [--opt key=value ...]

It serves llama-funasr-cli's resident protocol, so the loop drives every runtime the way it drives FunASR: `[ready]`
on stderr once the model is loaded; then per stdin line `wav<TAB>hotwords`, the text on one stdout line, with
`[stage] ok` (or `error: …`) and `[done]` on stderr. This file is standalone: it runs under the Python of the
runtime's own environment (the engine's `python` key), which need not have mega-asr-loop installed, and imports
each runtime only when that backend starts. The backends are mega-asr's scripts/asrbench/run.py's.

LLM decoders take a token cap (`max_tokens`): a low-bit decoder can loop on silence until its context fills.
"""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

_TAG = re.compile(r"<\|[^|>]*\|>")


def clean(text):
    return " ".join(_TAG.sub("", text or "").split())


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def serve_http(args, port, what, health=None, wait_s=600):
    """Start an HTTP server process; wait until its port accepts connections, or until GET health answers 200."""
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = []
    threading.Thread(target=lambda: [log.append(line) for line in p.stdout], daemon=True).start()
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"{what} exited: " + "".join(log[-20:]))
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            if health is None:
                return p
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{health}", timeout=2) as r:
                if r.status == 200:
                    return p
        except OSError:
            time.sleep(0.2)
    p.kill()
    raise RuntimeError(f"{what} did not open port {port}: " + "".join(log[-20:]))


def read_samples(path):
    import numpy as np
    import soundfile as sf
    s, sr = sf.read(path, dtype="float32")
    if s.ndim > 1:
        s = s.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz, want 16 kHz")
    return np.ascontiguousarray(s)


class Backend:
    def close(self):
        pass


class WhisperCpp(Backend):
    """whisper-server with the model loaded; one multipart POST per take, hotwords as the prompt."""

    def __init__(self, model, opts):
        self.port = int(opts.get("port") or 0) or free_port()
        args = [opts.get("bin") or "whisper-server", "-m", model, "--port", str(self.port), "-l",
                opts.get("language") or "auto", "-nt"] + opts.get("flags", "").split()
        self.p = serve_http(args, self.port, "whisper-server")

    def transcribe(self, wav, hotwords):
        b = uuid.uuid4().hex
        fields = {"response_format": "json", "temperature": "0.0"}
        if hotwords:
            fields["prompt"] = ", ".join(hotwords)
        body = [f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
                for k, v in fields.items()]
        body.append(f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                    "Content-Type: audio/wav\r\n\r\n".encode() + Path(wav).read_bytes() + b"\r\n")
        body.append(f"--{b}--\r\n".encode())
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/inference", data=b"".join(body),
                                     headers={"Content-Type": f"multipart/form-data; boundary={b}"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["text"].strip()

    def close(self):
        self.p.terminate()
        self.p.wait(10)


class LlamaServer(Backend):
    """llama.cpp llama-server with an audio mmproj (Qwen3-ASR GGUF): one chat request per take, hotwords as the
    system message, the reply's `language X<asr_text>` prefix cut, output capped at max_tokens."""

    def __init__(self, model, opts):
        self.port = int(opts.get("port") or 0) or free_port()
        self.max_tokens = int(opts.get("max_tokens") or 512)
        args = [opts.get("bin") or "llama-server", "-m", model, "--mmproj", opts["mmproj"], "--port", str(self.port),
                "-ngl", "99", "-c", "8192", "--no-webui"] + opts.get("flags", "").split()
        self.p = serve_http(args, self.port, "llama-server", health="/health")

    def transcribe(self, wav, hotwords):
        import base64
        msgs = [{"role": "system", "content": ", ".join(hotwords)}] if hotwords else []
        msgs.append({"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(Path(wav).read_bytes()).decode(), "format": "wav"}}]})
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps({"messages": msgs, "temperature": 0,
                                                      "max_tokens": self.max_tokens}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            text = json.load(r)["choices"][0]["message"]["content"]
        return text.split("<asr_text>", 1)[-1]

    def close(self):
        self.p.terminate()
        self.p.wait(10)


class MlxAudio(Backend):
    """mlx_audio.stt: Qwen3-ASR, GLM-ASR, FireRedASR2, SenseVoice and others on MLX."""

    def __init__(self, model, opts):
        from mlx_audio.stt.utils import load_model
        self.m = load_model(model, **({"model_type": opts["model_type"]} if opts.get("model_type") else {}))
        self.kw = {"max_tokens": int(opts.get("max_tokens") or 512)}
        if opts.get("language"):
            self.kw["language"] = opts["language"]
        if opts.get("itn"):
            self.kw["use_itn" if "sensevoice" in model.lower() else "itn"] = opts["itn"] == "1"

    def transcribe(self, wav, hotwords):
        kw = dict(self.kw, **({"hotwords": hotwords} if hotwords else {}))
        return self.m.generate(wav, **kw).text


class MlxWhisper(Backend):
    def __init__(self, model, opts):
        import mlx_whisper
        self.t, self.model, self.language = mlx_whisper.transcribe, model, opts.get("language") or None

    def transcribe(self, wav, hotwords):
        return self.t(wav, path_or_hf_repo=self.model, language=self.language,
                      initial_prompt=", ".join(hotwords) if hotwords else None)["text"]


class QwenASR(Backend):
    """The official qwen_asr package (PyTorch); hotwords as its context."""

    def __init__(self, model, opts):
        import torch
        from qwen_asr import Qwen3ASRModel
        self.m = Qwen3ASRModel.from_pretrained(model, dtype=getattr(torch, opts.get("dtype") or "bfloat16"),
                                               device_map=opts.get("device") or "mps",
                                               max_new_tokens=int(opts.get("max_tokens") or 512))
        self.language = opts.get("language") or None

    def transcribe(self, wav, hotwords):
        kw = {"context": ", ".join(hotwords)} if hotwords else {}
        return self.m.transcribe(audio=wav, language=self.language, **kw)[0].text


class Sherpa(Backend):
    """sherpa-onnx OfflineRecognizer; MODEL is the unpacked model dir, `model_kind` which recognizer it is."""

    def __init__(self, model, opts):
        import sherpa_onnx as so
        d = Path(model)
        def f(*pat):
            for g in pat:
                for p in sorted(d.glob(g)):
                    return str(p)
            raise FileNotFoundError(f"no {' or '.join(pat)} in {d}")

        kind = opts["model_kind"]
        lang = opts.get("language") or ""
        cap = int(opts.get("max_tokens") or 512)
        common = {"num_threads": int(opts.get("threads") or 4), "provider": opts.get("provider") or "cpu"}
        R = so.OfflineRecognizer
        if kind == "sense_voice":
            self.r = R.from_sense_voice(model=f("model.int8.onnx", "model.onnx"), tokens=f("tokens.txt"),
                                        use_itn=opts.get("itn", "1") == "1", language=lang or "auto", **common)
        elif kind == "paraformer":
            self.r = R.from_paraformer(paraformer=f("model.int8.onnx", "model.onnx"), tokens=f("tokens.txt"),
                                       **common)
        elif kind == "fire_red_asr":
            self.r = R.from_fire_red_asr(encoder=f("encoder.int8.onnx", "encoder.onnx"),
                                         decoder=f("decoder.int8.onnx", "decoder.onnx"), tokens=f("tokens.txt"),
                                         **common)
        elif kind == "dolphin_ctc":
            self.r = R.from_dolphin_ctc(model=f("model.int8.onnx", "model.onnx"), tokens=f("tokens.txt"), **common)
        elif kind == "whisper":
            self.r = R.from_whisper(encoder=f("*encoder.int8.onnx", "*encoder.onnx"),
                                    decoder=f("*decoder.int8.onnx", "*decoder.onnx"), tokens=f("*tokens.txt"),
                                    language=lang, **common)
        elif kind == "funasr_nano":
            self.r = R.from_funasr_nano(encoder_adaptor=f("encoder_adaptor*.onnx", "encoder*.onnx"),
                                        llm=f("llm*.onnx"), embedding=f("embedding*.onnx"),
                                        tokenizer=str(Path(f("**/tokenizer.json")).parent), max_new_tokens=cap,
                                        **common)
        elif kind == "qwen3_asr":  # its own defaults (128 new tokens) cut a 30 s take short
            self.r = R.from_qwen3_asr(conv_frontend=f("conv_frontend*.onnx"), encoder=f("encoder*.onnx"),
                                      decoder=f("decoder*.onnx"), tokenizer=str(Path(f("**/vocab.json")).parent),
                                      max_new_tokens=cap, max_total_len=cap + 1024, **common)
        elif kind == "transducer":
            self.r = R.from_transducer(encoder=f("encoder*.onnx"), decoder=f("decoder*.onnx"),
                                       joiner=f("joiner*.onnx"), tokens=f("tokens.txt"), **common)
        else:
            raise ValueError(f"sherpa model_kind {kind!r}")
        self.punct = None
        if opts.get("punct"):
            self.punct = so.OfflinePunctuation(so.OfflinePunctuationConfig(model=so.OfflinePunctuationModelConfig(
                ct_transformer=str(next(Path(opts["punct"]).glob("model*.onnx"))),
                num_threads=common["num_threads"])))

    def transcribe(self, wav, hotwords):
        s = self.r.create_stream()
        s.accept_waveform(16000, read_samples(wav))
        self.r.decode_stream(s)
        text = s.result.text
        return self.punct.add_punctuation(text) if self.punct and text else text


BACKENDS = {"whisper-cpp": WhisperCpp, "llama-server": LlamaServer, "mlx-audio": MlxAudio,
            "mlx-whisper": MlxWhisper, "qwen-asr": QwenASR, "sherpa": Sherpa}


def serve(be, out=sys.stdout, err=sys.stderr, lines=sys.stdin):
    print("[ready]", file=err, flush=True)
    for line in lines:
        wav, _, hw = line.rstrip("\n").partition("\t")
        terms = [t.strip() for t in hw.split("\t")[0].split(",") if t.strip()]
        try:
            text = clean(be.transcribe(wav, terms))
            print("[stage] ok", file=err, flush=True)
        except Exception as e:  # the protocol answers every line
            text = ""
            print(f"error: {type(e).__name__}: {e}"[:300].replace("\n", " "), file=err, flush=True)
        print(text.replace("\n", " "), file=out, flush=True)
        print("[done]", file=err, flush=True)


def main(argv=None):
    # Run as a script, this file's folder comes first on sys.path, and the loop's engine modules there (mlx.py,
    # qwen_asr.py, whisper.py) would shadow the runtimes' own packages of the same names.
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != here]
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] not in BACKENDS:
        sys.exit(f"usage: runtime.py {{{','.join(BACKENDS)}}} MODEL [--opt key=value ...]")
    kind, model, rest = argv[0], argv[1], argv[2:]
    opts = {}
    while rest:
        flag = rest.pop(0)
        if flag != "--opt" or not rest or "=" not in rest[0]:
            sys.exit(f"runtime.py: expected --opt key=value, got {flag!r}")
        k, v = rest.pop(0).split("=", 1)
        opts[k] = v
    try:
        be = BACKENDS[kind](model, opts)
    except Exception as e:
        print(f"error: {kind} did not start: {type(e).__name__}: {e}"[:500], file=sys.stderr, flush=True)
        sys.exit(2)
    try:
        serve(be)
    finally:
        be.close()


if __name__ == "__main__":
    main()
