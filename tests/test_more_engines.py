"""U12's engines against stub processes: no runtime, server, cloud call or app is real here."""
import gzip
import json
import socket
import struct
import sys
import threading
from pathlib import Path

import pytest

from mega_asr_loop import config as C
from mega_asr_loop import engines as E
from mega_asr_loop import record as R
from mega_asr_loop import sources
from mega_asr_loop.engines import runtime
from synthaudio import quiet, speechlike

HERE = Path(__file__).resolve().parent


def wrap(path, script):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / script}" "$@"\n')
    path.chmod(0o755)
    return path


def lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()] if Path(p).exists() else []


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Three takes (two speech-like, one silent) in a folder source, hotwords, and the stubs' logs."""
    monkeypatch.setenv("PYTHONPATH", str(HERE / "stubs"))
    for k in ("FAKE_RT_LOG", "FAKE_HTTP_LOG", "FAKE_SPOKENLY_LOG"):
        monkeypatch.setenv(k, str(tmp_path / f"{k.lower()}.jsonl"))
    monkeypatch.setenv("FAKE_DEFAULTS_FILE", str(tmp_path / "prefs.json"))
    rec = tmp_path / "rec"
    rec.mkdir()
    speechlike(rec / "20260301-a.wav", 15, dur_s=6.0, seed=1)
    speechlike(rec / "20260301-b.wav", 20, dur_s=6.0, seed=2)
    quiet(rec / "20260301-quiet.wav")  # no speech: the gate's case
    (tmp_path / "hotwords.txt").write_text("Nimbus\nOrbitly\n")
    (tmp_path / "model.bin").write_bytes(b"ggml")
    (tmp_path / "mmproj.gguf").write_bytes(b"gguf")
    for f in ("encoder_adaptor.int8.onnx", "llm.int8.onnx", "embedding.int8.onnx", "tokenizer/tokenizer.json",
              "model.int8.onnx", "tokens.txt"):
        (tmp_path / "sherpa-model" / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "sherpa-model" / f).write_bytes(b"")
    (tmp_path / "key").write_text("test-key-123\n")
    wrap(tmp_path / "bin" / "whisper-server", "fake-http-asr")
    wrap(tmp_path / "bin" / "llama-server", "fake-http-asr")
    wrap(tmp_path / "bin" / "spokenly", "fake-spokenly")
    wrap(tmp_path / "bin" / "defaults", "fake-defaults")
    return tmp_path


def profile(env, engines):
    p = env / "config.toml"
    p.write_text(f'[profile]\ndata = "{env / "root"}"\n[[source]]\nkind = "folder"\npath = "{env / "rec"}"\n'
                 f'[vocabulary]\nhotwords = "{env / "hotwords.txt"}"\n' + engines)
    cfg = C.load(p)
    C.ensure_data_root(cfg["profile"]["data"])
    sources.ingest(cfg)
    return cfg


def outputs(cfg, name):
    rows = R.load(cfg["profile"]["data"])
    return {rid.split(":", 1)[1]: next(o for o in r["outputs"] if o["engine"] == name) for rid, r in rows.items()}


def test_whisper_cpp_and_llama_server_against_a_stub_server(env):
    cfg = profile(env, f'[engine.whisper]\nkind = "whisper-cpp"\nbin = "{env}/bin/whisper-server"\n'
                       f'model = "{env}/model.bin"\nvad_gate = false\n'
                       f'[engine.qwen-gguf]\nkind = "llama-server"\nbin = "{env}/bin/llama-server"\n'
                       f'model = "{env}/model.bin"\nmmproj = "{env}/mmproj.gguf"\nmax_tokens = 64\n')
    s = E.run(cfg, "whisper")
    assert (s["decoded"], s["failed"]) == (3, 0)
    w = outputs(cfg, "whisper")
    assert w["20260301-a"]["text"] == f"whisper model.bin bytes={(env / 'rec/20260301-a.wav').stat().st_size} " \
                                      f"prompt=Nimbus, Orbitly"
    assert w["20260301-a"]["path"] == "whole" and w["20260301-a"]["kind"] == "decoded"
    s = E.run(cfg, "qwen-gguf")
    assert (s["decoded"], s["failed"]) == (3, 0)
    q = outputs(cfg, "qwen-gguf")
    assert q["20260301-b"]["text"] == "llama model.bin max=64 sys=Nimbus, Orbitly"  # the language prefix is cut
    assert q["20260301-quiet"]["text"] == "" and "not sent" in q["20260301-quiet"]["gate"]
    log = lines(env / "fake_http_log.jsonl")
    chats = [x for x in log if x.get("path") == "/v1/chat/completions"]
    assert len(chats) == 2 and all(x["max_tokens"] == 64 for x in chats)  # the silent take never reached it
    started = [x["argv"] for x in log if "argv" in x]
    assert any("--mmproj" in a and a[a.index("--mmproj") + 1].endswith("mmproj.gguf") for a in started)


@pytest.mark.parametrize("table, rt, expect", [
    ('kind = "mlx-audio"\nmodel = "hub/qwen3-asr-8bit"\nlanguage = "zh"\n', "mlx-audio",
     "mlx-audio {wav} max=512 hw=Nimbus,Orbitly"),
    ('kind = "mlx-whisper"\nmodel = "hub/whisper-large-v3"\n', "mlx-whisper",
     "mlx-whisper {wav} prompt=Nimbus, Orbitly"),
    ('kind = "qwen-asr"\nmodel = "hub/Qwen3-ASR-1.7B"\nmax_tokens = 256\n', "qwen-asr",
     "qwen {wav} ctx=Nimbus, Orbitly"),
    ('kind = "sherpa"\nmodel = "{env}/sherpa-model"\nmodel_kind = "funasr_nano"\nmax_tokens = 128\n', "sherpa",
     "sherpa funasr_nano samples=96000"),
])
def test_in_process_runtimes_through_runtime_py(env, table, rt, expect):
    cfg = profile(env, "[engine.e]\n" + table.replace("{env}", str(env)))
    s = E.run(cfg, "e")
    assert (s["decoded"], s["failed"]) == (3, 0), s
    o = outputs(cfg, "e")
    assert o["20260301-a"]["text"] == expect.format(wav="20260301-a.wav")
    assert o["20260301-quiet"]["text"] == "" and o["20260301-quiet"]["gate"].startswith("speech 0.00 s")
    log = lines(env / "fake_rt_log.jsonl")
    assert all(x["rt"] == rt for x in log) and not any("quiet" in str(x.get("wav")) for x in log)
    load = next((x for x in log if x.get("call") == "load"), {})
    if rt == "mlx-audio":
        assert [x["max_tokens"] for x in log if x.get("call") == "generate"] == [512, 512]
        assert all(x["language"] == "zh" for x in log if x.get("call") == "generate")
    if rt == "qwen-asr":
        assert load["max_new_tokens"] == 256 and load["device_map"] == "mps" and load["dtype"] == "bfloat16"
    if rt == "sherpa":
        assert load["how"] == "funasr_nano" and load["max_new_tokens"] == 128


def test_the_gate_can_be_turned_off_and_a_missing_runtime_is_named(env):
    cfg = profile(env, '[engine.e]\nkind = "mlx-whisper"\nmodel = "hub/w"\nvad_gate = false\n'
                       '[engine.bad]\nkind = "whisper-cpp"\nbin = "no-such-whisper-server"\n'
                       f'model = "{env}/model.bin"\n')
    assert E.run(cfg, "e")["decoded"] == 3
    assert any("quiet" in x["wav"] for x in lines(env / "fake_rt_log.jsonl"))
    with pytest.raises(E.Unavailable, match="no-such-whisper-server is not installed"):
        E.run(cfg, "bad")


def test_a_runtime_that_fails_to_start_fails_its_takes_not_the_batch(env):
    cfg = profile(env, '[engine.e]\nkind = "sherpa"\nmodel = "' + str(env / "sherpa-model") +
                  '"\nmodel_kind = "sense_voice"\npython = "' + sys.executable + '"\n')
    cfg["engine"]["e"]["model_kind"] = "bogus"
    with pytest.raises(E.Unavailable, match="model_kind must be one of"):
        E.run(cfg, "e")


def test_runtime_serve_answers_every_line():
    class Be:
        def transcribe(self, wav, hw):
            if wav == "bad":
                raise ValueError("boom\nline")
            return f"<|zh|> ok {wav} {'+'.join(hw)}"

    out, err = [], []

    class W:
        def __init__(self, sink):
            self.sink = sink

        def write(self, s):
            self.sink.append(s)

        def flush(self):
            pass

    runtime.serve(Be(), W(out), W(err), ["a.wav\tx, y\n", "bad\t\n"])
    assert "".join(out).splitlines() == ["ok a.wav x+y", ""]
    e = "".join(err).splitlines()
    assert e[0] == "[ready]" and e[1:3] == ["[stage] ok", "[done]"] and e[3].startswith("error: ValueError: boom line")


# --- Volcengine -------------------------------------------------------------------------------------------------


class VolcStub:
    """A ws:// server speaking Seed-ASR's binary frames: checks the key, reads the request and the audio, answers
    `volc <audio bytes> hw=<n>`; `error=True` answers with a server error frame."""

    def __init__(self, error=False):
        self.error, self.calls = error, []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.one, args=(c,), daemon=True).start()

    @staticmethod
    def read_frame(c, buf):
        def need(n):
            while len(buf[0]) < n:
                buf[0] += c.recv(65536)
            out, buf[0] = buf[0][:n], buf[0][n:]
            return out
        b0, b1 = need(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", need(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", need(8))[0]
        mask = need(4)
        return bytes(b ^ mask[i % 4] for i, b in enumerate(need(n)))

    def one(self, c):
        head = b""
        while b"\r\n\r\n" not in head:
            head += c.recv(4096)
        head, rest = head.split(b"\r\n\r\n", 1)
        hdrs = dict(line.split(": ", 1) for line in head.decode().split("\r\n")[1:])
        c.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
        buf = [rest]
        first = self.read_frame(c, buf)
        req = json.loads(gzip.decompress(first[8:]))
        audio = 0
        while True:
            f = self.read_frame(c, buf)
            audio += len(gzip.decompress(f[8:]))
            if f[1] & 0x0F == 2:
                break
        self.calls.append({"key": hdrs.get("X-Api-Key"), "req": req, "audio": audio})
        if self.error:
            msg = b"quota exhausted"
            payload = bytes([0x11, 0xF0, 0x10, 0]) + struct.pack(">II", 45000001, len(msg)) + msg
        else:
            hw = json.loads(req["request"].get("corpus", {}).get("context", '{"hotwords": []}'))["hotwords"]
            body = gzip.compress(json.dumps({"result": {"text": f"volc {audio} hw={len(hw)}"}}).encode())
            payload = bytes([0x11, (9 << 4) | 3, 0x11, 0]) + struct.pack(">i", -1) + struct.pack(">I", len(body)) + body
        c.sendall(bytes([0x82, 126]) + struct.pack(">H", len(payload)) + payload if len(payload) > 125
                  else bytes([0x82, len(payload)]) + payload)
        c.close()


def volc_profile(env, port, extra=""):
    return profile(env, f'[engine.volc]\nkind = "volc-seedasr"\nkey_file = "{env}/key"\ncloud = true\n'
                        f'ceiling_hours = 1.0\nurl = "ws://127.0.0.1:{port}/api/v3/plan/sauc/bigmodel_nostream"\n'
                        + extra)


def test_volc_speaks_the_seed_asr_protocol_to_a_stub(env):
    stub = VolcStub()
    cfg = volc_profile(env, stub.port)
    s = E.run(cfg, "volc")
    assert (s["decoded"], s["failed"]) == (3, 0) and s["cloud"] and s["hours_sent"] > 0
    o = outputs(cfg, "volc")
    assert o["20260301-a"]["text"] == "volc 192000 hw=2"  # 6 s of 16 kHz PCM16, every byte sent
    assert {c["key"] for c in stub.calls} == {"test-key-123"}
    r = stub.calls[0]["req"]["request"]
    assert r["model_name"] == "bigmodel" and r["enable_ddc"] is False
    assert json.loads(r["corpus"]["context"]) == {"hotwords": [{"word": "Nimbus"}, {"word": "Orbitly"}]}
    ledger = lines(Path(cfg["profile"]["data"]) / "cloud.jsonl")
    assert [x["status"] for x in ledger] == ["sending", "sent"] and ledger[-1]["decoded"] == 3


def test_a_volc_server_error_is_the_takes_error(env):
    stub = VolcStub(error=True)
    s = E.run(volc_profile(env, stub.port), "volc")
    assert s["failed"] == 3


def test_cloud_engines_refuse_without_opt_in_before_any_call(env):
    stub = VolcStub()
    for table in (f'kind = "volc-seedasr"\nkey_file = "{env}/key"\n', 'kind = "spokenly-app"\nmodel = "m"\n'):
        with pytest.raises(C.ConfigError, match="sends audio to a cloud service; opt in with cloud = true"):
            C.parse(f"[engine.x]\n{table}", "p.toml")
    cfg = volc_profile(env, stub.port)
    cfg["engine"]["volc"]["cloud"] = False  # a profile edited behind the parser's back
    with pytest.raises(E.CloudRefused, match="set cloud = true"):
        E.run(cfg, "volc")
    cfg = volc_profile(env, stub.port, "")
    cfg["engine"]["volc"]["ceiling_hours"] = 0.001
    with pytest.raises(E.CloudRefused, match="over the profile's ceiling"):
        E.run(cfg, "volc")
    cfg["engine"]["spk"] = {"kind": "spokenly-app", "cloud": False, "ceiling_hours": 1.0, "model": "m",
                            "cli": str(env / "bin/spokenly"), "defaults": str(env / "bin/defaults"), "timeout": 60}
    with pytest.raises(E.CloudRefused):
        E.run(cfg, "spk")
    assert stub.calls == [] and lines(env / "fake_spokenly_log.jsonl") == []


# --- Spokenly app -----------------------------------------------------------------------------------------------


def spokenly_profile(env, model):
    return profile(env, f'[engine.spk]\nkind = "spokenly-app"\nmodel = "{model}"\ncloud = true\nceiling_hours = 1.0\n'
                        f'cli = "{env}/bin/spokenly"\ndefaults = "{env}/bin/defaults"\n')


def test_spokenly_app_switches_the_file_model_and_restores_the_prefs(env):
    prefs = env / "prefs.json"
    before = {"fileTranscriptionVoiceModelID": {"data": json.dumps("soniox-stt").encode().hex()},
              "whisperLanguage": "zh"}
    prefs.write_text(json.dumps(before, sort_keys=True))
    cfg = spokenly_profile(env, "ggml-large-v3-turbo")
    s = E.run(cfg, "spk")
    assert (s["decoded"], s["failed"]) == (3, 0)
    assert outputs(cfg, "spk")["20260301-a"]["text"] == "spokenly ggml-large-v3-turbo 20260301-a.wav"
    assert {x["model"] for x in lines(env / "fake_spokenly_log.jsonl")} == {"ggml-large-v3-turbo"}
    assert json.loads(prefs.read_text()) == before  # whisperPrompt, set for the run, is gone again


def test_spokenly_app_stops_when_the_app_rewrites_the_model(env, monkeypatch):
    monkeypatch.setenv("FAKE_SPOKENLY_REWRITE", "premium-x:whisper-v3")
    cfg = spokenly_profile(env, "premium-x")
    s = E.run(cfg, "spk")
    assert s["failed"] == 3 and len(lines(env / "fake_spokenly_log.jsonl")) == 1  # one call, then it stops
    errs = {o["error"] for o in outputs(cfg, "spk").values()}
    assert len(errs) == 1 and errs.pop().startswith("model_rewritten: the app ran whisper-v3 for premium-x")
    assert json.loads((env / "prefs.json").read_text()) == {}  # the pref it set is deleted again
