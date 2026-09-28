"""The volc-seedasr engine (cloud): Volcengine Seed-ASR over its websocket in no-stream mode, one final result per
take. Audio leaves the machine, so the profile must opt it in (`cloud = true`) and the loop's cloud gate applies.

`key_file` holds the API key, sent as X-Api-Key: megavoice's Doubao key file works as it is. The default `url` is
the Agent Plan endpoint that key belongs to; set `url` for the pay-as-you-go one. The request is megavoice's (ITN
and punctuation on, `ddc` as set), with hotwords as its `corpus.context`. The protocol client is the one in
mega-asr's scripts/spokenly/retranscribe.py.
"""
import base64
import gzip
import json
import os
import socket
import ssl
import struct
import threading
import time
import uuid
import wave
from urllib.parse import urlparse

from .base import BASE, Engine, EngineError, Unavailable, file_sha, read_hotwords, vocabulary

PLAN_URL = "wss://openspeech.bytedance.com/api/v3/plan/sauc/bigmodel_nostream"
CHUNK = 6400  # 200 ms of 16 kHz s16 mono


def frame(msg_type, flags, serial, payload):
    body = gzip.compress(payload)
    return bytes([0x11, (msg_type << 4) | flags, (serial << 4) | 1, 0]) + struct.pack(">I", len(body)) + body


def parse(data):
    """(is_last, json payload or None); raises EngineError on a server error frame."""
    hsize = (data[0] & 0x0F) * 4
    msg_type, flags = data[1] >> 4, data[1] & 0x0F
    serial, compress = data[2] >> 4, data[2] & 0x0F
    rest = data[hsize:]
    if msg_type == 0xF:
        code, size = struct.unpack(">II", rest[:8])
        msg = rest[8:8 + size]
        if compress == 1:
            msg = gzip.decompress(msg)
        raise EngineError(f"volc {code}: {msg.decode('utf-8', 'replace')[:300]}")
    if flags & 1:
        rest = rest[4:]  # sequence number
    if len(rest) < 4:
        return bool(flags & 2), None
    size = struct.unpack(">I", rest[:4])[0]
    body = rest[4:4 + size]
    if compress == 1 and body:
        body = gzip.decompress(body)
    return bool(flags & 2), (json.loads(body) if serial == 1 and body else None)


class WebSocket:
    """A minimal RFC 6455 client: binary frames out, whole messages in; wss:// over TLS, ws:// plain."""

    def __init__(self, url, headers, timeout):
        u = urlparse(url)
        tls = u.scheme == "wss"
        raw = socket.create_connection((u.hostname, u.port or (443 if tls else 80)), timeout=timeout)
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=u.hostname) if tls else raw
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [f"GET {u.path or '/'} HTTP/1.1", f"Host: {u.hostname}", "Upgrade: websocket", "Connection: Upgrade",
                 f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13"] + [f"{k}: {v}" for k, v in headers.items()]
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EngineError("websocket: connection closed during the handshake")
            resp += chunk
        head, self.buf = resp.split(b"\r\n\r\n", 1)
        status = head.split(b"\r\n", 1)[0].decode()
        if " 101 " not in status + " ":
            raise EngineError(f"websocket handshake: {status} {head.decode('utf-8', 'replace')[-300:]}")

    def send(self, payload, opcode=2):
        n = len(payload)
        hdr = bytes([0x80 | opcode])
        if n < 126:
            hdr += bytes([0x80 | n])
        elif n < 65536:
            hdr += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            hdr += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        self.sock.sendall(hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def _read(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EngineError("websocket: connection closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        msg = b""
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            data = self._read(n)
            if mask:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            op = b0 & 0x0F
            if op == 8:
                raise EngineError(f"websocket closed by the server: {data[2:].decode('utf-8', 'replace')!r}")
            if op == 9:
                self.send(data, opcode=10)
                continue
            if op == 10:
                continue
            msg += data
            if b0 & 0x80:
                return msg

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class Volc(Engine):
    kind = "volc-seedasr"

    def key(self):
        p = self.ecfg["key_file"]
        try:
            k = open(p, encoding="utf-8").read().strip()
        except OSError:
            raise Unavailable(f"engine {self.name}: no key file at {p}") from None
        if not k:
            raise Unavailable(f"engine {self.name}: the key file {p} is empty")
        return k

    def describe(self, variant=BASE):
        return {"name": self.name, "kind": self.kind, "model": self.ecfg["model"], "cloud": True, "hotwords": True,
                "whole_window": True, "applies_corrections": False}

    def config(self, variant=BASE):
        return {"kind": self.kind, "url": self.ecfg["url"], "model": self.ecfg["model"],
                "resource_id": self.ecfg["resource_id"], "ddc": self.ecfg["ddc"],
                "hotwords": file_sha(vocabulary(self.cfg, variant)["hotwords"]), "set": variant.describe()["set"]}

    def request(self, hotwords):
        req = {"user": {"uid": "mega-asr-loop"},
               "audio": {"format": "pcm", "codec": "raw", "rate": 16000, "bits": 16, "channel": 1},
               "request": {"model_name": self.ecfg["model"], "enable_itn": True, "enable_punc": True,
                           "enable_ddc": self.ecfg["ddc"], "show_utterances": False}}
        if hotwords:
            req["request"]["corpus"] = {"context": json.dumps({"hotwords": [{"word": w} for w in hotwords]},
                                                              ensure_ascii=False)}
        return json.dumps(req, ensure_ascii=False).encode()

    def transcribe(self, wav, key, hotwords):
        with wave.open(wav) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                raise EngineError(f"unsupported format {w.getframerate()}/{w.getnchannels()}/{w.getsampwidth()}")
            pcm = w.readframes(w.getnframes())
        headers = {"X-Api-Key": key, "X-Api-Resource-Id": self.ecfg["resource_id"],
                   "X-Api-Connect-Id": str(uuid.uuid4())}
        for attempt in range(4):  # the account's concurrency quota counts a just-closed stream for a moment
            ws = WebSocket(self.ecfg["url"], headers, self.ecfg["timeout"])
            try:
                ws.send(frame(1, 0, 1, self.request(hotwords)))
                chunks = [pcm[i:i + CHUNK] for i in range(0, len(pcm), CHUNK)] or [b""]
                for i, c in enumerate(chunks):
                    ws.send(frame(2, 2 if i == len(chunks) - 1 else 0, 0, c))
                text = None
                while True:
                    last, payload = parse(ws.recv())
                    if payload and "result" in payload:
                        text = payload["result"].get("text", "")
                    if last:
                        return text or ""
            except EngineError as e:
                if "quota exceeded for types: concurrency" not in str(e) or attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
            finally:
                ws.close()

    def decode(self, rows, variant, work, emit, workers=1):
        key = self.key()
        hw = read_hotwords(vocabulary(self.cfg, variant)["hotwords"])
        n = max(1, workers or self.ecfg.get("parallel") or 1)

        def one(part):
            for r in part:
                t0 = time.monotonic()
                try:
                    text, err = self.transcribe(os.path.abspath(r["source"]["wav"]), key, hw), None
                except (EngineError, OSError, wave.Error, EOFError) as e:
                    text, err = None, str(e)[:300] or type(e).__name__
                emit(r["id"], {"text": text, "text_raw": text, "path": "whole", "error": err,
                               "latency_ms": round((time.monotonic() - t0) * 1000)})

        threads = [threading.Thread(target=one, args=(rows[k::n],)) for k in range(n) if rows[k::n]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
