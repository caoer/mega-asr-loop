"""Source adapters: each turns one kind of recording collection into take rows (docs/record.md).

`ingest(cfg)` runs every source the profile declares and merges its rows into takes.jsonl. Adapters are
idempotent and incremental: a rerun adds new recordings and updates facts, and reuses a stored row's audio facts
(sha256 included) while the file's size and mtime are unchanged. A missing source path skips that source, named;
the others proceed.

What a source says about the words is a label row, never a take field: the `reference` table an adapter returns
(a user's label or pre-send edit) and every text it recorded as a label (Spokenly, a folder's .txt, Superwhisper's
raw output: tier `engine`) go to labels.jsonl, and the take's `reference` is the view `labels resolve` writes from
them.
"""
import hashlib
import os
import struct

from .. import config as C
from .. import dataset as D
from .. import labels as L
from .. import record as R


def wav_info(path):
    """{sr, channels, bits, dur_s} from a RIFF/WAVE header, chunk by chunk (fmt and data need not be at fixed
    offsets). A data size of 0 or 0xFFFFFFFF, or one past the end of the file, as a writer that was cut leaves it,
    is taken from the file's length. Raises ValueError for a file that is not a readable PCM WAV."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            raise ValueError("not a RIFF/WAVE file")
        fmt = data_len = None
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            cid, n = h[:4], struct.unpack("<I", h[4:])[0]
            if cid == b"fmt ":
                b = f.read(n)
                if len(b) < 16:
                    raise ValueError("short fmt chunk")
                _tag, ch, sr, _rate, _align, bits = struct.unpack("<HHIIHH", b[:16])
                fmt = (sr, ch, bits)
                if n % 2:
                    f.read(1)
            elif cid == b"data":
                avail = size - f.tell()
                data_len = n if 0 < n <= avail else avail
                break
            else:
                f.seek(n + n % 2, 1)
    if fmt is None or data_len is None:
        raise ValueError("no fmt or data chunk")
    sr, ch, bits = fmt
    if not (sr and ch and bits):
        raise ValueError(f"bad fmt: {sr} Hz, {ch} channel(s), {bits} bits")
    frame = ch * ((bits + 7) // 8)
    return {"sr": sr, "channels": ch, "bits": bits, "dur_s": round(data_len // frame / sr, 3)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def audio_facts(path, known=None):
    """The row's `audio` table for the file the loop measures and decodes; `known` is the stored row, whose facts
    are reused while size and mtime are unchanged. An unreadable file gives {error}, never an exception."""
    if not path or not os.path.isfile(path):
        return {"error": f"audio missing: {path}"}
    st = os.stat(path)
    old = (known or {}).get("audio") or {}
    if old.get("size") == st.st_size and old.get("mtime_ns") == st.st_mtime_ns and old.get("sha256"):
        return old
    try:
        info = wav_info(path)
    except (OSError, ValueError, struct.error) as e:
        return {"error": f"audio unreadable: {e}", "size": st.st_size}
    return {**info, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256(path)}


def _adapter(kind):
    from . import folder, megavoice, spokenly, superwhisper
    return {"folder": folder, "megavoice": megavoice, "spokenly": spokenly, "superwhisper": superwhisper}[kind]


def ingest(cfg, labels_are_truth=False, workers=None):
    """Run every declared source and merge its rows into the store. Returns one summary per source:
    {source, kind, rows, added, updated, total, skipped, notes}."""
    data = C.ensure_data_root(cfg["profile"]["data"])
    known = R.load(data)
    seen = {}
    out = []
    for i, src in enumerate(cfg["source"]):
        name = f"source[{i}] ({src['kind']})"
        summary = {"source": name, "kind": src["kind"], "rows": 0, "skipped": 0, "notes": []}
        adapter = _adapter(src["kind"])
        rows, notes = adapter.rows(src, cfg, known, labels_are_truth=labels_are_truth,
                                                 workers=workers)
        summary["notes"] += notes
        keep = []
        for r in rows:
            if r["id"] in seen:
                summary["skipped"] += 1
                summary["notes"].append(f"{r['id']}: already read from {seen[r['id']]}; skipped")
                continue
            seen[r["id"]] = name
            keep.append(r)
        summary["rows"] = len(keep)
        at = D.now()
        labs = [lab for r in keep for lab in L.source_labels(r, at)]
        if hasattr(adapter, "labels"):  # an adapter whose recorded text needs more than the generic rule
            labs += adapter.labels(keep)
        rows = [{k: v for k, v in r.items() if k != "reference"} for r in keep]
        summary.update(R.merge(data, rows) if rows else {"added": 0, "updated": 0, "total": len(known)})
        if labs:
            summary["labels"] = R.append_labels(data, labs)["added"]
            summary["references"] = L.resolve_references(data, ids=[lab["target"] for lab in labs])["written"]
        out.append(summary)
    return out
