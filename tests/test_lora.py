import hashlib
import json
import shutil
from pathlib import Path

import pytest

from fakewav import write_wav
from mega_asr_loop import cli
from mega_asr_loop import config as C
from mega_asr_loop import export as X
from mega_asr_loop import predict as P
from mega_asr_loop import private
from mega_asr_loop import record as R
from mega_asr_loop import sources
from mega_asr_loop.split import unit_hash
from mega_asr_loop.tune import lora_funasr_nano as L
from test_predict import PREDICTION, ROWS, wrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HELDOUT = {"20260310-h1": "please deploy Nimbus today", "20260310-h2": "Orbitly 的延迟很低"}


def test_recipe_holds_no_private_value():
    hits = [h for h in private.scan(ROOT) if h[0].startswith("recipes/")]
    assert hits == []


@pytest.fixture
def env(tmp_path, monkeypatch):
    """The fixture folder (dev, its texts the references) and two held-out takes, a fake FunASR root."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    rec = tmp_path / "rec"
    rec.mkdir()
    for n, txt in enumerate(sorted((HERE / "fixtures" / "folder").glob("*.txt"))):
        shutil.copy(txt, rec / txt.name)
        write_wav(rec / (txt.stem + ".wav"), 2.0 + n, freq=180 + 60 * n)
    for n, (stem, text) in enumerate(HELDOUT.items()):
        (rec / f"{stem}.txt").write_text(text + "\n")
        write_wav(rec / f"{stem}.wav", 1.5, freq=400 + 50 * n)
    texts = {f"{X.file_name({'id': 'dir:' + t.stem, 'source': {'day': None}})}.wav": t.read_text().strip()
             for t in rec.glob("2026030*.txt")}  # the prepared segments decode to their labels
    (tmp_path / "texts.json").write_text(json.dumps(texts, ensure_ascii=False))
    monkeypatch.setenv("FAKE_ENGINE_TEXTS", str(tmp_path / "texts.json"))
    voc = tmp_path / "voc"
    voc.mkdir()
    (voc / "hotwords.txt").write_text("Nimbus\nOrbitly\n")
    (voc / "corrections.tsv").write_text("orbit lee\tOrbitly\n")
    (voc / "vocabulary.tsv").write_text("# term\twhat it is\nNimbus\ta product\nOrbitly\ta service\n")
    root = tmp_path / "funasr"
    wrap(root / "bin" / "llama-funasr-cli", "fake-engine")
    (root / "models").mkdir()
    for m in ("funasr-encoder-f16.gguf", L.LLM, "fsmn-vad.gguf"):
        (root / "models" / m).write_bytes(b"GGUF")
    p = tmp_path / "config.toml"
    p.write_text(f"""
[profile]
data = "{tmp_path / 'root'}"
[speaker]
description = "one speaker, Mandarin with English product names"
[[source]]
kind = "folder"
path = "{rec}"
text = true
[vocabulary]
hotwords = "{voc / 'hotwords.txt'}"
corrections = "{voc / 'corrections.tsv'}"
terms = "{voc / 'vocabulary.tsv'}"
[engine.cli]
kind = "funasr-cli"
root = "{root}"
""")
    cfg = C.load(p)
    sources.ingest(cfg, labels_are_truth=True)
    R.merge(cfg["profile"]["data"], [{"id": r, "split": {"tag": "heldout" if "-h" in r else "dev", "rule": "test"}}
                                     for r in R.load(cfg["profile"]["data"])])
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "Nimbus": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    return cfg


def labels(cfg, tmp_path, fmt="folder"):
    """A folder export with one dev day in train and the other in valid."""
    days = {d: unit_hash("v1:valid", d) for d in ("2026-03-03", "2026-03-04")}
    out = tmp_path / f"export-{fmt}"
    X.export(cfg, fmt=fmt, label="reference", tier="reviewed", valid=sum(days.values()) / 2, out=out)
    return out, min(days, key=days.get).replace("-", "")


def sealed(cfg, rid, labels=None):
    P.new(cfg, rid, engine="cli", labels=labels)
    run = P.Run(cfg, rid)
    (run.dir / "gate.toml").write_text((run.dir / "gate.toml").read_text().replace("resamples = 10000",
                                                                                  "resamples = 200"))
    (run.dir / "prediction.md").write_text(PREDICTION.format(run=rid, rows="\n".join(ROWS)))
    P.seal(cfg, rid)
    return run


def test_bundle_receive_pick_on_the_fixture_folder(tmp_path, env, capsys):
    exp, valid_day = labels(env, tmp_path)
    run = sealed(env, "r1", labels=exp)
    cfg = ["--config", env["_path"]]
    assert cli.main(cfg + ["tune", "lora-funasr-nano", "bundle", "--run", "r1", "--name", "lr1",
                           "--tokenizer", str(tmp_path / "tokenizer.json")]) == 0
    out = capsys.readouterr().out
    b = Path(env["profile"]["data"]) / "lora" / "lr1"
    info = json.loads((b / "bundle.json").read_text())
    assert info["convention"]["labels"] == {"user": 2} and info["llm_key"] == "llm"
    rows = {p: [json.loads(x) for x in (b / "data" / f"{p}.jsonl").read_text().splitlines()] for p in ("train", "valid")}
    assert len(rows["train"]) == len(rows["valid"]) == 1 and rows["valid"][0]["key"].startswith(valid_day)
    assert sorted(p.name for p in (b / "data" / "seg").glob("*.wav")) == sorted(
        r["key"] + ".wav" for p in rows.values() for r in p)
    en = next(r for p in rows.values() for r in p if "Nimbus" in r["messages"][2]["content"])
    assert "热词列表：[" in en["messages"][1]["content"] and "Nimbus" in en["messages"][1]["content"]
    assert (b / "recipe" / "finetune.sh").is_file() and info["recipe"]["clean.py"]
    # prepare trained on the store's own segments (cut by `segment` for takes the export found uncut), never its own
    data = env["profile"]["data"]
    segs, stored = R.load_segments(data), R.load_labels(data)
    prep = [json.loads(x) for x in (b / "data" / "segments.jsonl").read_text().splitlines()]
    assert len(prep) == 2 and all(x["segment"] in segs and (x["category"], x["slice"]) == ("whole", "whole")
                                  for x in prep)
    assert info["categories"] == {"whole": {"segments": 2, "kept": 2}}
    # labels ingest-recipe ran: clean's texts are derived rows on those segments, from the export's labels
    exp_info = json.loads((exp / "export.json").read_text())
    assert info["store"]["labels"] == exp_info["labels"] and all(i in stored for i in exp_info["labels"])
    derived = [stored[i] for i in info["store"]["derived_labels"]]
    assert sorted(x["target"] for x in derived) == sorted(x["segment"] for x in prep)
    assert all(x["pass"] == "clean" and x["derived_from"][0] in exp_info["labels"] and x["tier"] == "label"
               for x in derived)
    decs = R.load_decisions(data)
    assert sorted(decs[i]["target"] for i in info["store"]["derived_decisions"]) == sorted(x["segment"] for x in prep)
    assert info["store"]["unmapped"] == []
    # the runbook prints without a GPU: send, train, export per checkpoint, receive, delete, pick
    for s in (str(b), "finetune.sh", "export.py\" --ckpt", "replay.py\" mix", "receive --run r1 --name lr1 --gpu",
              "rm -rf", "--host-deleted", "pick --run r1 --name lr1"):
        assert s in out, s
    assert cli.main(cfg + ["tune", "lora-funasr-nano", "commands", "--name", "lr1"]) == 0
    assert capsys.readouterr().out == (b / "commands.md").read_text()
    assert run.meta()["lora"]["lr1"]["host_deleted"] is None

    # a checkpoint comes back: the candidate points the engine's LLM at it; a bad copy is refused
    ex = b / "export" / "model.pt.best"
    ex.mkdir(parents=True)
    (ex / L.LLM).write_bytes(b"GGUF tuned")
    (ex / "export.json").write_text(json.dumps({"outputs": {L.LLM: hashlib.sha256(b"GGUF tuned").hexdigest()}}))
    bad = tmp_path / "bad" / "model.pt.ep2"
    shutil.copytree(ex, bad)
    (bad / L.LLM).write_bytes(b"GGUF trunc")
    with pytest.raises(L.LoraError, match="incomplete copy"):
        L.receive(env, "lr1", "r1", export=bad)
    assert L.receive(env, "lr1", "r1", gpu_minutes=42) == [("lr1-best", "new")]
    spec = json.loads((Path(env["profile"]["data"]) / "candidates" / "lr1-best" / "candidate.json").read_text())
    assert spec["set"]["llm"].endswith("candidates/lr1-best/" + L.LLM) and run.meta()["gpu_minutes"] == 42

    # the checkpoint is chosen on dev through the engine; the open cleanup shows until it is recorded
    done, best = L.pick(env, "lr1", "r1")
    assert best["candidate"]["name"] == "lr1-best" and done[0]["dev"]
    assert any("deletion from the GPU host is not recorded" in w for w in done[0]["warnings"])
    L.receive(env, "lr1", "r1", host_deleted=True)
    assert run.meta()["lora"]["lr1"]["host_deleted"]


def test_bundle_refuses_an_unsealed_run_and_labels_it_cannot_train_on(tmp_path, env):
    P.new(env, "r0", engine="cli")
    with pytest.raises(P.RunError, match="not sealed"):
        L.bundle(env, "a", "r0")
    sealed(env, "r1")
    with pytest.raises(L.LoraError, match="names no training labels"):
        L.bundle(env, "a", "r1")
    manifest, _ = labels(env, tmp_path, fmt="manifest")
    sealed(env, "r2", labels=manifest)
    with pytest.raises(L.LoraError, match="a manifest export"):
        L.bundle(env, "a", "r2")
    assert not (Path(env["profile"]["data"]) / "lora").exists()
