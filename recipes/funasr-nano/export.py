#!/usr/bin/env python3
"""Fold a LoRA checkpoint into Fun-ASR-Nano and write the GGUFs megavoice loads.

  python recipes/funasr-nano/export.py --ckpt RUN/model.pt.avg10 --out EXPORT
  python recipes/funasr-nano/export.py --out EXPORT              # no checkpoint: the base model itself

LLM: every LoRA target is folded as W' = W + (lora_alpha / r) * B @ A, with W
taken from the base checkpoint (the trainer never updates it; its copy in the
run checkpoint is ignored, so a merged or drifted copy cannot be applied
twice). The other LLM tensors come from the run checkpoint when it has them,
else from the base. They are written as a Hugging Face Qwen3 folder (f32
safetensors plus the base's config and tokenizer), converted with llama.cpp's
convert_hf_to_gguf.py --outtype f32 and quantized with llama-quantize Q8_0:
EXPORT/qwen3-0.6b-q8_0.gguf, the same recipe that made the shipped file.

Encoder: when the run checkpoint's audio_encoder.* / audio_adaptor.* tensors
differ from the base (the adaptor was trained), EXPORT/funasr-encoder-f16.gguf
is written with FunASR v1.3.30's export_encoder_gguf.py --wtype f16. Otherwise
none is written and the shipped encoder GGUF stays valid.

EXPORT/export.json records the inputs, the fold and the output sha256s.
Paths default to what setup.sh installs under $MEGA_ASR_TRAIN.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

TOOLS = Path(os.environ.get("MEGA_ASR_TRAIN") or Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "mega-asr-loop/train").expanduser()
HF_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]


def state_dict(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model"):
        if isinstance(sd, dict) and isinstance(sd.get(key), dict):
            return sd[key]
    return sd


def lora_alpha(ckpt, given):
    if given is not None:
        return given
    conf = Path(ckpt).parent / "config.yaml"
    if conf.exists():
        import yaml
        c = yaml.safe_load(conf.read_text())
        a = ((c.get("llm_conf") or {}).get("lora_conf") or {}).get("lora_alpha")
        if a is not None:
            return float(a)
    sys.exit(f"export: no lora_alpha in {conf}; pass --alpha")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, log):
    """Run a converter step; its chatter goes to log, shown only on failure."""
    print("+", " ".join(map(str, cmd)), file=sys.stderr)
    with open(log, "a") as f:
        r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"export: failed ({r.returncode}):\n" + "".join(open(log).readlines()[-30:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=TOOLS / "Fun-ASR-Nano-2512", type=Path, help="base checkpoint dir (model.pt, Qwen3-0.6B/)")
    ap.add_argument("--ckpt", type=Path, help="run checkpoint (model.pt.epN, model.pt.avgN, ...)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--alpha", type=float, help="lora_alpha (default: the run's config.yaml)")
    ap.add_argument("--llama-cpp", default=TOOLS / "llama.cpp", type=Path, help="llama.cpp checkout with build/bin/llama-quantize")
    ap.add_argument("--encoder-script", default=TOOLS / "funasr-v1.3.30/export_encoder_gguf.py", type=Path)
    ap.add_argument("--keep", action="store_true", help="keep the HF folder and the f32 GGUF")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    base = state_dict(a.base / "model.pt")
    ck = state_dict(a.ckpt) if a.ckpt else {}
    alpha = lora_alpha(a.ckpt, a.alpha) if any(k.endswith(".lora_A") for k in ck) else None
    llm, folded, from_ckpt, delta = {}, 0, 0, 0.0
    for k, w in base.items():
        if not k.startswith("llm."):
            continue
        stem = k[: -len(".weight")] if k.endswith(".weight") else None
        if stem and f"{stem}.lora_A" in ck:
            A, B = ck[f"{stem}.lora_A"].float(), ck[f"{stem}.lora_B"].float()
            d = (alpha / A.shape[0]) * (B @ A)
            w = w.float() + d
            folded += 1
            delta = max(delta, d.abs().max().item())
        elif k in ck and not torch.equal(ck[k], w):
            w = ck[k]
            from_ckpt += 1
        llm[k[len("llm."):]] = w.float().contiguous()
    stray = [k for k in ck if k.endswith(".lora_A") and not k.startswith("llm.")]
    if stray:
        sys.exit(f"export: LoRA outside the LLM is not supported: {stray[:3]}")
    print(f"export: {folded} LoRA targets folded (alpha {alpha}, max |dW| {delta:.3g}); "
          f"{from_ckpt} other LLM tensors taken from the run checkpoint", file=sys.stderr)

    work = Path(tempfile.mkdtemp(prefix="export-", dir=a.out))
    hf = work / "Qwen3-0.6B"
    hf.mkdir()
    for f in HF_FILES:
        if (a.base / "Qwen3-0.6B" / f).exists():
            shutil.copy(a.base / "Qwen3-0.6B" / f, hf / f)
    save_file(llm, hf / "model.safetensors", metadata={"format": "pt"})
    f32 = work / "qwen3-0.6b-f32.gguf"
    llm_out = a.out / "qwen3-0.6b-q8_0.gguf"
    run([sys.executable, a.llama_cpp / "convert_hf_to_gguf.py", hf, "--outfile", f32, "--outtype", "f32"], work / "convert.log")
    run([a.llama_cpp / "build/bin/llama-quantize", f32, llm_out, "Q8_0"], work / "convert.log")

    enc_keys = [k for k in base if k.startswith(("audio_encoder.", "audio_adaptor."))]
    changed = [k for k in enc_keys if k in ck and not torch.equal(ck[k], base[k])]
    enc_out = None
    if changed:
        merged = dict(base)
        merged.update({k: ck[k] for k in changed})
        pt = work / "encoder.pt"
        torch.save({"state_dict": {k: v for k, v in merged.items() if not k.startswith("llm.")}}, pt)
        enc_out = a.out / "funasr-encoder-f16.gguf"
        run([sys.executable, a.encoder_script, "--model_pt", pt, "--out", enc_out, "--wtype", "f16"], work / "convert.log")
    print(f"export: encoder {'re-exported (' + str(len(changed)) + ' tensors changed)' if changed else 'unchanged: keep the shipped funasr-encoder-f16.gguf'}", file=sys.stderr)

    info = {"base": str(a.base), "ckpt": str(a.ckpt) if a.ckpt else None, "lora_alpha": alpha,
            "lora_targets_folded": folded, "llm_tensors_from_ckpt": from_ckpt, "max_abs_delta": delta,
            "encoder_tensors_changed": len(changed),
            "outputs": {p.name: sha256(p) for p in [llm_out, enc_out] if p}}
    (a.out / "export.json").write_text(json.dumps(info, indent=1) + "\n")
    if a.keep:
        print(f"export: kept {work}", file=sys.stderr)
    else:
        shutil.rmtree(work)
    print(json.dumps(info["outputs"], indent=1))


if __name__ == "__main__":
    main()
