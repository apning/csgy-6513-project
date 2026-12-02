"""Convert DTT's released Lightning checkpoint to a Hugging Face model folder (weights only).

    python -I scripts/setup/dtt_convert.py --src <downloaded file or folder> --out $SEMJOIN_HOME/dtt/model

--src may be the Google Drive download (a tar/tar.gz or zip archive holding the .ckpt), an extracted folder, or the
.ckpt itself. Archives are extracted next to the download with path-traversal protection. The checkpoint is read
with torch.load(weights_only=True) (no arbitrary unpickling); only the "model.*" tensors are kept, so the optimizer
state is dropped. The architecture is read off the tensor shapes (ByT5-base: 18 encoder / 6 decoder layers), and
the saved folder is reloaded with transformers and every tensor compared with the checkpoint, so any mismatch
fails loudly. Saved as safetensors in --dtype (default float32, the training precision), then run on the authors'
load_model.py example as a smoke test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile
from datetime import datetime, timezone


def sha256(path: str, buf: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def _is_torch_zip(path: str) -> bool:
    with zipfile.ZipFile(path) as z:
        return any(n.endswith("data.pkl") for n in z.namelist())


def find_ckpt(src: str) -> str:
    """Return the .ckpt path, extracting an archive first if needed."""
    if os.path.isfile(src) and tarfile.is_tarfile(src):
        dest = src + ".extracted"
        if not os.path.isdir(dest):
            print(f"[convert] extracting tar {src} -> {dest}", flush=True)
            with tarfile.open(src, "r:*") as t:
                if hasattr(tarfile, "data_filter"):
                    t.extractall(dest, filter="data")
                else:  # very old Python: refuse unsafe members ourselves
                    for m in t.getmembers():
                        if m.name.startswith("/") or ".." in m.name.split("/") or m.issym() or m.islnk():
                            raise SystemExit(f"unsafe archive member: {m.name}")
                    t.extractall(dest)
        src = dest
    elif os.path.isfile(src) and zipfile.is_zipfile(src) and not _is_torch_zip(src):
        dest = src + ".extracted"
        if not os.path.isdir(dest):
            print(f"[convert] extracting zip {src} -> {dest}", flush=True)
            with zipfile.ZipFile(src) as z:
                for n in z.namelist():
                    if n.startswith("/") or ".." in n.split("/"):
                        raise SystemExit(f"unsafe archive member: {n}")
                z.extractall(dest)
        src = dest
    if os.path.isfile(src):
        return src
    found = [os.path.join(d, f) for d, _, fs in os.walk(src) for f in fs if f.endswith(".ckpt")]
    if not found:
        raise SystemExit(f"no .ckpt file under {src}")
    if len(found) > 1:
        pref = [p for p in found if "02000_10" in p] or found
        pref = [p for p in pref if "best-checkpoint" in os.path.basename(p)] or pref
        if len(pref) > 1:
            raise SystemExit("several checkpoints found, pass one with --src:\n  " + "\n  ".join(sorted(found)))
        found = pref
    return found[0]


def load_state_dict(ckpt: str) -> tuple[dict, dict]:
    import pickle

    import torch

    try:
        try:
            ck = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError:  # mmap needs the zip format; legacy files load without it
            ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        raise SystemExit(f"the checkpoint holds objects that weights_only=True refuses (not unpickled, on purpose):\n"
                         f"{e}\nIf the named globals are harmless (e.g. a Lightning AttributeDict), allow exactly "
                         f"those with torch.serialization.add_safe_globals and rerun.")
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    model_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    if not model_sd:
        raise SystemExit(f"no 'model.*' weights in {ckpt}; top-level keys: {list(ck)[:20]}")
    meta = {k: ck[k] for k in ("epoch", "global_step", "pytorch-lightning_version") if k in ck}
    return model_sd, meta


def infer_config(sd: dict) -> dict:
    """A T5 config.json read off the tensor shapes. Written as a plain dict on purpose: ``tie_word_embeddings``
    must be stored as false for ByT5 (separate lm_head, no decoder-output scaling), and transformers 5's T5Config
    rewrites that field when it is built through the class."""
    import torch

    vocab, d_model = sd["shared.weight"].shape
    n_enc = len({int(m.group(1)) for k in sd if (m := re.match(r"encoder\.block\.(\d+)\.", k))})
    n_dec = len({int(m.group(1)) for k in sd if (m := re.match(r"decoder\.block\.(\d+)\.", k))})
    gated = "encoder.block.0.layer.1.DenseReluDense.wi_0.weight" in sd
    wi = sd["encoder.block.0.layer.1.DenseReluDense." + ("wi_0" if gated else "wi") + ".weight"]
    n_buckets, n_heads = sd["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].shape
    inner = sd["encoder.block.0.layer.0.SelfAttention.q.weight"].shape[0]
    tied = "lm_head.weight" not in sd or torch.equal(sd["lm_head.weight"], sd["shared.weight"])
    return {"architectures": ["T5ForConditionalGeneration"], "model_type": "t5", "vocab_size": int(vocab),
            "d_model": int(d_model), "d_ff": int(wi.shape[0]), "num_layers": n_enc, "num_decoder_layers": n_dec,
            "num_heads": int(n_heads), "d_kv": int(inner // n_heads), "relative_attention_num_buckets": int(n_buckets),
            "relative_attention_max_distance": 128, "dropout_rate": 0.1, "layer_norm_epsilon": 1e-6,
            "initializer_factor": 1.0, "feed_forward_proj": "gated-gelu" if gated else "relu",
            "tie_word_embeddings": bool(tied), "is_encoder_decoder": True, "use_cache": True,
            "decoder_start_token_id": 0, "eos_token_id": 1, "pad_token_id": 0}


def smoke(out: str) -> None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    from semjoin.methods import dtt

    model = dtt.load_model(out, "cpu", "float32")
    prompts = [dtt.serialize([("Barack Obama", "b. obama"), ("Davood Rafiei", "d. rafiei")], "Arash Dargahi"),
               dtt.serialize([("587-165-1245", "5871651245"), ("143-564-3487", "1435643487")], "874-098-4587")]
    outs, st = dtt.generate(model, prompts, device="cpu", batch_size=2)
    for p, o in zip(prompts, outs):
        print(f"[convert] smoke: {p!r} -> {o!r}  (expect roughly 'a. dargahi' / '8740984587')")
    if outs[1] != "8740984587" or not outs[0] or st["n_hit_max_length"]:
        raise SystemExit(f"[convert] smoke test FAILED: {outs!r} (stats {st}): the converted model is not usable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--drive-id", default="")
    a = ap.parse_args()

    import torch
    from safetensors.torch import save_file
    from transformers import T5ForConditionalGeneration

    ckpt = find_ckpt(a.src)
    print(f"[convert] checkpoint: {ckpt} ({os.path.getsize(ckpt) / 1e9:.2f} GB)", flush=True)
    digest = sha256(ckpt)
    sd, ck_meta = load_state_dict(ckpt)
    config = infer_config(sd)
    print(f"[convert] inferred config: {json.dumps(config)}", flush=True)

    # Weights: drop the embed_tokens copies (they are the `shared` matrix in HF T5; checked equal), and lm_head
    # too if it is tied. Clone so safetensors sees no shared storage.
    dtype = getattr(torch, a.dtype)
    drop = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"} | (
        {"lm_head.weight"} if config["tie_word_embeddings"] else set())
    for k in drop & set(sd):
        if not torch.equal(sd[k], sd["shared.weight"]):
            raise SystemExit(f"{k} differs from shared.weight: unexpected for T5")
    tensors = {k: v.detach().to(dtype).contiguous().clone() for k, v in sd.items() if k not in drop}
    # build in a side folder and move it into place only after verification, so a failed conversion never looks
    # finished (the setup script skips a folder that has config.json and weights)
    final_out = os.path.realpath(a.out.rstrip("/"))  # never delete through a symlink
    a.out = final_out + ".partial"
    shutil.rmtree(a.out, ignore_errors=True)
    os.makedirs(a.out)
    save_file(tensors, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump({**config, "torch_dtype": a.dtype}, f, indent=1)

    # Verify: reload with transformers and compare every tensor with the checkpoint's
    model = T5ForConditionalGeneration.from_pretrained(a.out).eval()
    got = model.state_dict()
    bad = [k for k, v in sd.items() if k not in got or not torch.equal(got[k].to(dtype), v.to(dtype))]
    if bad:
        raise SystemExit(f"reloaded weights differ from the checkpoint: {bad[:10]}")
    untied_ok = config["tie_word_embeddings"] or model.lm_head.weight.data_ptr() != model.shared.weight.data_ptr()
    scale = getattr(model.config, "scale_decoder_outputs", model.config.tie_word_embeddings)
    if not untied_ok or bool(scale) != bool(config["tie_word_embeddings"]):
        raise SystemExit("transformers tied lm_head to the embeddings or scaled decoder outputs; ByT5 needs neither")
    prov = {"source_checkpoint": os.path.abspath(ckpt), "source_sha256": digest, "google_drive_id": a.drive_id,
            "release": "byt5-base-basic_synth_02000_10 (DTT, Dargahi Nobari & Rafiei, SIGMOD 2024)",
            "lightning": {k: str(v) for k, v in ck_meta.items()}, "dtype": a.dtype,
            "n_params": sum(p.numel() for p in model.parameters()),
            "converted": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__}
    with open(os.path.join(a.out, "dtt_provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)
    smoke(a.out)  # on the new folder, before it replaces anything
    old = final_out + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.lexists(final_out):
        os.rename(final_out, old)  # swap by renames: the final path is missing only between two renames
    os.rename(a.out, final_out)
    shutil.rmtree(old, ignore_errors=True)  # leftovers (e.g. NFS .nfs files of open weights) are harmless
    a.out = final_out
    print(f"[convert] saved and verified {a.out}: {json.dumps(prov)}", flush=True)


if __name__ == "__main__":
    main()
