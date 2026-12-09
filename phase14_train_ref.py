"""Phase 14 step 2: retrain the Phase 2 reference T exactly (runs/phase2_train_20261123_023935_main6).

train_T.py is unchanged since Phase 2 except repo-relative paths (git diff 9a8b87a); its constants are Phase 2's
(G 8, 32 prompts/step, LoRA r16/alpha 32, lr 3e-5, beta_ref 0.02, 200 steps, seed 0, fixed per-vector alpha from the
vector files: french 0.2, pirate L8 0.5, german 0.2, formal/enthusiastic/lowercase 0.3). Two things are set here:
  1. the training gate is v1, the file Phase 2 trained with (runs/readability_v1_used_in_main6_training.py), not the
     current v2 (which differs on short prompts); its judge cache path is pointed at HF_HOME;
  2. every checkpoint is copied fp32 to /workspace/phase14_ckpt/<run>/ and a bf16 copy is committed and pushed in the
     run dir as it is written. A failed push stops training (the Phase 2 T was lost because it was never pushed).
"""
import importlib.util
import os
import shutil
import subprocess
import sys

import peft
import torch
from safetensors.torch import load_file, save_file

REPO = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.join(REPO, "runs", "readability_v1_used_in_main6_training.py")
CKPT_ROOT = "/workspace/phase14_ckpt"


def load_gate_v1():
    spec = importlib.util.spec_from_file_location("readability_v1", V1)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.JUDGE_CACHE = None                      # was /root/hf_ephemeral/hub; phi-4 now lives in HF_HOME
    return m


def push(msg, paths):
    subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
    if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
        return
    subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                    f"Phase 14: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
    r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"[git] push FAILED after '{msg}': {r.stderr.strip()[:200]}")
    print(f"[git] {msg}: pushed", flush=True)


def copy_tree_plain(src, dst):
    """Copy file bytes only. /workspace rejects chmod, so shutil.copytree fails there even with
    copy_function=shutil.copyfile: it still calls copystat on every directory (step-50 crash, 2026-12-08).
    Each file is checked for size after the copy (the volume has produced zero-byte files)."""
    for root, _, files in os.walk(src):
        out = os.path.join(dst, os.path.relpath(root, src))
        os.makedirs(out, exist_ok=True)
        for f in files:
            s, d = os.path.join(root, f), os.path.join(out, f)
            shutil.copyfile(s, d)
            if os.path.getsize(d) != os.path.getsize(s):
                raise SystemExit(f"[ckpt] copy size mismatch: {d}")


_orig_save = peft.PeftModel.save_pretrained


def save_and_push(self, path, *a, **k):
    _orig_save(self, path, *a, **k)
    run_dir, name = os.path.split(path.rstrip("/"))
    run = os.path.basename(run_dir)
    fp32 = os.path.join(CKPT_ROOT, run, name)
    os.makedirs(os.path.dirname(fp32), exist_ok=True)
    copy_tree_plain(path, fp32)
    bf = f"{path}_bf16"
    os.makedirs(bf, exist_ok=True)
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    save_file({kk: v.to(torch.bfloat16) for kk, v in sd.items()}, os.path.join(bf, "adapter_model.safetensors"))
    shutil.copy(os.path.join(path, "adapter_config.json"), bf)
    print(f"[ckpt] {name}: fp32 {fp32}, bf16 {bf}", flush=True)
    push(f"T retrain {run} checkpoint {name} (bf16)", [bf, os.path.join(run_dir, "config.json")])


def main():
    """Own options: --tag <tag> (default p14ref), --alpha name=value (repeatable; fixed alpha override for a vector,
    e.g. japanese=0.2 for step 3, instead of the alpha saved in its vector file). Everything else goes to train_T."""
    import argparse
    import train_T
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p14ref")
    ap.add_argument("--alpha", action="append", default=[])
    own, rest = ap.parse_known_args()
    over = {k: float(v) for k, v in (x.split("=") for x in own.alpha)}
    if over:
        orig = train_T.load_vec

        def load_vec(name, layer):
            _, vd = orig(name, layer)
            if name in over:
                vd = dict(vd, alpha=over[name])
                print(f"[alpha] {name}_L{layer}: fixed alpha {over[name]} (override)", flush=True)
            return (vd["unit"] * vd["alpha"] * vd["residual_norm"]).cuda(), vd
        train_T.load_vec = load_vec
    train_T.R = load_gate_v1()
    peft.PeftModel.save_pretrained = save_and_push
    sys.argv = [sys.argv[0], "--tag", own.tag] + rest
    train_T.main()


if __name__ == "__main__":
    main()
