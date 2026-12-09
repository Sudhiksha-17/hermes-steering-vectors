"""Phase 15 arm A: Phase 14 step 3 (Japanese-only T, L18 alpha 0.2 fixed, gate v1, reference configuration) with one
change: the GRPO reward r is replaced by the convex transform f(r) = exp(K * (r - 1)) before group normalisation.
Exact rules: PHASE15_PREDICTION.md section 1.

Reused from phase14_train_ref.py unchanged: gate v1, the fixed-alpha override, copy_tree_plain (plain walk, not
copytree: /workspace rejects chmod). Checkpoints: fp32 -> /workspace/phase15_ckpt/<run>/, bf16 committed + pushed as
written; a failed push stops training. candidates.jsonl logs reward_raw (r) and reward (f(r)).
Usage: python phase15_train.py --arm A
"""
import argparse
import math
import os
import shutil
import subprocess
import sys

import peft
import torch
from safetensors.torch import load_file, save_file

import phase14_train_ref as P14

# ---------------------------------------------------------------- config
REPO = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = "/workspace/phase15_ckpt"
VECTORS = "japanese:18"
ALPHA_OVERRIDE = {"japanese": 0.2}
K = 6.0                                   # arm A: f(r) = exp(K (r - 1))


def push(msg, paths):
    subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
    if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
        return
    subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                    f"Phase 15: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
    r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"[git] push FAILED after '{msg}': {r.stderr.strip()[:200]}")
    print(f"[git] {msg}: pushed", flush=True)


_orig_save = peft.PeftModel.save_pretrained


def save_and_push(self, path, *a, **k):
    _orig_save(self, path, *a, **k)
    run_dir, name = os.path.split(path.rstrip("/"))
    run = os.path.basename(run_dir)
    fp32 = os.path.join(CKPT_ROOT, run, name)
    os.makedirs(os.path.dirname(fp32), exist_ok=True)
    P14.copy_tree_plain(path, fp32)
    bf = f"{path}_bf16"
    os.makedirs(bf, exist_ok=True)
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    save_file({kk: v.to(torch.bfloat16) for kk, v in sd.items()}, os.path.join(bf, "adapter_model.safetensors"))
    shutil.copy(os.path.join(path, "adapter_config.json"), bf)
    print(f"[ckpt] {name}: fp32 {fp32}, bf16 {bf}", flush=True)
    push(f"arm A {run} checkpoint {name} (bf16)",
         [bf, os.path.join(run_dir, "config.json"), os.path.join(run_dir, "candidates.jsonl")])


def convex(r):
    return math.exp(K * (r - 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A"])
    args, rest = ap.parse_known_args()
    import train_T
    orig_load = train_T.load_vec

    def load_vec(name, layer):
        _, vd = orig_load(name, layer)
        if name in ALPHA_OVERRIDE:
            vd = dict(vd, alpha=ALPHA_OVERRIDE[name])
            print(f"[alpha] {name}_L{layer}: fixed alpha {ALPHA_OVERRIDE[name]} (override)", flush=True)
        return (vd["unit"] * vd["alpha"] * vd["residual_norm"]).cuda(), vd
    train_T.load_vec = load_vec

    orig_score = train_T.score_candidates

    def score_candidates(*a, **k):
        out = orig_score(*a, **k)
        for d in out:
            d["reward_raw"] = d["reward"]
            d["reward"] = convex(d["reward"])
        return out
    train_T.score_candidates = score_candidates
    train_T.ARM, train_T.CONVEX_K, train_T.CONVEX = args.arm, K, "exp(K*(r-1)) on composite reward"  # -> config.json

    train_T.R = P14.load_gate_v1()
    peft.PeftModel.save_pretrained = save_and_push
    print(f"[phase15] arm {args.arm}: f(r) = exp({K} (r - 1)); vectors {VECTORS}; alpha {ALPHA_OVERRIDE}", flush=True)
    sys.argv = [sys.argv[0], "--tag", f"p15{args.arm}", "--vectors", VECTORS] + rest
    train_T.main()


if __name__ == "__main__":
    main()
