"""Phase 16: exploration arms on the Phase 14 step 3 configuration (Japanese L18, fixed alpha 0.2, gate v1, seed 0,
200 steps, base reward: NO convex transform). Rules: PHASE16_PREDICTION.md.

  --arm base   G 8.  A re-run of Phase 14 step 3 with collapse logging; its candidates must equal
               runs/phase2_train_20261209_030135_p14jap/candidates.jsonl (drift check, checked by the runner).
  --arm C3     G 24. The only change. Everything else identical, including the loss normalisation (the policy-gradient
               and KL-to-ref terms are means over the G candidates, so their scale does not change with G).

Per-step collapse log (runs/<run>/collapse.jsonl), computed from tensors the step already has, so no RNG is consumed
and the optimisation path is untouched: policy entropy (tok_ent, head_ent, seq_nll; phase16_metrics) of the G
candidates under the policy that sampled them, within-group diversity on the G = 8 footing, raw reward mean / sd,
hard-fail and naming-regex fractions.

Checkpoints: fp32 -> /workspace/phase16_ckpt/<run>/ (plain-walk copy), bf16 + config + candidates + collapse log
committed and pushed as written; a failed push stops training.
Seed replication (PHASE16_SEEDS_PREDICTION.md): an arm name with a seed suffix, e.g. C3s1 or bases2, is that arm's G
with train_T.SEED set to the suffix; nothing else changes. Its run tag is p16<arm name>.
Usage: python phase16_train.py --arm {base,C3}[s<seed>]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import peft
import torch
from safetensors.torch import load_file, save_file

import phase14_train_ref as P14
import phase16_metrics as M

# ---------------------------------------------------------------- config
REPO = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = "/workspace/phase16_ckpt"
VECTORS = "japanese:18"
ALPHA_OVERRIDE = {"japanese": 0.2}
ARMS = {"base": dict(G=8), "C3": dict(G=24), "C2": dict(G=24)}
C2_LAMBDA = 0.2      # C2 (PHASE16_PREDICTION.md §4): r' = r - C2_LAMBDA * o_i, o_i = share of the other G-1 candidates
C2_OPEN = 3          # whose first C2_OPEN tokens equal candidate i's; hard fails stay at the floor


def push(msg, paths):
    subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
    if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
        return
    subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                    f"Phase 16: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
    r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"[git] push FAILED after '{msg}': {r.stderr.strip()[:200]}")
    print(f"[git] {msg}: pushed", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    args, rest = ap.parse_known_args()
    m = re.fullmatch(r"(base|C3|C2)(?:s(\d+))?", args.arm)
    if not m:
        raise SystemExit(f"unknown arm {args.arm}")
    import train_T as T
    T.G = ARMS[m.group(1)]["G"]
    T.ARM = args.arm                                                   # -> config.json
    if m.group(2) is not None:
        T.SEED = int(m.group(2))                                       # seed replication: the only other change
    c2 = m.group(1) == "C2"
    if c2:
        T.C2_LAMBDA, T.C2_OPEN = C2_LAMBDA, C2_OPEN                    # -> config.json

    orig_load = T.load_vec

    def load_vec(name, layer):
        _, vd = orig_load(name, layer)
        if name in ALPHA_OVERRIDE:
            vd = dict(vd, alpha=ALPHA_OVERRIDE[name])
            print(f"[alpha] {name}_L{layer}: fixed alpha {ALPHA_OVERRIDE[name]} (override)", flush=True)
        return (vd["unit"] * vd["alpha"] * vd["residual_norm"]).cuda(), vd
    T.load_vec = load_vec

    # ---- collapse logging: wrap, never alter, the step's own calls
    state = dict(step=-1, log=None, run_dir=None)
    orig_sample, orig_score, orig_lpg = T.t_sample, T.score_candidates, T.completion_logprobs_grad

    def t_sample(model, tok, v, n, seed):
        ids, texts = orig_sample(model, tok, v, n, seed)
        eos = set(T.eos_ids(model, tok))
        clean = [[t for t in s if t not in eos] for s in ids]
        state.update(step=state["step"] + 1, texts=texts, ids=clean, div=M.diversity(clean))
        return ids, texts

    def score_candidates(*a, **k):
        out = orig_score(*a, **k)
        state["rewards_raw"] = [d["reward"] for d in out]
        if c2:                                                         # C2: the within-group opening penalty
            opens = [tuple(s[:C2_OPEN]) for s in state["ids"]]
            n = len(opens)
            for d, o in zip(out, opens):
                share = (opens.count(o) - 1) / (n - 1)
                d["reward_raw"], d["open_share"] = d["reward"], share
                if d["hard"] is None:
                    d["reward"] = max(T.R_FLOOR, d["reward"] - C2_LAMBDA * share)
        state["rewards"] = [d["reward"] for d in out]
        state["hard"] = sum(d["hard"] is not None for d in out) / len(out)
        return out

    def completion_logprobs_grad(model, ctxs, comps, vec, layer):
        lp, m = orig_lpg(model, ctxs, comps, vec, layer)
        if torch.is_grad_enabled():                                    # the policy call (the reference call is no_grad)
            e = M.entropy_from_logprobs(lp, comps, m)
            r = torch.tensor(state["rewards"])
            rec = dict(step=state["step"], G=len(comps), tok_ent=e["tok_ent"], head_ent=e["head_ent"],
                       seq_nll=e["seq_nll"], **state["div"], r_mean=float(r.mean()), r_sd=float(r.std(unbiased=False)),
                       r_raw_mean=float(torch.tensor(state["rewards_raw"]).mean()),
                       hard=state["hard"], names=sum(bool(M.NAMES_JA.search(s)) for s in state["texts"]) / len(comps))
            if state["log"] is None:
                state["run_dir"] = max((os.path.join(T.OUT_DIR, d) for d in os.listdir(T.OUT_DIR)
                                        if d.startswith("phase2_train_") and d.endswith(f"_p16{args.arm}")),
                                       key=os.path.getmtime)
                state["log"] = open(os.path.join(state["run_dir"], "collapse.jsonl"), "a")
            state["log"].write(json.dumps(rec) + "\n")
            state["log"].flush()
            if rec["step"] % 10 == 0:
                print(f"  [collapse] step {rec['step']}: tok_ent {rec['tok_ent']:.3f} head_ent {rec['head_ent']:.3f} "
                      f"edit {rec['edit']:.2f} lcp {rec['lcp']:.2f} open_mode {rec['open_mode']:.2f} "
                      f"r_sd {rec['r_sd']:.3f}", flush=True)
        return lp, m
    T.t_sample, T.score_candidates, T.completion_logprobs_grad = t_sample, score_candidates, completion_logprobs_grad

    orig_save = peft.PeftModel.save_pretrained

    def save_and_push(self, path, *a, **k):
        orig_save(self, path, *a, **k)
        if os.environ.get("PHASE16_SMOKE"):                            # smoke test: no copies, no git
            print(f"[smoke] saved {path}; skipping fp32 copy and push", flush=True)
            return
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
        push(f"arm {args.arm} {run} checkpoint {name} (bf16)",
             [bf] + [os.path.join(run_dir, f) for f in ("config.json", "candidates.jsonl", "collapse.jsonl")])
    peft.PeftModel.save_pretrained = save_and_push

    T.R = P14.load_gate_v1()
    print(f"[phase16] arm {args.arm}: G {T.G}; seed {T.SEED}; vectors {VECTORS}; alpha {ALPHA_OVERRIDE}; base reward (no transform)",
          flush=True)
    sys.argv = [sys.argv[0], "--tag", f"p16{args.arm}", "--vectors", VECTORS] + rest
    T.main()


if __name__ == "__main__":
    main()
