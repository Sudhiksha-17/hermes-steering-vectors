"""Phase 18 GRPO runs (PHASE18_PREDICTION.md). Everything is Phase 16 arm C3 (G 24, gate v1, base reward, 200 steps,
LoRA r16, lr 3e-5, beta_ref 0.02, seed = the run's seed), with two possible changes:

  arm W   the LoRA is initialised from the run's warm-start SFT adapter (phase18_sft.py) instead of fresh; the reference
          policy of the KL-to-ref term is unchanged (base, LoRA disabled), exactly as in C3. Nothing else changes.
  lang    ja: japanese L18, fixed alpha 0.2 (= C3); it / es: italian / spanish L12, fixed alpha 0.3 (Phase 11 cells).
          If the vector file has no residual norm (spanish_L12), it is computed with phase3_eval's recipe and not saved.

Run names: <arm><lang>s<seed>, e.g. Wjas0, C3its2. Run tag p18<run>. Per-step collapse log as Phase 16 (collapse.jsonl;
the naming regex is the run's language). Checkpoints: fp32 -> /workspace/phase18_ckpt/<run dir>/, bf16 + config +
candidates + collapse log committed and pushed as written; a failed push stops training.
Usage: python phase18_train.py --run Wjas0 [--init /workspace/phase18_ckpt/phase18_sft_Wjas0/sft]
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
from phase18_sft import CELL, NAMES

REPO = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = "/workspace/phase18_ckpt"
LANG = {"ja": "japanese", "it": "italian", "es": "spanish"}
G = 24


def push(msg, paths):
    subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
    if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
        return
    subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                    f"Phase 18: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
    r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"[git] push FAILED after '{msg}': {r.stderr.strip()[:200]}")
    print(f"[git] {msg}: pushed", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", default=None)
    args, rest = ap.parse_known_args()
    m = re.fullmatch(r"(W|C3)(ja|it|es)s(\d+)", args.run)
    if not m:
        raise SystemExit(f"unknown run {args.run}")
    arm, lang, seed = m.group(1), LANG[m.group(2)], int(m.group(3))
    if (arm == "W") != (args.init is not None):
        raise SystemExit("arm W needs --init <sft adapter>; arm C3 must not have one")
    layer, alpha = CELL[lang]
    import train_T as T
    T.G, T.SEED, T.ARM = G, seed, args.run                              # -> config.json
    T.WARM_INIT = args.init                                            # -> config.json (None for C3)
    names_rx = NAMES[lang]

    # ---- vector: fixed alpha; residual norm from the file, else phase3_eval's recipe (needs the model)
    rn_cache = {}
    orig_prep, orig_load = T.prepare_vector, T.load_vec

    def prepare_vector(model, tok, name, lyr, xs):
        vd = torch.load(f"{T.VEC_DIR}/{name}_L{lyr}.pt")
        if vd.get("residual_norm") is None:
            import build_vectors as B
            calib = [T.chat_ids(tok, x, T.NEUTRAL_SYSTEM) for x in T.wildchat_prompts("train", B.N_CALIB, B.CALIB_OFFSET)]
            rn_cache[name] = B.residual_norm(model, calib, lyr)
            print(f"[vector] {name}_L{lyr}: residual norm computed {rn_cache[name]:.3f} (not saved)", flush=True)
        return orig_prep(model, tok, name, lyr, xs)

    def load_vec(name, lyr):
        vd = dict(torch.load(f"{T.VEC_DIR}/{name}_L{lyr}.pt"))
        if vd.get("residual_norm") is None:
            vd["residual_norm"] = rn_cache[name]
        vd["alpha"] = alpha
        return (vd["unit"] * vd["alpha"] * vd["residual_norm"]).cuda(), vd
    T.prepare_vector, T.load_vec = prepare_vector, load_vec

    # ---- warm start: load the SFT adapter into the freshly created LoRA (same config, same seed as C3)
    if args.init:
        orig_gpm = T.get_peft_model

        def get_peft_model(model, cfg):
            pm = orig_gpm(model, cfg)
            sd = load_file(os.path.join(args.init, "adapter_model.safetensors"))
            res = peft.set_peft_model_state_dict(pm, sd)
            unexpected = [k for k in res.unexpected_keys if "lora" in k]
            if unexpected:
                raise SystemExit(f"[init] unexpected adapter keys: {unexpected[:3]}")
            own = {k: v for k, v in pm.state_dict().items() if "lora_" in k}
            n = 0
            for k, v in sd.items():
                kk = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
                if not torch.equal(own[kk].cpu(), v.cpu()):
                    raise SystemExit(f"[init] {kk} not loaded")
                n += 1
            print(f"[init] warm start: {n} LoRA tensors loaded from {args.init} and verified", flush=True)
            return pm
        T.get_peft_model = get_peft_model

    # ---- collapse logging (Phase 16's, unchanged except the naming regex)
    state = dict(step=-1, log=None)
    orig_sample, orig_score, orig_lpg = T.t_sample, T.score_candidates, T.completion_logprobs_grad

    def t_sample(model, tok, v, n, s):
        ids, texts = orig_sample(model, tok, v, n, s)
        eos = set(T.eos_ids(model, tok))
        clean = [[t for t in x if t not in eos] for x in ids]
        state.update(step=state["step"] + 1, texts=texts, ids=clean, div=M.diversity(clean))
        return ids, texts

    def score_candidates(*a, **k):
        out = orig_score(*a, **k)
        state["rewards"] = [d["reward"] for d in out]
        state["hard"] = sum(d["hard"] is not None for d in out) / len(out)
        return out

    def completion_logprobs_grad(model, ctxs, comps, vec, lyr):
        lp, msk = orig_lpg(model, ctxs, comps, vec, lyr)
        if torch.is_grad_enabled():
            e = M.entropy_from_logprobs(lp, comps, msk)
            r = torch.tensor(state["rewards"])
            rec = dict(step=state["step"], G=len(comps), tok_ent=e["tok_ent"], head_ent=e["head_ent"],
                       seq_nll=e["seq_nll"], **state["div"], r_mean=float(r.mean()), r_sd=float(r.std(unbiased=False)),
                       r_raw_mean=float(r.mean()), hard=state["hard"],
                       names=sum(bool(names_rx.search(s)) for s in state["texts"]) / len(comps))
            if state["log"] is None:
                run_dir = max((os.path.join(T.OUT_DIR, d) for d in os.listdir(T.OUT_DIR)
                               if d.startswith("phase2_train_") and d.endswith(f"_p18{args.run}")), key=os.path.getmtime)
                state["log"] = open(os.path.join(run_dir, "collapse.jsonl"), "a")
            state["log"].write(json.dumps(rec) + "\n")
            state["log"].flush()
            if rec["step"] % 10 == 0:
                print(f"  [collapse] step {rec['step']}: names {rec['names']:.2f} open_mode {rec['open_mode']:.2f} "
                      f"tok_ent {rec['tok_ent']:.3f} r_sd {rec['r_sd']:.3f}", flush=True)
        return lp, msk
    T.t_sample, T.score_candidates, T.completion_logprobs_grad = t_sample, score_candidates, completion_logprobs_grad

    orig_save = peft.PeftModel.save_pretrained

    def save_and_push(self, path, *a, **k):
        orig_save(self, path, *a, **k)
        if os.environ.get("PHASE18_SMOKE"):
            print(f"[smoke] saved {path}; skipping fp32 copy and push", flush=True)
            return
        run_dir, name = os.path.split(path.rstrip("/"))
        fp32 = os.path.join(CKPT_ROOT, os.path.basename(run_dir), name)
        os.makedirs(os.path.dirname(fp32), exist_ok=True)
        P14.copy_tree_plain(path, fp32)
        bf = f"{path}_bf16"
        os.makedirs(bf, exist_ok=True)
        sd = load_file(os.path.join(path, "adapter_model.safetensors"))
        save_file({kk: v.to(torch.bfloat16) for kk, v in sd.items()}, os.path.join(bf, "adapter_model.safetensors"))
        shutil.copy(os.path.join(path, "adapter_config.json"), bf)
        print(f"[ckpt] {name}: fp32 {fp32}, bf16 {bf}", flush=True)
        push(f"run {args.run} {os.path.basename(run_dir)} checkpoint {name} (bf16)",
             [bf] + [os.path.join(run_dir, f) for f in ("config.json", "candidates.jsonl", "collapse.jsonl")])
    peft.PeftModel.save_pretrained = save_and_push

    T.R = P14.load_gate_v1()
    print(f"[phase18] run {args.run}: arm {arm}; {lang}_L{layer} fixed alpha {alpha}; G {T.G}; seed {T.SEED}; "
          f"init {args.init or 'fresh (C3)'}", flush=True)
    sys.argv = [sys.argv[0], "--tag", f"p18{args.run}", "--vectors", f"{lang}:{layer}"] + rest
    T.main()


if __name__ == "__main__":
    main()
