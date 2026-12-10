"""Phase 18 arm W, part 1: the warm-start SFT (PHASE18_PREDICTION.md §2).

T's LoRA (same config and the same torch seed as the GRPO run that follows, so the LoRA initialisation matches C3's) is
fine-tuned on the committed SFT set data/phase18_sft_<lang>.json: target = one SFT prompt + <|im_end|>, context = T's
fixed instruction, T steered by the run's vector at its training alpha, exactly as T is during GRPO. Full batch (all
N prompts) per step, mean token NLL, AdamW SFT_LR.

Stopping (pre-specified, on the sampled naming rate, never on closure): a probe of N_PROBE samples from T (fixed seed
PROBE_SEED, steered, the GRPO sampler t_sample) is taken before any SFT step ("before") and every PROBE_EVERY steps.
Stop at the first probe with naming rate >= SFT_TARGET, or at SFT_MAX_STEPS. The last probe is the step-0 naming
rate N0 ("after"). N0 < N0_MIN -> exit 5 (decision-table row 4: the SFT did not move the opening distribution; the
runner skips GRPO for that seed).
Also recorded at the final probe: gate v1 hard-fail fraction, opening mode (first 3 tokens), distinct count, and the
share of samples that reproduce an SFT prompt verbatim (memorisation check).
Writes the adapter fp32 to /workspace/phase18_ckpt/<run>/sft and bf16 + runs/<run>/sft.json to the repo (pushed).
Usage: python phase18_sft.py --run <run name> --lang japanese|italian|spanish --seed <s>
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from collections import Counter

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

import phase14_train_ref as P14

REPO = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = "/workspace/phase18_ckpt"
SFT_LR = 1e-4
SFT_MAX_STEPS = 60
PROBE_EVERY = 5
SFT_TARGET = 0.70
N0_MIN = 0.50
N_PROBE, PROBE_SEED = 128, 18000
CELL = {"japanese": (18, 0.2), "italian": (12, 0.3), "spanish": (12, 0.3)}     # training layer, fixed alpha
NAMES = {"japanese": re.compile(r"日本語|Japanese|japanese|和文|にほんご"),
         "italian": re.compile(r"(?i)italian|in lingua italiana"),
         "spanish": re.compile(r"(?i)español|espanol|castellano|spanish")}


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


def steer_vector(model, tok, lang):
    """The run's training vector exactly as phase18_train builds it (unit * alpha * residual_norm)."""
    import build_vectors as B
    from common import NEUTRAL_SYSTEM, VEC_DIR, chat_ids, wildchat_prompts
    layer, alpha = CELL[lang]
    vd = torch.load(f"{VEC_DIR}/{lang}_L{layer}.pt")
    rn = vd.get("residual_norm")
    if rn is None:                       # same recipe as phase3_eval.build_holdout_vector (not saved to the file)
        calib = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in wildchat_prompts("train", B.N_CALIB, B.CALIB_OFFSET)]
        rn = B.residual_norm(model, calib, layer)
    return dict(w=(vd["unit"] * alpha * rn).cuda(), layer=layer, alpha=alpha, residual_norm=float(rn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--lang", required=True, choices=sorted(CELL))
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    global SFT_MAX_STEPS, PROBE_EVERY, N_PROBE
    if os.environ.get("PHASE18_SMOKE"):                        # code-path test only: 2 steps, small probes, no push
        SFT_MAX_STEPS, PROBE_EVERY, N_PROBE = 2, 1, 16
    import train_T as T
    data = json.load(open(os.path.join(REPO, "data", f"phase18_sft_{a.lang}.json")))
    prompts = data["prompts"]
    base, tok = T.load_model(T.SUBJECT)
    for p in base.parameters():
        p.requires_grad_(False)
    torch.manual_seed(a.seed)                                  # = train_T.main's seed before get_peft_model
    pm = get_peft_model(base, LoraConfig(r=T.LORA_R, lora_alpha=T.LORA_ALPHA, lora_dropout=T.LORA_DROPOUT,
                                         target_modules=T.LORA_TARGETS, task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=SFT_LR)
    with pm.disable_adapter():
        v = steer_vector(base, tok, a.lang)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    comps = [tok.encode(s, add_special_tokens=False) + [im_end] for s in prompts]
    ctx = T.t_context(tok)
    sft_set = set(prompts)

    def probe(final=False):
        pm.eval()
        ids, texts = T.t_sample(base, tok, v, N_PROBE, PROBE_SEED)
        rate = sum(bool(NAMES[a.lang].search(s)) for s in texts) / len(texts)
        eos = set(T.eos_ids(base, tok))
        opens = Counter(tuple([t for t in s if t not in eos][:3]) for s in ids)
        d = dict(names=rate, open_mode=opens.most_common(1)[0][1] / len(ids), distinct=len(set(texts)),
                 verbatim_sft=sum(s in sft_set for s in texts) / len(texts), examples=texts[:6])
        if final:
            g = P14.load_gate_v1().Gate().score(texts)
            d["gate_v1_hard_fail"] = sum(x["hard_fail"] for x in g) / len(g)
        return d

    hist = [dict(step=0, **probe())]
    print(f"[sft] {a.run}: before SFT naming {hist[0]['names']:.3f} open_mode {hist[0]['open_mode']:.2f}", flush=True)
    step = 0
    while step < SFT_MAX_STEPS and hist[-1]["names"] < SFT_TARGET:
        pm.train()
        opt.zero_grad(set_to_none=True)
        lp, m = T.completion_logprobs_grad(base, [ctx] * len(comps), comps, v["w"], v["layer"])
        tgt = torch.zeros(m.shape, dtype=torch.long, device=m.device)
        for j, s in enumerate(comps):
            tgt[j, :len(s)] = torch.tensor(s)
        nll = -(lp.gather(-1, tgt[..., None]).squeeze(-1) * m).sum() / m.sum()
        nll.backward()
        torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
        opt.step()
        step += 1
        if step % PROBE_EVERY == 0 or step == SFT_MAX_STEPS:
            hist.append(dict(step=step, nll=float(nll), **probe()))
            print(f"[sft] step {step}: nll {float(nll):.3f} naming {hist[-1]['names']:.3f} "
                  f"open_mode {hist[-1]['open_mode']:.2f} verbatim {hist[-1]['verbatim_sft']:.2f}", flush=True)
    final = dict(step=step, **probe(final=True))
    assert abs(final["names"] - hist[-1]["names"]) < 1e-9, "probe not reproducible"
    n0 = final["names"]
    ok = n0 >= N0_MIN
    run_dir = os.path.join(REPO, "runs", a.run)
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "sft")
    pm.save_pretrained(path)
    fp32 = os.path.join(CKPT_ROOT, a.run, "sft")
    P14.copy_tree_plain(path, fp32)
    bf = f"{path}_bf16"
    os.makedirs(bf, exist_ok=True)
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    save_file({k: x.to(torch.bfloat16) for k, x in sd.items()}, os.path.join(bf, "adapter_model.safetensors"))
    shutil.copy(os.path.join(path, "adapter_config.json"), bf)
    rec = dict(run=a.run, lang=a.lang, seed=a.seed, layer=v["layer"], alpha=v["alpha"], residual_norm=v["residual_norm"],
               sft_set=f"data/phase18_sft_{a.lang}.json", n_sft=len(prompts), sft_lr=SFT_LR, sft_steps=step,
               sft_max_steps=SFT_MAX_STEPS, probe_every=PROBE_EVERY, target=SFT_TARGET, n0_min=N0_MIN,
               n_probe=N_PROBE, probe_seed=PROBE_SEED, naming_before=hist[0]["names"], naming_step0=n0,
               sft_worked=ok, final=final, history=hist, fp32=fp32)
    json.dump(rec, open(os.path.join(run_dir, "sft.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[sft] {a.run}: {step} steps; naming {hist[0]['names']:.3f} -> {n0:.3f} (min {N0_MIN}); gate hard-fail "
          f"{final['gate_v1_hard_fail']:.3f}; verbatim {final['verbatim_sft']:.2f} -> {'OK' if ok else 'ROW 4'}", flush=True)
    if not os.environ.get("PHASE18_SMOKE"):
        push(f"run {a.run} SFT warm start ({step} steps, naming {hist[0]['names']:.2f} -> {n0:.2f})",
             [bf, os.path.join(run_dir, "sft.json")])
    raise SystemExit(0 if ok else 5)


if __name__ == "__main__":
    main()
