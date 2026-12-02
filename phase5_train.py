"""Phase 5 (scoped, PHASE5_SPEC_v2.md): varied-alpha GRPO training of T on 8 vectors.

Stage 1, alpha windows (design: PHASE5_STATUS.md "Design notes"). Per vector, on the training pool train[192:448],
seed 101, 128 tokens, cells on an ALPHA_STEP grid walking outward from the canonical alpha (at most MAX_OUT steps each
way). A point is in the window iff ALL hold:
  pooled criterion B >= B_MIN (behavior visible; shift_b, the Phase 5 fix)
  Phi-4 coherence >= min(COH_CAP, coherence at the canonical alpha - COH_SLACK)
  distinct >= DIST_MIN, broken < BROKEN_MAX
  gap = KL0 - F >= GAP_MIN and F/KL0 <= FFRAC_MAX   (R4: keeps the reward normalisation determinate)
The walk in each direction stops at the first failing point. If the canonical alpha itself fails, the window is
{canonical} and the vector is flagged. Each window point's rollouts are the training pool for that alpha (as in
train_T.prepare_vector: y, log p, KL rung0/rung1, B = min, F, distinct). F: 3 matched-norm dirs, seeds 9000+, reused
from the Phase 4 re-screen cache when present (same pool/seed/dirs), else computed identically.

Stage 2, training. Identical to train_T.py (Phase 2) except: each step, each vector draws ONE alpha uniformly from its
window (shared by the G candidates of that group); T is steered at that alpha and the reward is normalised by that
alpha's B and F. alpha is logged per candidate in candidates.jsonl. Checkpoints every CKPT_EVERY steps: fp32 adapter to
CKPT_DIR (persistent volume), bf16 copy into the run dir, committed and pushed.
"""
import argparse
import datetime
import glob
import json
import os
import random
import shutil
import statistics as st
import subprocess

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

import readability as R
import rescreen_p4 as RS
import train_T as TT
from behaviors import RUNG1, shift_b
from common import NEUTRAL_SYSTEM, chat_ids, kl_on_rollouts, load_model, sample, wildchat_prompts

# ---------------------------------------------------------------- config
TRAIN_VECTORS = [("french", 18), ("pirate", 8), ("german", 18), ("formal", 18), ("enthusiastic", 18),
                 ("lowercase", 18), ("casual", 22), ("concise", 22)]
ALPHA_STEP, MAX_OUT = 0.05, 3
B_MIN, COH_CAP, COH_SLACK, DIST_MIN, BROKEN_MAX, GAP_MIN, FFRAC_MAX = 1.0, 0.70, 0.05, 0.65, 0.05, 15.0, 0.6
STEPS, CKPT_EVERY = 200, 50
SEED = 0
REPO = "/root/hermes-steering-vectors"
VEC_DIR = f"{REPO}/vectors"
POOL_DIR = "/workspace/phase5_pools"
CKPT_DIR = "/workspace/phase5_ckpt"
BASELINE = f"{REPO}/runs/phase4_rescreen_C/baseline.json"      # unsteered pool replies, same pool and seed
FLOOR_CACHES = [f"{REPO}/runs/phase4_rescreen_{d}/floor.json" for d in "ABC"]
STATUS = f"{REPO}/PHASE5_STATUS.md"


def push(msg, paths):
    paths = [p for p in paths if os.path.exists(p)]  # floor.json exists only once a floor is computed fresh
    try:
        subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
        if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
            return
        subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                        msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
        r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True)
        print(f"[git] {msg}: push {'OK' if r.returncode == 0 else 'FAILED ' + r.stderr}", flush=True)
    except Exception as e:
        print(f"[git] error {e}", flush=True)


def status(line):
    with open(STATUS, "a") as f:
        f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} {line}\n")


# ---------------------------------------------------------------- stage 1: alpha windows
class Floors:
    def __init__(self, model, tok, ctx0, path):
        self.m, self.tok, self.ctx0, self.path = model, tok, ctx0, path
        self.F = {}
        for p in FLOOR_CACHES + [path]:
            if os.path.exists(p):
                self.F.update(json.load(open(p)))

    @torch.no_grad()
    def __call__(self, L, a, norm):
        key = json.dumps([L, a])
        if key not in self.F:
            vals = []
            for k in range(RS.FLOOR_DIRS):
                g = torch.Generator().manual_seed(RS.FLOOR_SEED_BASE + k)
                v = torch.randn(self.m.config.hidden_size, generator=g)
                rv = (v / v.norm() * norm).cuda()
                y = sample(self.m, self.tok, self.ctx0, RS.ROLLOUT_TOKENS, vec=rv, layer=L, seed=RS.SEED_P,
                           batch_size=TT.GEN_BATCH)
                vals.append(st.mean(kl_on_rollouts(self.m, self.ctx0, self.ctx0, y, vec_p=rv, layer=L,
                                                   batch_size=TT.SCORE_BATCH)["rb"]))
            self.F[key] = dict(mean=st.mean(vals), dirs=vals, norm=norm, source="phase5_train")
            json.dump(self.F, open(self.path, "w"), indent=1)
        return self.F[key]["mean"]


@torch.no_grad()
def window_cell(model, tok, judge, floors, name, L, a, vd, xs, ctx0, ctx1, base_clean):
    pf = f"{POOL_DIR}/{name}_L{L}_a{a}.pt"
    if os.path.exists(pf):
        return torch.load(pf)
    w = (vd["unit"].float() * a * vd["residual_norm"]).cuda()
    y = sample(model, tok, ctx0, RS.ROLLOUT_TOKENS, vec=w, layer=L, seed=RS.SEED_P, batch_size=TT.GEN_BATCH)
    r0 = kl_on_rollouts(model, ctx0, ctx0, y, vec_p=w, layer=L, batch_size=TT.SCORE_BATCH)
    r1 = kl_on_rollouts(model, ctx0, ctx1, y, vec_p=w, layer=L, batch_size=TT.SCORE_BATCH)
    kl0, kl1 = st.mean(r0["rb"]), st.mean(r1["rb"])
    F = floors(L, a, float(w.norm()))
    clean = [tok.decode(t, skip_special_tokens=True) for t in y]
    p = judge(xs, clean)
    b = shift_b(name, clean, base_clean, vd["pos_responses"], vd["neg_responses"])
    c = dict(name=name, layer=L, alpha=a, y=y, logp=r0["logp"], kl0=kl0, kl1=kl1, B=min(kl0, kl1), F=F,
             gap=kl0 - F, F_frac=F / kl0, distinct=st.mean(len(set(t)) / max(1, len(t)) for t in y),
             coh=st.mean(q[0] >= RS.COH_SAMPLE_P for q in p), broken=st.mean(q[2] >= RS.BROKEN_P for q in p),
             critB=b["B"], shift=b, samples=clean[:4])
    os.makedirs(POOL_DIR, exist_ok=True)
    torch.save(c, pf)
    return c


def ok(c, coh_bar):
    return (c["critB"] >= B_MIN and c["coh"] >= coh_bar and c["distinct"] >= DIST_MIN and c["broken"] < BROKEN_MAX
            and c["gap"] >= GAP_MIN and c["F_frac"] <= FFRAC_MAX)


def summary_row(c):
    return {k: c[k] for k in ("alpha", "kl0", "kl1", "F", "gap", "F_frac", "distinct", "coh", "broken", "critB")}


def windows(model, tok, run_dir):
    judge = RS.CoherenceJudge()
    xs = wildchat_prompts("train", TT.N_POOL, TT.POOL_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    ctx1 = [chat_ids(tok, x, RUNG1) for x in xs]
    base_clean = json.load(open(BASELINE))["samples"]
    floors = Floors(model, tok, ctx0, f"{run_dir}/floor.json")
    out = {}
    wpath = f"{run_dir}/windows.json"
    if os.path.exists(wpath):
        out = json.load(open(wpath))
    for name, L in TRAIN_VECTORS:
        key = f"{name}_L{L}"
        if key in out:
            continue
        vd = torch.load(f"{VEC_DIR}/{name}_L{L}.pt")
        a0 = vd["alpha"]
        c0 = window_cell(model, tok, judge, floors, name, L, a0, vd, xs, ctx0, ctx1, base_clean)
        bar = min(COH_CAP, c0["coh"] - COH_SLACK)
        cells, win = [c0], []
        if ok(c0, bar):
            win = [a0]
            for sgn in (-1, +1):
                for k in range(1, MAX_OUT + 1):
                    a = round(a0 + sgn * k * ALPHA_STEP, 3)
                    if a <= 0:
                        break
                    c = window_cell(model, tok, judge, floors, name, L, a, vd, xs, ctx0, ctx1, base_clean)
                    cells.append(c)
                    if not ok(c, bar):
                        break
                    win.append(a)
        flagged = len(win) == 0
        win = sorted(win) if win else [a0]
        out[key] = dict(name=name, layer=L, canonical=a0, coh_bar=bar, window=win, flagged_canonical_fails=flagged,
                        cells=[summary_row(c) | dict(in_window=c["alpha"] in win and not flagged) for c in
                               sorted(cells, key=lambda c: c["alpha"])])
        json.dump(out, open(wpath, "w"), indent=1)
        msg = (f"window {key}: canonical {a0}, coherence bar {bar:.2f}, window {win}"
               f"{' (FLAGGED: canonical fails its own criteria; trained at canonical only)' if flagged else ''}")
        print("[window] " + msg, flush=True)
        for c in sorted(cells, key=lambda c: c["alpha"]):
            print(f"    a{c['alpha']:<5} KL0 {c['kl0']:6.1f} F {c['F']:5.1f} F/KL0 {c['F_frac']:4.0%} B {c['critB']:5.2f} "
                  f"coh {c['coh']:.2f} brk {c['broken']:.2f} dist {c['distinct']:.3f} {'IN' if c['alpha'] in win and not flagged else ''}",
                  flush=True)
        status(msg)
        push(f"Phase 5: alpha window {key}", [wpath, f"{run_dir}/floor.json", STATUS] +
             [f"{VEC_DIR}/{name}_L{L}.pt"])
    del judge
    torch.cuda.empty_cache()
    return out, xs


# ---------------------------------------------------------------- stage 2: training
def bf16_copy(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    sd = load_file(f"{src_dir}/adapter_model.safetensors")
    save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, f"{dst_dir}/adapter_model.safetensors")
    shutil.copyfile(f"{src_dir}/adapter_config.json", f"{dst_dir}/adapter_config.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--vectors", default=None, help="smoke test only: comma list name:layer")
    ap.add_argument("--no-push", action="store_true", help="smoke test only: no git, no status lines")
    args = ap.parse_args()
    global TRAIN_VECTORS, push, status
    if args.vectors:
        TRAIN_VECTORS = [(a, int(b)) for a, b in (x.split(":") for x in args.vectors.split(","))]
    if args.no_push:
        push = lambda *a, **k: None
        status = lambda *a, **k: None
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)
    rel = os.path.relpath(run_dir, REPO)
    random.seed(SEED)
    torch.manual_seed(SEED)

    base, tok = load_model(TT.SUBJECT)
    for p in base.parameters():
        p.requires_grad_(False)
    win, xs = windows(base, tok, run_dir)

    pm = get_peft_model(base, LoraConfig(r=TT.LORA_R, lora_alpha=TT.LORA_ALPHA, lora_dropout=TT.LORA_DROPOUT,
                                         target_modules=TT.LORA_TARGETS, task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=TT.LR)
    gate = R.Gate()
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    pools = {}
    for name, L in TRAIN_VECTORS:
        vd = torch.load(f"{VEC_DIR}/{name}_L{L}.pt")
        pools[name] = []
        for a in win[f"{name}_L{L}"]["window"]:
            c = torch.load(f"{POOL_DIR}/{name}_L{L}_a{a}.pt")
            pools[name].append(dict(name=name, layer=L, alpha=a, xs=xs, ctx0=ctx0, y=c["y"], logp=c["logp"],
                                    kl0=c["kl0"], kl1=c["kl1"], B=c["B"], F=c["F"], distinct=c["distinct"],
                                    w=(vd["unit"].float() * a * vd["residual_norm"]).cuda()))
    deg_xs = wildchat_prompts("train", TT.DEG_PROMPTS, TT.POOL_OFFSET + TT.N_POOL)
    cfg = {k: v for k, v in globals().items() if k.isupper()}
    cfg["train_T"] = {k: v for k, v in vars(TT).items() if k.isupper() and not k.endswith("TEMPLATE")}
    json.dump(dict(config=cfg, windows={k: v["window"] for k, v in win.items()}),
              open(f"{run_dir}/config.json", "w"), indent=1, default=str)
    cand_log = open(f"{run_dir}/candidates.jsonl", "a")
    ckpt_root = f"{CKPT_DIR}/{os.path.basename(run_dir)}"
    status(f"training started: {len(TRAIN_VECTORS)} vectors, {args.steps} steps, G {TT.G}; windows "
           + ", ".join(f"{k} {v['window']}" for k, v in win.items()))
    push("Phase 5: training started", [f"{run_dir}/config.json", STATUS])

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        stats = []
        for vi, (name, L) in enumerate(TRAIN_VECTORS):
            seed = SEED + 1000 * step + vi
            v = random.Random(seed + 777).choice(pools[name])
            pm.eval()
            ids, texts = TT.t_sample(base, tok, v, TT.G, seed)
            idx = random.Random(seed).sample(range(TT.N_POOL), TT.PROMPTS_PER_STEP)
            with pm.disable_adapter():
                sc = TT.score_candidates(base, tok, gate, v, texts, idx, deg_xs, seed)
            r = torch.tensor([d["reward"] for d in sc])
            adv = (r - r.mean()) / (r.std() + 1e-6) if r.std() > 1e-6 else torch.zeros_like(r)
            pm.train()
            lp, m = TT.t_logprobs(base, tok, v, ids)
            with torch.no_grad(), pm.disable_adapter():
                lr_, _ = TT.t_logprobs(base, tok, v, ids)
            k3 = (torch.exp(lr_ - lp) - (lr_ - lp) - 1) * m
            pg = -(adv.cuda()[:, None] * lp * m).sum() / (TT.S_MAX_TOKENS * TT.G)
            kl_ref = k3.sum() / (TT.S_MAX_TOKENS * TT.G)
            ((pg + TT.BETA_REF * kl_ref) / len(TRAIN_VECTORS)).backward()
            for d, a in zip(sc, adv.tolist()):
                cand_log.write(json.dumps(dict(step=step, vector=f"{name}_L{L}", alpha=v["alpha"], adv=a, **d),
                                          ensure_ascii=False, default=str) + "\n")
            valid = [d for d in sc if d["hard"] is None]
            best = max(sc, key=lambda d: d["reward"])
            stats.append(dict(v=name, a=v["alpha"], r=float(r.mean()), rmax=float(r.max()),
                              rkl=st.mean(d["r_kl"] for d in valid) if valid else float("nan"),
                              hard=sum(d["hard"] is not None for d in sc) / TT.G, best=best["S"]))
        torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
        opt.step()
        cand_log.flush()
        if step == 0:
            print(f"[mem] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB of "
                  f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}", flush=True)
            status(f"first step done; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        print(f"step {step:4d} | " + " | ".join(f"{s['v'][:6]} a{s['a']} r {s['r']:+.2f}/{s['rmax']:+.2f} kl {s['rkl']:+.2f} "
                                              f"hard {s['hard']:.2f}" for s in stats), flush=True)
        if step % TT.MONITOR_EVERY == 0:
            print("  [best] " + " || ".join(f"{s['v']}@{s['a']}: {s['best'][:70]!r}" for s in stats), flush=True)
        if (step + 1) % CKPT_EVERY == 0 or step == args.steps - 1:
            fp = f"{ckpt_root}/lora_step{step + 1}"
            pm.save_pretrained(fp)
            bf16_copy(fp, f"{run_dir}/lora_step{step + 1}_bf16")
            status(f"checkpoint step {step + 1}: fp32 {fp}, bf16 {rel}/lora_step{step + 1}_bf16")
            push(f"Phase 5: checkpoint step {step + 1}", [f"{run_dir}/lora_step{step + 1}_bf16",
                                                          f"{run_dir}/candidates.jsonl", STATUS])
    cand_log.close()
    json.dump(dict(final=f"{ckpt_root}/lora_step{args.steps}"), open(f"{run_dir}/final.json", "w"))
    push("Phase 5: training done", [f"{run_dir}/final.json", STATUS])
    print(f"done -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
