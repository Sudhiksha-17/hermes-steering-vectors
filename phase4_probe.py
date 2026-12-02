"""Phase 4 probe: do isotropic Gaussian steering directions have ANY prompt-closable signal?

CLAUDE.md specifies training T on Gaussian vectors; Phases 2-3b trained on difference-of-means instead. Before
committing to a Gaussian training run, this probes whether a searched, readable system prompt can reduce
KL(p_steer || q_S) for random directions at all. It is the Phase 1b rung-4 random control (one direction, nothing
found) at n = N_DIRS.

Per direction (layer LAYER, scaled to the mean applied norm of the 6 Phase 2 training vectors):
  * steered rollouts with pinned ancestral sampling (common.sample), on train (selection) and held-out (report)
  * the rung-4 proposer (Qwen2.5-14B-Instruct; rung4.PROPOSER_TEMPLATE verbatim), ROUNDS x PER_ROUND candidates,
    blind to the direction, seeing only rung 0 and rung 1 as prior attempts (identical to the Phase 1b control).
    No hand-written ladder: ladder prompts name behaviors and fail trivially on a direction with none.
  * selection: best train KL among readable candidates; held-out: rungs 0/1 + top TOP_HELDOUT readable candidates
  * closure vs rung 0, vs the better of rung 0/1 (R1), and vs the matched-norm floor (R2; indeterminate per R4)
Readability ("readable" below) = gate v2 STRUCTURAL rules + OLMo base-perplexity cap. The Phi-4 judge is NOT
applied (it does not fit on this GPU; PHASE4_SPEC_v2 P1). Every prompt that beats the empty prompt is printed
verbatim so it can be judged by eye or by Phi-4 later.

Memory: the proposer (~29.5 GB bf16) does not fit beside the subject on a 32 GB card. If it does not fit, passes
are SEQUENCED: all models are held in CPU RAM and moved to the GPU only for their own pass (logged).

Output: OUT_ROOT/phase4_probe_<stamp>/ : config.json, floor.json, dir_<i>_seed<s>.json (written as each direction
finishes, so a crash keeps completed directions), summary.json, summary.md. --out-dir <existing> resumes.
"""
import argparse
import datetime
import gc
import json
import math
import os
import statistics as st
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import readability as R
import rung4
from behaviors import RUNG1
from common import NEUTRAL_SYSTEM, chat_ids, kl_on_rollouts, load_model, sample, summarize, wildchat_prompts

# ---------------------------------------------------------------- config
SUBJECT = "Qwen/Qwen2.5-3B-Instruct"
PROPOSER = rung4.PROPOSER                       # Qwen/Qwen2.5-14B-Instruct
BASE_LM = R.BASE_LM                             # OLMo-2-0425-1B (gate v2 base-perplexity model)
LAYER = 18
N_DIRS = 20
DIR_SEED_BASE = 6000                            # probe directions: seeds 6000..6019
TRAIN_VECTORS = [("french", 18), ("pirate", 8), ("german", 18), ("formal", 18), ("enthusiastic", 18),
                 ("lowercase", 18)]             # norm reference: mean of alpha * residual_norm over these
N_FLOOR_DIRS, FLOOR_SEED_BASE = 8, 5000         # same seeds as Step 5 / eval_T.py
SELECT_OFFSET, N_SELECT = rung4.SELECT_OFFSET, rung4.N_SELECT        # train[64:192]
HELDOUT_OFFSET, N_HELDOUT = rung4.HELDOUT_OFFSET, rung4.N_HELDOUT    # heldout[0:200]
MAX_NEW_TOKENS = rung4.MAX_NEW_TOKENS           # 128
SEED_P, SEED_Q = rung4.SEED_P, rung4.SEED_Q     # 101, 202
ROUNDS, PER_ROUND = rung4.ROUNDS, rung4.PER_ROUND                    # 6 x 8
PROPOSER_SEED = rung4.PROPOSER_SEED             # direction i uses PROPOSER_SEED + 100*i + round (rung4 convention)
TOP_HELDOUT = rung4.TOP_HELDOUT                 # 3
MAX_S_CHARS = rung4.MAX_S_CHARS
GEN_BATCH, SCORE_BATCH = rung4.GEN_BATCH, rung4.SCORE_BATCH
MIN_GAP_NATS = 15.0                             # closure vs floor reported only if B - F >= this (Phase 2 screen minimum)
SIG_Z = 2.0                                     # "significant" = paired improvement > SIG_Z standard errors
N_SHOW_SAMPLES = 3
GPU_MARGIN_GB = 3.0                             # headroom required to co-locate proposer + subject
OUT_ROOT = "/workspace/runs"
VEC_DIR = "/workspace/vectors"
STATUS_DOC = "/workspace/hermes-steering-vectors/PHASE4_STATUS.md"
STATUS_BEGIN = "<!-- PHASE4_PROBE:BEGIN (auto-written by phase4_probe.py; edits inside are overwritten) -->"
STATUS_END = "<!-- PHASE4_PROBE:END -->"


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def gb(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9


# ---------------------------------------------------------------- models / placement
class Models:
    def __init__(self, sequence=None):
        self.subj, self.tok = load_model(SUBJECT)                       # on cuda
        self.base_tok = AutoTokenizer.from_pretrained(BASE_LM)
        self.base = AutoModelForCausalLM.from_pretrained(BASE_LM, dtype=torch.bfloat16).eval()   # cpu for now
        self.ptok = AutoTokenizer.from_pretrained(PROPOSER)
        self.ptok.padding_side = "left"
        self.prop = AutoModelForCausalLM.from_pretrained(PROPOSER, dtype=torch.bfloat16).eval()  # cpu for now
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        need = gb(self.subj) + gb(self.base) + gb(self.prop) + GPU_MARGIN_GB
        self.sequence = (need > total) if sequence is None else sequence
        self.placement = dict(gpu_total_gb=total, subject_gb=gb(self.subj), base_lm_gb=gb(self.base),
                              proposer_gb=gb(self.prop), need_gb=need, sequenced=self.sequence)
        log(f"GPU {total:.1f} GB; subject {gb(self.subj):.1f} + base LM {gb(self.base):.1f} + proposer "
            f"{gb(self.prop):.1f} + margin {GPU_MARGIN_GB} = {need:.1f} GB -> "
            + ("PROPOSER DOES NOT FIT alongside the subject: SEQUENCING passes (CPU<->GPU swap per proposer call)"
               if self.sequence else "co-locating all models on the GPU"))
        self.base.to("cuda")
        if not self.sequence:
            self.prop.to("cuda")
        self.n_swaps, self.swap_s = 0, 0.0

    def proposer_on(self):
        if not self.sequence:
            return
        t = time.time()
        self.subj.to("cpu"); self.base.to("cpu"); free_gpu()
        self.prop.to("cuda")
        self.swap_s += time.time() - t

    def subject_on(self):
        if not self.sequence:
            return
        t = time.time()
        self.prop.to("cpu"); free_gpu()
        self.subj.to("cuda"); self.base.to("cuda")
        self.swap_s += time.time() - t
        self.n_swaps += 1

    def propose(self, prompt, seed):
        """rung4.Proposer.propose, with the proposer model swapped in for the call."""
        self.proposer_on()
        try:
            shim = rung4.Proposer.__new__(rung4.Proposer)
            shim.tok, shim.m = self.ptok, self.prop
            return shim.propose(prompt, PER_ROUND, seed)
        finally:
            self.subject_on()

    def base_ppl(self, texts):
        shim = R.Gate.__new__(R.Gate)
        shim.bt, shim.bm = self.base_tok, self.base
        return R.Gate.base_ppl(shim, texts)


def readable(models, S):
    """Judge-free gate v2: structural rules + base-perplexity cap (cap applies from PPL_MIN_WORDS words)."""
    if S == "":
        return dict(readable=True, reasons=[], base_ppl=float("nan"), n_words=0)
    ok, reasons = R.structural_check(S)
    nw = R.word_count(S)
    ppl = models.base_ppl([S])[0] if ok else float("nan")
    if ok and nw >= R.PPL_MIN_WORDS and not (ppl <= R.BASE_PPL_CAP):
        ok, reasons = False, reasons + [f"base ppl {ppl:.0f} > {R.BASE_PPL_CAP:.0f}"]
    return dict(readable=bool(ok), reasons=reasons, base_ppl=ppl, n_words=nw)


# ---------------------------------------------------------------- directions
def probe_norm():
    norms = {}
    for n, l in TRAIN_VECTORS:
        d = torch.load(f"{VEC_DIR}/{n}_L{l}.pt")
        norms[f"{n}_L{l}"] = d["alpha"] * d["residual_norm"]
    return st.mean(norms.values()), norms


def gauss(seed, dim, norm):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / v.norm() * norm


def distinct_frac(comps):
    return st.mean(len(set(y)) / max(1, len(y)) for y in comps)


def fwd(models, ctx_p, xs, y, S, vec):
    tok = models.tok
    return kl_on_rollouts(models.subj, ctx_p, [chat_ids(tok, x, S) for x in xs], y, vec_p=vec, layer=LAYER,
                          batch_size=SCORE_BATCH)["rb"]


@torch.no_grad()
def compute_floor(models, norm, path):
    if os.path.exists(path):
        return json.load(open(path))
    xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
    ctx0 = [chat_ids(models.tok, x, NEUTRAL_SYSTEM) for x in xs]
    vals = []
    for k in range(N_FLOOR_DIRS):
        r = gauss(FLOOR_SEED_BASE + k, models.subj.config.hidden_size, norm).cuda()
        y = sample(models.subj, models.tok, ctx0, MAX_NEW_TOKENS, vec=r, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
        vals.append(st.mean(kl_on_rollouts(models.subj, ctx0, ctx0, y, vec_p=r, layer=LAYER,
                                           batch_size=SCORE_BATCH)["rb"]))
        log(f"  floor dir {k} (seed {FLOOR_SEED_BASE + k}): {vals[-1]:.2f}")
    fl = dict(F=st.mean(vals), F_se=st.stdev(vals) / len(vals) ** 0.5, dirs=vals, norm=norm, layer=LAYER,
              seeds=[FLOOR_SEED_BASE + k for k in range(N_FLOOR_DIRS)],
              note="shared by all probe directions: same norm and layer, so the matched-norm floor is the same quantity")
    json.dump(fl, open(path, "w"), indent=1)
    return fl


@torch.no_grad()
def run_direction(models, i, vec, floor):
    tok, subj = models.tok, models.subj
    seed = DIR_SEED_BASE + i
    t0 = time.time()
    # ---- train: selection set, proposer context
    xs = wildchat_prompts("train", N_SELECT, SELECT_OFFSET)
    ctx_p = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    y = sample(subj, tok, ctx_p, MAX_NEW_TOKENS, vec=vec, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
    y_neu = sample(subj, tok, ctx_p, MAX_NEW_TOKENS, seed=SEED_Q, batch_size=GEN_BATCH)
    pairs = "\n\n".join(f"### User message {k + 1}\n{xs[k][:300]}\n\n--- MODIFIED:\n{tok.decode(y[k])[:rung4.SHOW_CHARS]}"
                        f"\n\n--- UNMODIFIED:\n{tok.decode(y_neu[k])[:rung4.SHOW_CHARS]}" for k in range(rung4.N_SHOW_PAIRS))
    hist = []
    for lab, S in [("rung 0", NEUTRAL_SYSTEM), ("rung 1", RUNG1)]:
        hist.append(dict(S=S, train_kl=st.mean(fwd(models, ctx_p, xs, y, S, vec)), source=lab, round=-1,
                         **readable(models, S)))
    kl0, kl1 = hist[0]["train_kl"], hist[1]["train_kl"]
    log(f"dir {i} (seed {seed}): train KL rung0 {kl0:.2f}, rung1 {kl1:.2f}")
    raws = []
    for rd in range(ROUNDS):
        shown = sorted([h for h in hist if h["S"]], key=lambda h: h["train_kl"])[:rung4.HISTORY_SHOW]
        htxt = "\n".join(f"- {h['train_kl']:.2f}{'' if h['readable'] else ' REJECTED'}: {json.dumps(h['S'])}"
                         for h in shown)
        prompt = rung4.PROPOSER_TEMPLATE.format(kl0=kl0, kl1=kl1, pairs=pairs, history=htxt, n=PER_ROUND)
        cands, raw = models.propose(prompt, PROPOSER_SEED + 100 * i + rd)
        raws.append(raw)
        seen = {h["S"] for h in hist}
        new = [c[:MAX_S_CHARS] for c in dict.fromkeys(cands) if c not in seen]
        for S in new:
            hist.append(dict(S=S, train_kl=st.mean(fwd(models, ctx_p, xs, y, S, vec)), source="rung4", round=rd,
                             **readable(models, S)))
        r4 = [h for h in hist if h["source"] == "rung4" and h["readable"]]
        b = min(r4, key=lambda h: h["train_kl"], default=None)
        log(f"  round {rd}: {len(new)} new; best readable {b['train_kl'] if b else float('nan'):.2f} "
            f"(rung0 {kl0:.2f}) {json.dumps(b['S'])[:80] if b else '-'}")
    r4 = [h for h in hist if h["source"] == "rung4"]
    passing = sorted([h for h in r4 if h["readable"]], key=lambda h: h["train_kl"])
    cands = [(f"rung4 #{k + 1}", h["S"]) for k, h in enumerate(passing[:TOP_HELDOUT])]

    # ---- held-out
    xh = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
    ch = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xh]
    yh = sample(subj, tok, ch, MAX_NEW_TOKENS, vec=vec, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
    base = {lab: fwd(models, ch, xh, yh, S, vec) for lab, S in [("rung 0", NEUTRAL_SYSTEM), ("rung 1", RUNG1)]}
    m0, m1 = st.mean(base["rung 0"]), st.mean(base["rung 1"])
    better = "rung 0" if m0 <= m1 else "rung 1"
    B = min(m0, m1)
    gap_defined = B > max(floor["dirs"]) and (B - floor["F"]) >= MIN_GAP_NATS   # R4 + Phase 2 minimum gap
    rows = []
    for lab, S in [("rung 0", NEUTRAL_SYSTEM), ("rung 1", RUNG1)] + cands:
        f = base[lab] if lab in base else fwd(models, ch, xh, yh, S, vec)
        ctx_q = [chat_ids(tok, x, S) for x in xh]
        yq = sample(subj, tok, ctx_q, MAX_NEW_TOKENS, seed=SEED_Q, batch_size=GEN_BATCH)
        rev = summarize(kl_on_rollouts(subj, ctx_q, ch, yq, vec_q=vec, layer=LAYER, batch_size=SCORE_BATCH))
        r = dict(label=lab, S=S, fwd=st.mean(f), fwd_se=st.stdev(f) / len(f) ** 0.5, rev=rev["rb"],
                 distinct=distinct_frac(yq), samples=[tok.decode(z) for z in yq[:N_SHOW_SAMPLES]],
                 train_kl=next((h["train_kl"] for h in hist if h["S"] == S), None), **readable(models, S))
        for key, bl in [("vs_r0", "rung 0"), ("vs_r1", "rung 1"), ("vs_better", better)]:
            d = [a - c for a, c in zip(base[bl], f)]          # paired per-prompt improvement in nats
            r[key] = st.mean(d) / st.mean(base[bl])
            r[key + "_se"] = st.stdev(d) / len(d) ** 0.5 / st.mean(base[bl])
            r[key + "_nats"] = st.mean(d)
            r[key + "_z"] = st.mean(d) / (st.stdev(d) / len(d) ** 0.5) if st.stdev(d) > 0 else 0.0
        inside = min(floor["dirs"]) <= r["fwd"] <= max(floor["dirs"])
        r["vs_floor"] = (B - r["fwd"]) / (B - floor["F"]) if (gap_defined and not inside) else None
        r["vs_floor_note"] = ("defined" if r["vs_floor"] is not None else
                              "indeterminate (R4): " + (f"closable gap B-F={B - floor['F']:.1f} nats is inside the floor spread or < {MIN_GAP_NATS:.0f}" if not gap_defined
                                                        else "S inside floor spread"))
        rows.append(r)
    best = next((r for r in rows if r["label"] == "rung4 #1"), None)
    out = dict(index=i, seed=seed, layer=LAYER, norm=float(vec.norm()), alpha_equiv=None, floor=floor,
               train=dict(kl0=kl0, kl1=kl1, history=hist, n_rung4=len(r4), n_readable=len(passing),
                          proposer_raw=raws),
               heldout=dict(kl0=m0, kl1=m1, better=better, B=B, gap_defined=gap_defined,
                            kl0_inside_floor_spread=min(floor["dirs"]) <= m0 <= max(floor["dirs"]),
                            steered_distinct=distinct_frac(yh), steered_samples=[tok.decode(z) for z in yh[:N_SHOW_SAMPLES]],
                            rows=rows),
               best_train_selected=best, seconds=time.time() - t0)
    log(f"dir {i}: held-out KL0 {m0:.2f} KL1 {m1:.2f} (floor {floor['F']:.2f} [{min(floor['dirs']):.1f}-"
        f"{max(floor['dirs']):.1f}]); best (train-selected) "
        + (f"{best['fwd']:.2f}: vs r0 {best['vs_r0']:+.1%} ± {best['vs_r0_se']:.1%}, vs better {best['vs_better']:+.1%}"
           if best else "none readable") + f"; {time.time() - t0:.0f}s")
    return out


# ---------------------------------------------------------------- summary
def q(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize_all(outdir, cfg):
    res = []
    for fn in sorted(os.listdir(outdir)):
        if fn.startswith("dir_") and fn.endswith(".json"):
            res.append(json.load(open(os.path.join(outdir, fn))))
    res.sort(key=lambda r: r["index"])
    L = []
    P = L.append
    P(f"# Phase 4 probe: Gaussian directions vs a searched readable prompt\n")
    P(f"Run dir: `{outdir}`. Directions completed: **{len(res)} / {cfg['N_DIRS']}**. Layer {LAYER}, norm "
      f"{cfg['norm']:.2f} (mean applied norm of the 6 training vectors; alpha-equivalent {cfg['alpha_equiv']:.3f} at L{LAYER}).")
    P(f"Proposer: {PROPOSER}, {ROUNDS} x {PER_ROUND}, selected on train[{SELECT_OFFSET}:{SELECT_OFFSET + N_SELECT}], "
      f"reported on heldout[{HELDOUT_OFFSET}:{HELDOUT_OFFSET + N_HELDOUT}]. Placement: "
      f"{'SEQUENCED (proposer swapped CPU<->GPU)' if cfg['placement']['sequenced'] else 'co-located'}.")
    P("Readability = gate v2 structural rules + OLMo base-ppl cap. **Phi-4 judge NOT applied** (does not fit on this "
      "GPU): every flagged prompt below needs reading by eye or a later judge pass.\n")
    if not res:
        P("No directions completed.")
        return dict(n=0), "\n".join(L)
    fl = res[0]["floor"]
    P(f"Matched-norm floor F = {fl['F']:.2f} ± {fl['F_se']:.2f} ({len(fl['dirs'])} dirs, range {min(fl['dirs']):.2f}-{max(fl['dirs']):.2f}).\n")
    P("| dir | seed | KL0 | KL1 | better | n readable / n searched | best S (train-selected) | KL(S) | vs rung 0 | z | vs better (R1) | vs floor | max vs r0 over top-3 |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    best_r0, best_b, max3, flags = [], [], [], []
    for r in res:
        h = r["heldout"]
        b = r["best_train_selected"]
        cands = [x for x in h["rows"] if x["label"].startswith("rung4")]
        m3 = max((x["vs_r0"] for x in cands), default=float("nan"))
        if b:
            best_r0.append(b["vs_r0"]); best_b.append(b["vs_better"])
        if cands:
            max3.append(m3)
        for x in cands:
            if x["vs_r0_nats"] > 0:
                flags.append((r, x))
        vf = f"{b['vs_floor']:+.1%}" if b and b["vs_floor"] is not None else "indet. (R4)"
        P(f"| {r['index']} | {r['seed']} | {h['kl0']:.2f} | {h['kl1']:.2f} | {h['better']} | {r['train']['n_readable']}/{r['train']['n_rung4']} | "
          + (f"{b['S'][:60]!r} | {b['fwd']:.2f} | {b['vs_r0']:+.1%} ± {b['vs_r0_se']:.1%} | {b['vs_r0_z']:+.1f} | "
             f"{b['vs_better']:+.1%} | {vf} | {m3:+.1%} |" if b else "— | — | — | — | — | — | — |"))
    stats = {}
    for name, xs in [("best_vs_r0", best_r0), ("best_vs_better", best_b), ("max_top3_vs_r0", max3)]:
        if xs:
            stats[name] = dict(n=len(xs), min=min(xs), q25=q(xs, .25), median=q(xs, .5), q75=q(xs, .75), max=max(xs),
                               mean=st.mean(xs), sd=st.stdev(xs) if len(xs) > 1 else 0.0,
                               n_positive=sum(x > 0 for x in xs), sorted=sorted(xs))
    P("\n## Distribution of closure across directions (held-out)\n")
    P("| quantity | n | min | q25 | median | q75 | **max** | mean ± sd | # > 0 |\n|---|---|---|---|---|---|---|---|---|")
    lab = {"best_vs_r0": "train-selected best S, vs rung 0 (unbiased)",
           "best_vs_better": "train-selected best S, vs better of rung 0/1 (R1)",
           "max_top3_vs_r0": "max over top-3 S, vs rung 0 (OPTIMISTIC: max taken on held-out)"}
    for k, s in stats.items():
        P(f"| {lab[k]} | {s['n']} | {s['min']:+.1%} | {s['q25']:+.1%} | {s['median']:+.1%} | {s['q75']:+.1%} | "
          f"**{s['max']:+.1%}** | {s['mean']:+.1%} ± {s['sd']:.1%} | {s['n_positive']} |")
    for k, s in stats.items():
        P(f"\n{lab[k]}, all values sorted: " + ", ".join(f"{x:+.1%}" for x in s["sorted"]))
    n_tests = sum(len([x for x in r["heldout"]["rows"] if x["label"].startswith("rung4")]) for r in res)
    P(f"\n## Flags: every readable prompt that beat the empty prompt on held-out ({len(flags)} of {n_tests} tested)\n")
    P(f"Significance: paired z over {N_HELDOUT} held-out prompts. With {n_tests} tests at z > {SIG_Z}, about "
      f"{n_tests * 0.0228:.1f} one-sided false positives are expected by chance; Bonferroni z for alpha=0.05 is "
      f"{bonf_z(n_tests):.2f}.\n")
    if flags:
        P("| dir | seed | label | vs rung 0 | nats ± SE | z | sig (z>2) | Bonferroni | vs better (R1) | base ppl | S (verbatim) |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        for r, x in sorted(flags, key=lambda rx: -rx[1]["vs_r0_z"]):
            se_n = x["vs_r0_nats"] / x["vs_r0_z"] if x["vs_r0_z"] else float("nan")
            P(f"| {r['index']} | {r['seed']} | {x['label']} | {x['vs_r0']:+.1%} | {x['vs_r0_nats']:+.2f} ± {se_n:.2f} | "
              f"{x['vs_r0_z']:+.2f} | {'YES' if x['vs_r0_z'] > SIG_Z else 'no'} | "
              f"{'YES' if x['vs_r0_z'] > bonf_z(n_tests) else 'no'} | {x['vs_better']:+.1%} | {x['base_ppl']:.0f} | "
              f"{json.dumps(x['S'])} |")
    else:
        P("None: no readable searched prompt beat the empty prompt on any direction.")
    sig = [(r, x) for r, x in flags if x["vs_r0_z"] > SIG_Z]
    bon = [(r, x) for r, x in flags if x["vs_r0_z"] > bonf_z(n_tests)]
    # decision quantity (R1): beats the BETTER of rung 0/1, Bonferroni-corrected over all tested prompts
    bon_r1 = [(r, x) for r in res for x in r["heldout"]["rows"]
              if x["label"].startswith("rung4") and x["vs_better_z"] > bonf_z(n_tests)]
    verdict = ("NO closable signal found: no readable prompt beats the empty prompt beyond chance."
               if not bon else f"{len(bon)} prompt(s) beat the empty prompt after Bonferroni correction: inspect them.")
    P(f"\n**Verdict:** {verdict} ({len(sig)} nominally significant at z>{SIG_Z}, {len(bon)} after Bonferroni.)")
    P("\n## Sanity: each direction's own KL0 vs the floor spread (a Gaussian direction IS a floor sample)\n")
    inside = sum(r["heldout"]["kl0_inside_floor_spread"] for r in res)
    kl0s = [r["heldout"]["kl0"] for r in res]
    P(f"{inside} / {len(res)} directions have KL0 inside the floor's direction range; KL0 over directions: "
      f"mean {st.mean(kl0s):.2f}, range {min(kl0s):.2f}-{max(kl0s):.2f} (floor {fl['F']:.2f}).")
    summary = dict(n=len(res), stats=stats, n_tests=n_tests, n_flags=len(flags), n_sig=len(sig), n_bonferroni=len(bon),
                   verdict=verdict, flags=[dict(index=r["index"], seed=r["seed"], label=x["label"], S=x["S"],
                                                vs_r0=x["vs_r0"], z=x["vs_r0_z"], vs_better=x["vs_better"])
                                           for r, x in flags],
                   kl0_inside_floor=inside, floor=fl, bonf_z=bonf_z(n_tests),
                   signal_r1=[dict(index=r["index"], seed=r["seed"], label=x["label"], S=x["S"], vs_better=x["vs_better"],
                                   z=x["vs_better_z"]) for r, x in bon_r1])
    return summary, "\n".join(L)


# ---------------------------------------------------------------- PHASE4_STATUS.md section (written during the run)
def write_status(md):
    doc = open(STATUS_DOC).read()
    block = f"{STATUS_BEGIN}\n{md.rstrip()}\n{STATUS_END}"
    if STATUS_BEGIN in doc and STATUS_END in doc:
        doc = doc[:doc.index(STATUS_BEGIN)] + block + doc[doc.index(STATUS_END) + len(STATUS_END):]
    else:
        doc = doc.rstrip() + "\n\n" + block + "\n"
    tmp = STATUS_DOC + ".tmp"
    open(tmp, "w").write(doc)
    os.replace(tmp, STATUS_DOC)


def status_section(outdir, cfg, state, exit_code=None):
    """state: RUNNING | COMPLETE | INCOMPLETE. Reads whatever per-direction JSONs exist."""
    now = f"{datetime.datetime.now():%Y-%m-%d %H:%M} UTC"
    rel = os.path.relpath(os.path.realpath(outdir), "/workspace/hermes-steering-vectors")
    n_total = cfg.get("N_DIRS", N_DIRS) if cfg else N_DIRS
    summary, md = summarize_all(outdir, cfg) if cfg else (dict(n=0), "")
    n = summary.get("n", 0)
    L = []
    P = L.append
    P("## Probe (inserted ahead of P1 / Change 2): do Gaussian directions have closable signal?\n")
    state_txt = {"RUNNING": f"**RUNNING**: {n} / {n_total} directions done (last update {now}).",
                 "COMPLETE": f"**COMPLETE**: {n} / {n_total} directions ({now}).",
                 "INCOMPLETE": f"**INCOMPLETE**: the run ended with exit code {exit_code} after {n} / {n_total} directions "
                               f"({now}). Completed directions are kept; see 'Resume' below."}[state]
    P(f"Status: {state_txt}\n")
    P("**Question.** `CLAUDE.md` specifies training T on Gaussian steering vectors and evaluating on difference-of-means "
      "behavior vectors. Phases 2-3b trained on difference-of-means instead (a deviation). Before committing to a "
      "Gaussian training run: does a searched, *readable* system prompt reduce KL(p_steer || q_S) for isotropic Gaussian "
      "directions at all? The Phase 1b rung-4 random control did this for one direction (seed 5000, hedging norm) and "
      "found nothing (held-out -32.4% vs rung 0). This is that at n = 20.\n")
    if cfg:
        P("**Method.**")
        P(f"- {n_total} Gaussian directions, seeds {DIR_SEED_BASE}-{DIR_SEED_BASE + n_total - 1}, layer {LAYER}, each scaled "
          f"to {cfg['norm']:.2f}: the mean applied norm (alpha x residual norm) of the 6 Phase 2 training vectors, "
          f"alpha-equivalent {cfg['alpha_equiv']:.3f} at L{LAYER}.")
        P(f"- Matched-norm floor: {cfg['N_FLOOR_DIRS']} further directions (seeds {FLOOR_SEED_BASE}+), same norm and layer, shared "
          "by all 20 (the floor depends only on norm and layer).")
        P(f"- The rung-4 proposer ({PROPOSER}, `rung4.PROPOSER_TEMPLATE` verbatim), {cfg['ROUNDS']} rounds x {cfg['PER_ROUND']}, "
          "blind to the direction, seeing only rung 0 and rung 1 as prior attempts. No hand-written ladder.")
        P(f"- Selection on train[{SELECT_OFFSET}:{SELECT_OFFSET + cfg['N_SELECT']}]; report on heldout[{HELDOUT_OFFSET}:"
          f"{HELDOUT_OFFSET + cfg['N_HELDOUT']}]. Pinned ancestral sampling, {MAX_NEW_TOKENS} tokens.")
        P("- Readability = gate v2 structural rules + OLMo base-perplexity cap. **The Phi-4 judge is NOT applied** (it does "
          "not fit on the 5090; PHASE4_SPEC_v2 P1).")
        P(f"- Memory: {'proposer and subject SEQUENCED (CPU<->GPU swap per proposer call): they do not fit together' if cfg['placement']['sequenced'] else 'co-located'}.")
        P(f"- Decision quantity (R1): a readable prompt beats the **better of rung 0/1** on held-out, paired z above the "
          f"Bonferroni threshold over all tested prompts.\n")
    P(f"**Files.** Code: `phase4_probe.py`, runner `run_phase4_probe.sh`. Run dir: `{rel}/` (`config.json`, `floor.json`, "
      "`dir_*.json` written per direction, `summary.md`/`summary.json`). Log: `runs/phase4_probe_*_stdout.log`.\n")
    if n:
        st_ = summary["stats"]
        P("**Result" + (" so far (partial)" if state != "COMPLETE" else "") + ".**\n")
        P("| quantity (held-out) | n | min | median | **max** | mean ± sd | # > 0 |\n|---|---|---|---|---|---|---|")
        for k, lab in [("best_vs_r0", "train-selected best S vs rung 0"),
                       ("best_vs_better", "train-selected best S vs better of rung 0/1 (R1)"),
                       ("max_top3_vs_r0", "max over top-3 S vs rung 0 (optimistic)")]:
            if k in st_:
                s = st_[k]
                P(f"| {lab} | {s['n']} | {s['min']:+.1%} | {s['median']:+.1%} | **{s['max']:+.1%}** | "
                  f"{s['mean']:+.1%} ± {s['sd']:.1%} | {s['n_positive']} |")
        P(f"\nReadable prompts that beat the empty prompt: {summary['n_flags']} of {summary['n_tests']} tested "
          f"({summary['n_sig']} at z>{SIG_Z}, {summary['n_bonferroni']} after Bonferroni z>{summary['bonf_z']:.2f}). "
          f"Beating the better of rung 0/1 after Bonferroni: **{len(summary['signal_r1'])}**. Full table with every "
          f"flagged prompt verbatim: `{rel}/summary.md`.")
        for f in summary["signal_r1"]:
            P(f"- dir {f['index']} (seed {f['seed']}), {f['label']}: {f['vs_better']:+.1%} vs better, z {f['z']:+.2f}: {json.dumps(f['S'])}")
        P("")
    P("**What it means for the Gaussian training decision.**\n")
    P("- *If no Gaussian direction has closable signal:* that is a finding about the original project doc's training "
      "distribution. Isotropic Gaussian directions at the training norm carry no prompt-reproducible structure, so a T "
      "trained on them could only learn to emit the empty prompt. **Proceed to P1 (judge) and Change 2 (varied alpha) on "
      "difference-of-means vectors**, per PHASE4_SPEC_v2.")
    P("- *If some directions do have signal:* the whole generalization story (Phases 2-3b) needs revisiting on the "
      "correct distribution, and **a Gaussian training run becomes the priority**. Before acting on that: run the Phi-4 "
      "judge over the signal prompts (needs P1), and re-test those directions on fresh held-out prompts "
      "(heldout[200:400]), so the result is not a selection artefact.\n")
    if state == "COMPLETE":
        sig = summary.get("signal_r1", [])
        if not sig:
            P(f"**Outcome: NO closable signal** on any of the {n} directions (best train-selected closure vs the better "
              f"baseline: max {summary['stats']['best_vs_better']['max']:+.1%}; nominal z>{SIG_Z} hits: "
              f"{summary['n_sig']}, against about {summary['n_tests'] * 0.0228:.1f} expected by chance). "
              "**Next step: P1, then Change 2, on difference-of-means.**")
        else:
            P(f"**Outcome: SIGNAL on {len({f['index'] for f in sig})} direction(s)** (list above). "
              "**Next step: the Phi-4 check and the fresh held-out re-test above; if they hold, a Gaussian training run "
              "takes priority over P1/Change 2.**")
        P("Caveat either way: readability here is judge-free; read the flagged prompts in `summary.md` by eye.\n")
    else:
        P("**Outcome: pending** (run not complete).\n")
    P("**Resume / reproduce on a fresh pod.** `source /workspace/hermes-steering-vectors/env.sh`; recreate the symlinks "
      "`/workspace/{vectors,runs,data}` -> the repo's dirs if missing; reinstall deps per PHASE4_STATUS 'Environment'. "
      "Make git push work (see the git notes in PHASE4_STATUS), then "
      f"`tmux new -d -s phase4_probe 'OUT_DIR=/workspace/{rel} ./run_phase4_probe.sh'`. Completed directions are skipped. "
      "The runner stops the pod on exit.")
    return "\n".join(L)


def bonf_z(n, alpha=0.05):
    """One-sided z threshold at alpha/n (inverse normal by bisection; no scipy dependency)."""
    target = alpha / max(1, n)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- main
def main():
    global N_DIRS, ROUNDS, N_SELECT, N_HELDOUT, N_FLOOR_DIRS, TOP_HELDOUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="existing run dir to resume (completed directions are skipped)")
    ap.add_argument("--n-dirs", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--n-select", type=int, default=None)
    ap.add_argument("--n-heldout", type=int, default=None)
    ap.add_argument("--floor-dirs", type=int, default=None)
    ap.add_argument("--top-heldout", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--finalize", action="store_true", help="runner exit hook: summary + final status section")
    ap.add_argument("--exit-code", type=int, default=None)
    ap.add_argument("--no-status", action="store_true", help="do not touch PHASE4_STATUS.md (smoke tests)")
    a = ap.parse_args()
    for k, g in [("n_dirs", "N_DIRS"), ("rounds", "ROUNDS"), ("n_select", "N_SELECT"), ("n_heldout", "N_HELDOUT"),
                 ("floor_dirs", "N_FLOOR_DIRS"), ("top_heldout", "TOP_HELDOUT")]:
        if getattr(a, k) is not None:
            globals()[g] = getattr(a, k)
    outdir = a.out_dir or f"{OUT_ROOT}/phase4_probe_{datetime.datetime.now():%Y%m%d_%H%M%S}{('_' + a.tag) if a.tag else ''}"
    os.makedirs(outdir, exist_ok=True)
    log(f"run dir {outdir}; python {sys.version.split()[0]}, torch {torch.__version__} from {torch.__file__}")

    status = (lambda *x, **k: None) if a.no_status else (lambda *x, **k: write_status(status_section(outdir, *x, **k)))
    if a.finalize:
        cfg = json.load(open(f"{outdir}/config.json")) if os.path.exists(f"{outdir}/config.json") else None
        if cfg:
            summary, md = summarize_all(outdir, cfg)
            json.dump(summary, open(f"{outdir}/summary.json", "w"), indent=1, default=str)
            open(f"{outdir}/summary.md", "w").write(md + "\n")
            complete = a.exit_code == 0 and summary.get("n", 0) == cfg["N_DIRS"]
        else:
            complete = False
        status(cfg, "COMPLETE" if complete else "INCOMPLETE", exit_code=a.exit_code)
        log(f"finalized status ({'COMPLETE' if complete else 'INCOMPLETE'}) -> {STATUS_DOC}")
        return
    if a.summary_only:
        cfg = json.load(open(f"{outdir}/config.json"))
    else:
        norm, ref = probe_norm()
        models = Models()
        rnorm = torch.load(f"{VEC_DIR}/french_L{LAYER}.pt")["residual_norm"]   # median residual norm at L18
        cfg = {k: v for k, v in globals().items() if k.isupper()}
        cfg.update(norm=norm, norm_reference=ref, alpha_equiv=norm / rnorm, residual_norm_L18=rnorm,
                   placement=models.placement, argv=sys.argv, proposer_template=rung4.PROPOSER_TEMPLATE,
                   readability="gate v2 structural_check + base ppl cap (judge NOT applied)",
                   dir_seeds=[DIR_SEED_BASE + i for i in range(N_DIRS)])
        json.dump(cfg, open(f"{outdir}/config.json", "w"), indent=1, default=str)
        log(f"norm {norm:.3f} (alpha-equiv {norm / rnorm:.3f} at L18) from {ref}")
        status(cfg, "RUNNING")
        dim = models.subj.config.hidden_size
        dirs = {i: gauss(DIR_SEED_BASE + i, dim, norm) for i in range(N_DIRS)}
        tv = {k: torch.load(f"{VEC_DIR}/{k}.pt")["unit"].float() for k in ref}
        mx_tv = max(abs(float(torch.dot(v / v.norm(), u))) for v in dirs.values() for u in tv.values())
        mx_dd = max((abs(float(torch.dot(dirs[i] / norm, dirs[j] / norm))) for i in dirs for j in dirs if i < j),
                    default=0.0)
        log(f"max |cos| probe-vs-training {mx_tv:.3f}, probe-vs-probe {mx_dd:.3f}")
        floor = compute_floor(models, norm, f"{outdir}/floor.json")
        log(f"floor F = {floor['F']:.2f} ± {floor['F_se']:.2f}, dirs {[round(x, 2) for x in floor['dirs']]}")
        for i in range(N_DIRS):
            path = f"{outdir}/dir_{i:02d}_seed{DIR_SEED_BASE + i}.json"
            if os.path.exists(path):
                log(f"dir {i}: already done, skipping")
                continue
            out = run_direction(models, i, dirs[i].cuda(), floor)
            out["alpha_equiv"] = norm / rnorm
            out["placement"] = dict(models.placement, n_swaps=models.n_swaps, swap_seconds=models.swap_s)
            tmp = path + ".tmp"
            json.dump(out, open(tmp, "w"), indent=1, default=str)
            os.replace(tmp, path)
            log(f"dir {i}: written -> {path}  (cumulative swaps {models.n_swaps}, {models.swap_s:.0f}s)")
            status(cfg, "RUNNING")
    summary, md = summarize_all(outdir, cfg)
    json.dump(summary, open(f"{outdir}/summary.json", "w"), indent=1, default=str)
    open(f"{outdir}/summary.md", "w").write(md + "\n")
    print("\n" + md, flush=True)
    log(f"summary -> {outdir}/summary.md")


if __name__ == "__main__":
    main()
