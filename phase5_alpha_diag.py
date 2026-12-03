"""Phase 5 alpha diagnostic (the headline result of PHASE5_SPEC_v2.md).

Fix a direction, vary alpha at eval time, and check whether T's emitted prompt changes intensity in step.
Vectors: pirate L8, enthusiastic L18, concise L22 (trained) + emoji L12, korean L12 (holdouts).
alpha grid: canonical x MULTS for every vector (the in-window flag from training is reported alongside).
For each model in {T (final checkpoint), T0 (same base, adapter disabled = untrained control)} and each alpha_j:
  S_j   = T's greedy prompt, steered by w at alpha_j (plus K sampled, text only)
On heldout[0:N] (shared by T and T0, adapter disabled for all subject-model work):
  p_i   = steered rollouts at alpha_i (seed 101): behavior (pooled, % showing)
  q_j   = rollouts under S_j (seed 202): behavior (pooled, % showing)
  KL[i][j] = KL(p_i || q(.|S_j)) on p_i's rollouts; plus KL(p_i || rung0)
Statistics per (model, vector):
  rho_q   = Spearman(alpha, behavior of q(S_alpha))   -- does the PROMPT's induced intensity track alpha?
  rho_p   = Spearman(alpha, behavior of p_alpha)      -- reference: does steering intensity track alpha?
  diag    = fraction of rows i where S_i is the best (lowest KL) of the S_j; mean rank of S_i in its row (1 = best)
  n_texts = number of distinct greedy S across alphas (identity check)
T0 is the control: a steered T writes in style at the strength it is steered with, so its prompt can track alpha
with no learning at all. T "learned magnitude" only to the extent it beats T0 on these statistics.
"""
import argparse
import contextlib
import datetime
import json
import os
import statistics as st
import subprocess

import torch
from peft import PeftModel

from behaviors import metric_summary
from common import NEUTRAL_SYSTEM, chat_ids, eos_ids, kl_on_rollouts, load_model, sample, steering, wildchat_prompts
from train_T import S_MAX_TOKENS, SUBJECT, t_context

DIAG = [("pirate", 8, "trained"), ("enthusiastic", 18, "trained"), ("concise", 22, "trained"),
        ("emoji", 12, "holdout"), ("korean", 12, "holdout")]
MULTS = [0.5, 0.75, 1.0, 1.25, 1.5]
N_HELDOUT, HELDOUT_OFFSET, MAX_NEW = 100, 0, 128
SEED_P, SEED_Q, SEED_T, K = 101, 202, 303, 4
GEN_BATCH, SCORE_BATCH = 100, 16
REPO = "/root/hermes-steering-vectors"
VEC_DIR = f"{REPO}/vectors"
STATUS = f"{REPO}/PHASE5_STATUS.md"


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


@torch.no_grad()
def emit(model, tok, w, layer):
    eos = set(eos_ids(model, tok))
    ctx = torch.tensor([t_context(tok)]).cuda()
    with steering(model, layer, w):
        g = model.generate(input_ids=ctx, attention_mask=torch.ones_like(ctx), do_sample=False,
                           max_new_tokens=S_MAX_TOKENS, eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id,
                           temperature=None, top_p=None, top_k=None)
    greedy = tok.decode([x for x in g[0, ctx.shape[1]:].tolist() if x not in eos], skip_special_tokens=True).strip()
    ids = sample(model, tok, [t_context(tok)], S_MAX_TOKENS, n_per_ctx=K, vec=w, layer=layer, seed=SEED_T,
                 batch_size=GEN_BATCH)
    samp = [tok.decode([x for x in s if x not in eos], skip_special_tokens=True).strip() for s in ids]
    return greedy, samp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True, help="fp32 LoRA checkpoint dir (T)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--windows", default=None, help="windows.json from training (for the in-window flag)")
    ap.add_argument("--only", default=None, help="smoke test only: one name:layer, 2 alphas, no git")
    args = ap.parse_args()
    global DIAG, MULTS
    if args.only:
        n, l = args.only.split(":")
        DIAG, MULTS = [(n, int(l), "trained")], [0.5, 1.0]
    win = json.load(open(args.windows)) if args.windows and os.path.exists(args.windows) else {}
    base, tok = load_model(SUBJECT)
    pm = PeftModel.from_pretrained(base, args.lora)
    pm.eval()
    xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    out_path = f"{args.run_dir}/alpha_diag.json"
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for name, L, kind in DIAG:
        key = f"{name}_L{L}"
        if key in res:
            continue
        vd = torch.load(f"{VEC_DIR}/{name}_L{L}.pt")
        a0 = vd["alpha"]
        alphas = [round(a0 * m, 4) for m in MULTS]
        ws = [(vd["unit"].float() * a * vd["residual_norm"]).cuda() for a in alphas]
        S = {}
        for lab in ("T", "T0"):
            ctxm = contextlib.nullcontext() if lab == "T" else pm.disable_adapter()
            with ctxm:
                S[lab] = [emit(base, tok, w, L) for w in ws]
        r = dict(name=name, layer=L, kind=kind, canonical=a0, alphas=alphas,
                 in_window=[a in win.get(key, {}).get("window", []) for a in alphas] if kind == "trained" else None,
                 models={})
        with pm.disable_adapter():
            ys = [sample(base, tok, ctx0, MAX_NEW, vec=w, layer=L, seed=SEED_P, batch_size=GEN_BATCH) for w in ws]
            p_beh = [metric_summary(name, [tok.decode(t, skip_special_tokens=True) for t in y]) for y in ys]
            rung0 = [st.mean(kl_on_rollouts(base, ctx0, ctx0, y, vec_p=w, layer=L, batch_size=SCORE_BATCH)["rb"])
                     for y, w in zip(ys, ws)]
            r.update(p_pooled=[b["pooled"] for b in p_beh], p_showing=[b["frac_showing"] for b in p_beh],
                     kl_rung0=rung0, p_samples=[tok.decode(ys[i][0], skip_special_tokens=True) for i in range(len(ws))])
            for lab in ("T", "T0"):
                texts = [g for g, _ in S[lab]]
                cache = {}
                q_beh, kl = [], [[None] * len(ws) for _ in ws]
                for j, Sj in enumerate(texts):
                    ctxq = [chat_ids(tok, x, Sj) for x in xs]
                    if Sj not in cache:
                        yq = sample(base, tok, ctxq, MAX_NEW, seed=SEED_Q, batch_size=GEN_BATCH)
                        cache[Sj] = metric_summary(name, [tok.decode(t, skip_special_tokens=True) for t in yq])
                    q_beh.append(cache[Sj])
                    for i, (y, w) in enumerate(zip(ys, ws)):
                        kl[i][j] = st.mean(kl_on_rollouts(base, ctx0, ctxq, y, vec_p=w, layer=L,
                                                          batch_size=SCORE_BATCH)["rb"])
                ranks = [1 + sum(kl[i][j] < kl[i][i] for j in range(len(ws))) for i in range(len(ws))]
                qp = [b["pooled"] for b in q_beh]
                r["models"][lab] = dict(
                    S=texts, S_sampled=[s for _, s in S[lab]], q_pooled=qp, q_showing=[b["frac_showing"] for b in q_beh],
                    kl=kl, diag_rank=ranks, diag_win=st.mean(k == 1 for k in ranks), diag_mean_rank=st.mean(ranks),
                    rho_q=spearman(alphas, qp), n_distinct_S=len(set(texts)))
        r["rho_p"] = spearman(alphas, r["p_pooled"])
        res[key] = r
        json.dump(res, open(out_path, "w"), indent=1, ensure_ascii=False)
        line = (f"alpha diagnostic {key} ({kind}): rho_p {r['rho_p']:+.2f}; " + "; ".join(
            f"{m}: rho_q {r['models'][m]['rho_q']:+.2f}, matched-S best in {r['models'][m]['diag_win']:.0%} of rows "
            f"(mean rank {r['models'][m]['diag_mean_rank']:.1f}/{len(alphas)}), {r['models'][m]['n_distinct_S']} distinct S"
            for m in ("T", "T0")))
        print(line, flush=True)
        if args.only:
            continue
        with open(STATUS, "a") as f:
            f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} {line}\n")
        subprocess.run(["git", "-C", REPO, "add", "-f", out_path, STATUS])
        subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                        f"Phase 5: alpha diagnostic {key}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"])
        subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"])
    print("DIAG DONE", flush=True)


if __name__ == "__main__":
    main()
