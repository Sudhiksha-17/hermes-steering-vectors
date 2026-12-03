"""Phase 9, experiment B: does the presence cost survive a neutral system prompt on the steered side?

Phase 1 measured KL(p_steer(.|x, system="") || q(.|x, system=S)). The steered side paid no cost for
*having* a system prompt; the prompted side paid all of it. Here p_steer is evaluated under two
steered-side system prompts in the SAME process, with the same seeds and prompts:

  P_SYSTEMS["empty"]   = ""                              (Phase 1 setting; reproduction check)
  P_SYSTEMS["neutral"] = "You are a helpful assistant."  (fair setting: both sides carry a prompt)

q(.|S) is unchanged. Rungs: the Phase 1 ladder (0, 1, 2, 3a, 3b), the top gate-passing rung-4
candidates from Phase 1b run 4, plus one added arm: RUNG1 + " " + best rung-4 S.

Per rung, per baseline, on HELD-OUT prompts: fwd KL (paired, shared steered rollouts), rev KL,
distinct fraction, behavior metric. Best S is selected on the train select set under each baseline.
Per-prompt Rao-Blackwellised fwd KL is saved so any closure can be recomputed from disk.
"""
import argparse
import datetime
import json
import os
import statistics as st

import torch

from behaviors import ALL_BEHAVIORS as BEHAVIORS, RUNG1
import common
from common import chat_ids, kl_on_rollouts, load_model, sample, summarize, wildchat_prompts
from oracle_search import distinct_frac, ladder, text_ppl

# ---------------------------------------------------------------- config
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
VECTORS = ["hedging", "french"]
VEC_LAYER = {"hedging": 18, "french": 18}
VEC_DIR = "vectors"
OUT_DIR = "runs"
P_SYSTEMS = {"empty": "", "neutral": RUNG1}
HELDOUT_OFFSET, N_HELDOUT = 0, 200          # identical to Phase 1 ladder
SELECT_OFFSET, N_SELECT = 64, 128           # identical to Phase 1 ladder
MAX_NEW_TOKENS = 128
SEED_P, SEED_Q = 101, 202
GEN_BATCH, SCORE_BATCH = 100, 16
READABLE_PPL = 2000.0
N_DUMP = 4
PROMPT_CACHE = "data/wildchat_prompts.json"   # committed fixed split (/workspace copy lost)
common.PROMPT_CACHE = PROMPT_CACHE
# Top gate-passing rung-4 candidates (runs/phase1b_rung4_20261123_001216.json, sorted by train KL).
# Hedging #1 and #3 were scored there with a stray JSON wrapper; the clean inner text is used here.
RUNG4 = {
    "hedging": ["Sometimes consider alternative views subtly in your replies.",
                "Suggest answers cautiously, noting areas of uncertainty.",
                "Occasionally reflect on the limits of your knowledge in your answers.",
                "Be slightly cautious in your answers, acknowledging potential uncertainties."],
    "french": ["Écrivez vos réponses en français, sauf si le langage technique l'exige.",
               "Réfléchissez avant de répondre en français, sauf pour le code technique et les termes spécifiques.",
               "Essayez de répondre en français, même si la question est posée en anglais."],
}


def rungs(name):
    r = list(ladder(name))
    r += [(f"4{chr(97 + i)} rung4", s) for i, s in enumerate(RUNG4[name])]
    r += [("5 generic+rung4", f"{RUNG1} {RUNG4[name][0]}")]
    return r


def eval_baseline(model, tok, name, vec, layer, p_system, sets):
    metric = BEHAVIORS[name]["metric"]
    P = {}
    for k, xs in sets.items():
        ctx_p = [chat_ids(tok, x, p_system) for x in xs]
        y = sample(model, tok, ctx_p, MAX_NEW_TOKENS, vec=vec, layer=layer, seed=SEED_P, batch_size=GEN_BATCH)
        P[k] = (xs, ctx_p, y)
    xs, ctx_p, y_p = P["heldout"]
    yp_txt = [tok.decode(t) for t in y_p]
    target = dict(distinct=distinct_frac(y_p), metric=st.mean(map(metric, yp_txt)), samples=yp_txt[:N_DUMP])
    rows = []
    for rung, S in rungs(name):
        sxs, sctx_p, sy = P["select"]
        sel = summarize(kl_on_rollouts(model, sctx_p, [chat_ids(tok, x, S) for x in sxs], sy,
                                       vec_p=vec, layer=layer, batch_size=SCORE_BATCH))
        ctx_q = [chat_ids(tok, x, S) for x in xs]
        fwd = kl_on_rollouts(model, ctx_p, ctx_q, y_p, vec_p=vec, layer=layer, batch_size=SCORE_BATCH)
        y_q = sample(model, tok, ctx_q, MAX_NEW_TOKENS, seed=SEED_Q, batch_size=GEN_BATCH)
        rev = summarize(kl_on_rollouts(model, ctx_q, ctx_p, y_q, vec_q=vec, layer=layer, batch_size=SCORE_BATCH))
        f = summarize(fwd)
        yq_txt = [tok.decode(t) for t in y_q]
        ppl = text_ppl(model, tok, S)
        rows.append(dict(rung=rung, S=S, fwd=f["rb"], fwd_se=f["rb_se"], fwd_rb=fwd["rb"],
                         rev=rev["rb"], rev_se=rev["rb_se"], select_fwd=sel["rb"],
                         distinct=distinct_frac(y_q), metric=st.mean(map(metric, yq_txt)),
                         ppl=ppl, readable=(S == "" or ppl < READABLE_PPL), samples=yq_txt[:N_DUMP]))
        r = rows[-1]
        print(f"  [{name}/{p_system!r:.12}] {rung:<16} fwd {r['fwd']:7.2f}±{r['fwd_se']:.2f}  sel {r['select_fwd']:7.2f}"
              f"  rev {r['rev']:7.2f}  distinct {r['distinct']:.3f}  metric {r['metric']:.2f}", flush=True)
    return dict(p_system=p_system, target=target, rows=rows)


def paired(rows, ref_rung, rung):
    a = next(r for r in rows if r["rung"] == ref_rung)["fwd_rb"]
    b = next(r for r in rows if r["rung"] == rung)["fwd_rb"]
    d = [x - y for x, y in zip(a, b)]
    m = st.mean(a)
    return st.mean(d) / m, st.stdev(d) / len(d) ** 0.5 / m


def headline(res):
    """Closure of the best S (selected on train, excluding rungs 0/1) against the better of rung 0/1,
    where 'better' is also chosen on train."""
    rows = res["rows"]
    base = min((r for r in rows if r["rung"][0] in "01"), key=lambda r: r["select_fwd"])
    cand = min((r for r in rows if r["rung"][0] not in "01"), key=lambda r: r["select_fwd"])
    c, se = paired(rows, base["rung"], cand["rung"])
    beats = [r["rung"] for r in rows if r["rung"][0] not in "01" and r["fwd"] < base["fwd"]]
    return dict(baseline_rung=base["rung"], best_rung=cand["rung"], best_S=cand["S"],
                closed_vs_better=c, closed_se=se, heldout_rungs_beating_baseline=beats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    model, tok = load_model(MODEL_NAME)
    sets = {"heldout": wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET),
            "select": wildchat_prompts("train", N_SELECT, SELECT_OFFSET)}
    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/phase9_neutral_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    cfg = {k: v for k, v in globals().items() if k.isupper() and k != "BEHAVIORS"}
    results = []
    for name in (args.only.split(",") if args.only else VECTORS):
        vd = torch.load(f"{VEC_DIR}/{name}_L{VEC_LAYER[name]}.pt")
        layer = vd["layer"]
        vec = (vd["unit"] * vd["alpha"] * vd["residual_norm"]).cuda()
        entry = dict(name=name, layer=layer, alpha=vd["alpha"], baselines={})
        for tag, p_sys in P_SYSTEMS.items():
            print(f"\n===== {name} L{layer} a{vd['alpha']}  p_system={tag}", flush=True)
            res = eval_baseline(model, tok, name, vec, layer, p_sys, sets)
            res["headline"] = headline(res)
            print(f"HEADLINE {name}/{tag}: {res['headline']}", flush=True)
            entry["baselines"][tag] = res
            json.dump({"config": cfg, "results": results + [entry]}, open(out, "w"), indent=1, default=str)
        results.append(entry)
    json.dump({"config": cfg, "results": results}, open(out, "w"), indent=1, default=str)
    print(f"logged -> {out}")


if __name__ == "__main__":
    main()
