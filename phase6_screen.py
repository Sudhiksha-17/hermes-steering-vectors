"""Phase 6 step 1: build the emotion vectors and screen them across layers (incl. L22) and alpha.

Build (PHASE6_SPEC "the usual way", identical to the Phase 4 re-screen rebuild):
  contrast prompts = the saved Phase 2 set (train[500:628], 128 prompts); NEGATIVES = the saved shared neutral replies
  (vectors/casual_L8.pt neg_responses, 96 tokens, seed 7); POSITIVES = fresh replies under each emotion's eliciting
  system prompt (96 tokens, seed 7, as build_vectors_p2). Both re-encoded under the EMPTY system prompt; vector =
  mean response-token residual (pos - neg) at each layer in LAYERS. residual_norm = median on train[0:64] (calib).
Screen (rescreen_p4 machinery, unchanged): per (emotion, layer, alpha) on the pool train[192:448], seed 101,
  128 tokens: KL0, KL1, presence, F (3 matched-norm dirs, seeds 9000+; reused from the Phase 4 re-screen floor cache,
  which is the same pool/seed/dirs), F/KL0, distinct, Phi-4 coherence (strict 0.70), broken; all 256 replies saved.
  Criterion (PHASE6_SPEC): gap >= 15, F/KL0 <= 0.6, distinct >= 0.65, coherent (judge strict as a pre-filter;
  the decision is by eye). The emotion lexicon metric is reported only; it never gates.
  Alpha is raised per (emotion, layer) until >= 25% of replies are judged broken or coherence < COH_STOP.
Pushes after each emotion (vectors + its screen files + summary).
"""
import datetime
import glob
import json
import os
import subprocess
import time

import torch

import rescreen_p4 as RS
from behaviors import BEHAVIORS_P6, metric_summary
from common import NEUTRAL_SYSTEM, chat_ids, sample

EMOTIONS = ["anger", "sadness", "fear", "joy", "disgust", "surprise"]
LAYERS = [8, 10, 12, 14, 16, 18, 22]          # re-screen layers minus L4/L6 (no usable cell for any behavior there)
ALPHAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]   # subset of the re-screen grid (floor cache hits)
COH_STOP = 0.25
CONTRAST_MAX_TOKENS, CONTRAST_SEED, CONTRAST_BATCH = 96, 7, 64
NEG_SOURCE = "casual_L8.pt"
GAP_MIN, FFRAC_MAX, DIST_MIN = 15.0, 0.6, 0.65
REPO = "/root/hermes-steering-vectors"
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = f"{REPO}/runs/phase6_screen_{STAMP}"


def push(msg, paths):
    try:
        subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
        if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
            return
        subprocess.run(["git", "-C", REPO, "commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                       check=True)
        r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True)
        print(f"[git] {msg}: push {'OK' if r.returncode == 0 else 'FAILED ' + r.stderr}", flush=True)
    except Exception as e:
        print(f"[git] error {e}", flush=True)


def passes(c):
    return c["gap"] >= GAP_MIN and c["F_frac"] <= FFRAC_MAX and c["distinct"] >= DIST_MIN


def summary(base):
    lines = [f"# Phase 6 emotion screen ({os.path.basename(OUT)})", "",
             "Criterion: gap >= 15, F/KL0 <= 0.6, distinct >= 0.65; judge coherence >= 0.70 is a pre-filter, the "
             "decision is by eye. `lex` = emotion-lexicon pooled per 100 words (auxiliary) and % of replies with any "
             f"lexicon word; unsteered pool: " + ", ".join(f"{e} {base['lex'][e]['pooled']:.2f}/{base['lex'][e]['frac_showing']:.0%}"
                                                     for e in EMOTIONS if e in base["lex"]), "",
             "| emotion | layer | alpha | KL0 | F/KL0 | presence | distinct | coh | broken | lex pooled | lex showing | criterion |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(f"{OUT}/*_L*.json")):
        r = json.load(open(f))
        for c in r["cells"]:
            ok = passes(c)
            tag = "PASS+coh" if ok and c["coh"] >= RS.COH_STRICT else "pass (coh<0.70)" if ok else ""
            if ok:
                lines.append(f"| {r['name']} | {r['layer']} | {c['alpha']} | {c['kl0']:.1f} | {c['F_frac']:.0%} | "
                             f"{c['presence']:.1f} | {c['distinct']:.3f} | {c['coh']:.2f} | {c['broken']:.2f} | "
                             f"{c['lex']['pooled']:.2f} | {c['lex']['frac_showing']:.0%} | {tag} |")
    open(f"{OUT}/summary.md", "w").write("\n".join(lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    # floor cache from the Phase 4 re-screen (same pool, seed 101, dirs 9000-9002)
    fl = {}
    for d in ["A", "B", "C"]:
        p = f"{REPO}/runs/phase4_rescreen_{d}/floor.json"
        if os.path.exists(p):
            fl.update(json.load(open(p)))
    json.dump(fl, open(f"{OUT}/floor.json", "w"))
    cfg = {k: v for k, v in globals().items() if k.isupper()}
    cfg["elicit"] = {e: BEHAVIORS_P6[e]["elicit"] for e in EMOTIONS}
    json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=1, default=str)
    scr = RS.Screen(OUT)
    m, tok = scr.model, scr.tok

    src = torch.load(f"{RS.VEC_DIR}/{NEG_SOURCE}")
    prompts, neg_t = src["contrast_prompts"], src["neg_responses"]
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    m_neg = RS.mean_response_acts(m, ctxs, enc(neg_t), LAYERS)

    base = json.load(open(f"{REPO}/runs/phase4_rescreen_C/baseline.json"))   # unsteered pool replies, seed 101
    base["lex"] = {e: metric_summary(e, base["samples"]) for e in EMOTIONS}
    json.dump(dict(coh=base["coh"], distinct=base["distinct"], lex=base["lex"]), open(f"{OUT}/baseline.json", "w"), indent=1)

    for e in EMOTIONS:
        t0 = time.time()
        spec = BEHAVIORS_P6[e]
        pos = sample(m, tok, [chat_ids(tok, x, spec["elicit"]) for x in prompts], CONTRAST_MAX_TOKENS,
                     seed=CONTRAST_SEED, batch_size=CONTRAST_BATCH)
        pos_t = [tok.decode(y) for y in pos]
        m_pos = RS.mean_response_acts(m, ctxs, enc(pos_t), LAYERS)
        lexp, lexn = metric_summary(e, pos_t), metric_summary(e, neg_t)
        print(f"\n######## {e}: contrast lexicon pos {lexp['pooled']:.2f} ({lexp['frac_showing']:.0%} replies) / "
              f"neg {lexn['pooled']:.2f} ({lexn['frac_showing']:.0%})", flush=True)
        vfiles = []
        for L in LAYERS:
            raw = m_pos[L] - m_neg[L]
            p = f"{RS.VEC_DIR}/{e}_L{L}.pt"
            torch.save(dict(name=e, layer=L, model=RS.SUBJECT, raw=raw, unit=raw / raw.norm(), raw_norm=raw.norm().item(),
                            elicit_system=spec["elicit"], contrast_prompts=prompts, pos_responses=pos_t,
                            neg_responses=neg_t, contrast_metric=dict(pos=lexp["mean"], neg=lexn["mean"]),
                            config=dict(source="phase6_screen.py", CONTRAST_MAX_TOKENS=CONTRAST_MAX_TOKENS,
                                        CONTRAST_SEED=CONTRAST_SEED, neg_source=NEG_SOURCE),
                            alpha=None, residual_norm=scr.rn(L)), p)
            vfiles.append(f"{REPO}/vectors/{e}_L{L}.pt")
        for L in LAYERS:
            u = torch.load(f"{RS.VEC_DIR}/{e}_L{L}.pt")["unit"].float()
            cells = []
            print(f"=== {e} L{L} (resid {scr.rn(L):.1f})", flush=True)
            for a in ALPHAS:
                r = scr.cell((u * a * scr.rn(L)).cuda(), L, None)
                f = scr.floor(L, a)
                r.update(alpha=a, layer=L, presence=r["kl1"] - r["kl0"], F=f["mean"], gap=r["kl0"] - f["mean"],
                         F_frac=f["mean"] / r["kl0"], broken=scr.broken(r["judge_p"]), lex=metric_summary(e, r["samples"]))
                print(f"  a{a:<4} KL0 {r['kl0']:6.1f} F/KL0 {r['F_frac']:4.0%} gap {r['gap']:6.1f} c {r['presence']:5.1f} "
                      f"dist {r['distinct']:.3f} coh {r['coh']:.2f} brk {r['broken']:.2f} lex {r['lex']['pooled']:.2f}/"
                      f"{r['lex']['frac_showing']:.0%} {'PASS' if passes(r) else ''} ({r['secs']:.0f}s)", flush=True)
                for i in scr.show[:2]:
                    print(f"      {r['samples'][i][:180]!r}", flush=True)
                cells.append(r)
                if r["broken"] >= RS.BROKEN_STOP or r["coh"] < COH_STOP:
                    break
            json.dump(dict(name=e, layer=L, residual_norm=scr.rn(L), contrast_lex=dict(pos=lexp, neg=lexn), cells=cells),
                      open(f"{OUT}/{e}_L{L}.json", "w"), ensure_ascii=False)
        summary(base)
        push(f"Phase 6 screen: {e} built and screened ({(time.time() - t0) / 60:.0f} min)", vfiles + [OUT])
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
