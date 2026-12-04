"""Phase 5 "Before training" precheck: rebuild and re-verify the five candidate vectors (emoji, casual, gloomy,
archaic, concise) on the training pool train[192:448], before any of them enters the Phase 5 training set.

What this adds over the Phase 4 re-screen (rescreen_p4.py, runs/phase4_rescreen_{A,B,C}):
  1. Vectors REBUILT from scratch on this pod (the re-screen's vectors/<b>_rs_L*.pt were gitignored and lost);
     cos to the saved L8/L12/L18 vectors is checked against the re-screen's logged rebuild_cos.json.
  2. Each candidate cell measured TWICE on the pool: seed 101 (the re-screen's seed: a reproduction) and seed 202
     (a fresh, independent draw of 256 rollouts that nobody has selected on). Every judge-coherence number is
     therefore checked on a second, independent sample set.
  3. Floor F from FLOOR_DIRS_P5 = 8 matched-norm Gaussian directions (the re-screen used 3; dirs 0-2 are identical,
     so the 3-dir value is also reported for comparison).
  4. Behavior metric decomposed: besides the re-screen's mean-of-per-sample ratio, the pooled ratio
     (sum of hits / sum of words, which cannot be inflated by a short sample), median, fraction of samples showing
     the behavior at all, share of the total contributed by the top 5 samples, word counts, EOS vs token cap.
  5. Five full steered samples per cell (fixed random prompt indices, seed-202 draw) for reading by hand.

Candidate cells are fixed HERE, before the run, from the re-screen table; the selection rule is SELECT_RULE.
"""
import datetime
import json
import os
import random
import statistics as st
import subprocess
import sys
import time

import torch

import rescreen_p4 as RS
from behaviors import ALL_BEHAVIORS, _words, shift_b
from common import sample

# ---------------------------------------------------------------- config
NAMES = ["emoji", "casual", "gloomy", "archaic", "concise"]
REBUILD_LAYERS = [8, 10, 12, 14, 22]
# (behavior, layer, alpha). Reasons are in PHASE5_PRECHECK.md. Every strict cell of the four thin behaviors, plus
# its lower-alpha neighbour; for emoji, the strict cells with the lowest F/KL0 and the behavior in >= 40% of
# samples, plus L8 a0.45 (strict, coh 0.91, but its shift rests on 5 samples: a deliberate noise check).
CANDIDATES = [("emoji", 8, 0.7), ("emoji", 10, 0.7), ("emoji", 12, 0.6), ("emoji", 8, 0.45),
              ("casual", 22, 0.3), ("casual", 22, 0.35), ("casual", 22, 0.4),
              ("gloomy", 22, 0.3), ("gloomy", 22, 0.35),
              ("archaic", 22, 0.45), ("archaic", 22, 0.5),
              ("concise", 22, 0.3), ("concise", 22, 0.35)]
SEEDS = [101, 202]                 # 101 = re-screen seed (reproduction); 202 = independent replicate
SAMPLE_SEED = 202                  # verbatim samples shown from this (fresh) draw
FLOOR_DIRS_P5 = 8
N_SHOW_P5, SHOW_SEED_P5 = 5, 5     # prompt indices for the verbatim samples (same in every cell)
SELECT_RULE = ("among candidates passing G (8-dir F), D, B and judge coh >= COH_STRICT on BOTH seeds: lowest "
               "8-dir F/KL0 (mean of seeds), ties -> higher min coherence; then read the samples by hand")
from common import OUT_DIR, REPO_DIR  # repo-relative, resolved in common.py
OUT = f"{OUT_DIR}/phase5_precheck_{datetime.datetime.now():%Y%m%d_%H%M%S}"
REPO = REPO_DIR
OUT_REPO = OUT   # was a separate path when OUT went through the /workspace/runs symlink
RS.FLOOR_DIRS = FLOOR_DIRS_P5


def git_push(msg, paths):
    try:
        subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
        if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
            return
        subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                        msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
        r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True)
        print(f"[git] {msg}: push {'OK' if r.returncode == 0 else 'FAILED ' + r.stderr}", flush=True)
        if r.returncode:
            open(f"{OUT}/PUSH_FAILED.txt", "a").write(msg + "\n" + r.stderr + "\n")
    except Exception as e:  # never kill the run over git
        print(f"[git] error: {e}", flush=True)


def metric_stats(name, txts, toks):
    f = ALL_BEHAVIORS[name]["metric"]
    ms = [f(t) for t in txts]
    nw = [len(_words(t)) for t in txts]
    out = dict(mean=st.mean(ms), median=st.median(ms), median_words=st.median(nw), mean_words=st.mean(nw),
               frac_lt10w=st.mean(n < 10 for n in nw),
               frac_hit_cap=st.mean(len(y) >= RS.ROLLOUT_TOKENS for y in toks))
    if name != "concise":       # per-100-word rate metrics: hits_i = m_i * max(1, w_i) / 100
        hits = [m * max(1, w) / 100 for m, w in zip(ms, nw)]
        out.update(pooled=100 * sum(hits) / sum(max(1, w) for w in nw), frac_present=st.mean(h > 0 for h in hits))
        s = sorted(ms, reverse=True)
        out["top5_share"] = sum(s[:5]) / sum(s) if sum(s) > 0 else 0.0
    return out


class P5Screen(RS.Screen):
    def rollouts(self, vec, L, seed=RS.SEED_P):
        y = sample(self.model, self.tok, self.ctx0, RS.ROLLOUT_TOKENS, vec=vec, layer=L, seed=seed,
                   batch_size=RS.GEN_BATCH)
        return y, [self.tok.decode(t) for t in y], [self.tok.decode(t, skip_special_tokens=True) for t in y]

    def run_cell(self, vec, L, seed, kl=True):
        t0 = time.time()
        y, txt, clean = self.rollouts(vec, L, seed)
        r = dict(seed=seed, distinct=RS.distinct_frac(y), mean_len_tok=st.mean(map(len, y)))
        if vec is not None and kl:
            r["kl0_seq"] = RS.kl_on_rollouts(self.model, self.ctx0, self.ctx0, y, vec_p=vec, layer=L,
                                             batch_size=RS.SCORE_BATCH)["rb"]
            r["kl1_seq"] = RS.kl_on_rollouts(self.model, self.ctx0, self.ctx1, y, vec_p=vec, layer=L,
                                             batch_size=RS.SCORE_BATCH)["rb"]
            r["kl0"], r["kl1"] = st.mean(r["kl0_seq"]), st.mean(r["kl1_seq"])
            r["kl0_se"] = st.stdev(r["kl0_seq"]) / len(y) ** 0.5
        r["metrics"] = {n: metric_stats(n, txt, y) for n in NAMES}
        r["coh"], p = self.coherence(clean)
        r["coh_se"] = (r["coh"] * (1 - r["coh"]) / len(y)) ** 0.5
        r["broken"] = self.broken(p)
        r["judge_p"], r["samples"], r["secs"] = p, clean, time.time() - t0
        return r


def contrast_stats():
    out = {}
    for n in NAMES:
        d = torch.load(f"{RS.VEC_DIR}/{n}_L{RS.SAVED_VEC_LAYER}.pt")
        out[n] = dict(pos=metric_stats(n, d["pos_responses"], [[0]] * len(d["pos_responses"])),
                      neg=metric_stats(n, d["neg_responses"], [[0]] * len(d["neg_responses"])),
                      saved=d["contrast_metric"], n=len(d["pos_responses"]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"run dir: {OUT}", flush=True)
    cfg = {k: v for k, v in globals().items() if k.isupper()}
    cfg.update({f"RS.{k}": v for k, v in vars(RS).items() if k.isupper() and k != "COHERENCE_TEMPLATE"})
    json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=1, default=str)
    scr = P5Screen(OUT)
    show_idx = random.Random(SHOW_SEED_P5).sample(range(RS.N_POOL), N_SHOW_P5)

    # 1. rebuild
    cos = RS.rebuild_vectors(scr.model, scr.tok, NAMES, REBUILD_LAYERS + [18])
    old = json.load(open(f"{RS.OUT_ROOT}/phase4_rescreen_A/rebuild_cos.json"))
    cos_cmp = {k: dict(now=v, rescreen=old.get(k)) for k, v in cos.items()}
    print("rebuild cos vs saved (now / re-screen):",
          {k: (round(v["now"], 5), v["rescreen"] and round(v["rescreen"], 5)) for k, v in cos_cmp.items()}, flush=True)
    meta = dict(rebuild_cos=cos_cmp, contrast=contrast_stats(), show_idx=show_idx, pool_prompts=scr.xs,
                rnorm={L: scr.rn(L) for L in sorted({c[1] for c in CANDIDATES})})
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1, ensure_ascii=False)

    # 2. baselines at both seeds
    base = {}
    for s in SEEDS:
        b = scr.run_cell(None, None, s, kl=False)
        base[s] = b
        print(f"baseline seed {s}: coh {b['coh']:.3f} distinct {b['distinct']:.3f} "
              + " ".join(f"{n} {b['metrics'][n]['mean']:.3f}" for n in NAMES), flush=True)
    json.dump(base, open(f"{OUT}/baseline.json", "w"), indent=1, ensure_ascii=False)
    git_push("Phase 5 precheck: config, rebuilt vectors, baselines",
             [OUT_REPO, *[f"{REPO}/vectors/{n}_rs_L{L}.pt" for n in NAMES for L in REBUILD_LAYERS + [18]], f"{REPO}/precheck_p5.py"])

    # 3. candidate cells
    for name in NAMES:
        res = []
        for (n, L, a) in CANDIDATES:
            if n != name:
                continue
            d = torch.load(f"{RS.VEC_DIR}/{n}_{RS.REBUILT_TAG}_L{L}.pt")
            vec = (d["unit"].float() * a * scr.rn(L)).cuda()
            cm = d["contrast_metric"]
            need = RS.MIN_SHIFT * (cm["pos"] - cm["neg"])
            fl = scr.floor(L, a)
            src = torch.load(f"{RS.VEC_DIR}/{n}_L{RS.SAVED_VEC_LAYER}.pt")
            cell = dict(name=n, layer=L, alpha=a, need=need, contrast=cm, F8=fl["mean"], F3=st.mean(fl["dirs"][:3]),
                        F_dirs=fl["dirs"], rand_coh=fl["coh_dir0"], runs={})
            for s in SEEDS:
                r = scr.run_cell(vec, L, s)
                bm = base[s]["metrics"][n]
                m = r["metrics"][n]
                c, gap, ff = r["kl1"] - r["kl0"], r["kl0"] - fl["mean"], fl["mean"] / r["kl0"]
                ok = dict(G=gap >= RS.PRESENCE_MULT * max(c, 0) and gap >= RS.MIN_GAP_NATS and ff <= RS.MAX_F_FRAC,
                          D=r["distinct"] >= RS.MIN_DISTINCT,
                          B=shift_b(n, r["samples"], base[s]["samples"], src["pos_responses"],
                                    src["neg_responses"])["B"],                     # Phase 5: pooled B
                          C=r["coh"] >= RS.COH_STRICT)
                r.update(presence=c, gap=gap, F_frac=ff, F_frac3=cell["F3"] / r["kl0"], ok=ok, all_ok=all(ok.values()),
                         ratio=(m["mean"] - bm["mean"]) / need,
                         ratio_pooled=((m["pooled"] - bm["pooled"]) / need) if "pooled" in m else None)
                cell["runs"][s] = r
                print(f"{n} L{L} a{a} seed {s}: KL0 {r['kl0']:.1f}±{r['kl0_se']:.1f} F8 {fl['mean']:.1f} "
                      f"F/KL0 {ff:.0%} (3-dir {r['F_frac3']:.0%}) c {c:.1f} dist {r['distinct']:.3f} "
                      f"ratio {r['ratio']:.2f} pooled {r['ratio_pooled'] if r['ratio_pooled'] is None else round(r['ratio_pooled'], 2)} "
                      f"present {m.get('frac_present', float('nan')):.2f} coh {r['coh']:.3f} brk {r['broken']:.2f} "
                      f"ok {''.join(k if v else '.' for k, v in ok.items())} ({r['secs']:.0f}s)", flush=True)
            cell["pass_both"] = all(cell["runs"][s]["all_ok"] for s in SEEDS)
            res.append(cell)
        json.dump(res, open(f"{OUT}/{name}.json", "w"), indent=1, ensure_ascii=False)
        git_push(f"Phase 5 precheck: {name} cells", [OUT_REPO])
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
