"""Phase 15: exact paired SE for T vs the search baseline (closure vs floor), per checkpoint x alpha.

The eval record (eval_T.eval_vector) drops per-prompt KLs, so this rescoring repeats the eval's held-out scoring exactly:
same target (phase3_eval._target, Japanese L18 at the eval alpha), same 200 held-out prompts, same steered rollouts
(SEED_P, GEN_BATCH), same scorer (kl_on_rollouts, SCORE_BATCH). It scores the prompts saved in each record (rung 0,
rung 1, T best-of-K, T greedy, search) per prompt, and FIRST checks that each mean reproduces the saved fwd.

Reported per cell, with closure in points vs floor and d_i = KL_search_i - KL_T_i (positive = T closes more):
  paired SE   = sd(d) / sqrt(n) / (B - F)
  bootstrap   = 10k prompt resamples of the closure difference (B, T, search resampled together; F fixed)
  + floor     = F uncertainty (SE over the 8 floor directions) added in quadrature via the ratio
Writes runs/phase15_paired_se.json (with per-prompt KLs). Restores the vector file's saved alpha on exit.
"""
import json
import math
import random
import statistics as st
import subprocess
import sys

import phase3_eval as P3

RUNS = P3.RUNS
CKPTS = [50, 100, 150, 200]
ALPHAS = [0.2, 0.3]
LABELS = ["rung 0", "rung 1", "T best-of-K", "T greedy", "search best (ladder+rung4)"]
N_BOOT, BOOT_SEED = 10000, 0
TOL = 1e-3          # reproduction tolerance on mean KL (nats)
VEC_FILE = "vectors/japanese_L18.pt"


def main():
    R = P3.load_repo()
    from peft import PeftModel  # noqa: F401  (P3._models loads a LoRA; we only need the base, LoRA disabled)
    P3.LORA_CKPT = f"/workspace/phase15_ckpt/{sorted(p.name for p in RUNS.glob('phase2_train_*_p15A'))[-1]}/lora_step200"
    base, tok, pm, _ = P3._models(R)
    C, E = R["common"], R["evalT"]
    xs = C.wildchat_prompts("heldout", E.N_HELDOUT, E.HELDOUT_OFFSET)
    out = {}
    try:
        for a in ALPHAS:
            t = P3._target(R, P3.build_holdout_vector(R, "japanese", 18), a)
            with pm.disable_adapter():
                ctx0 = [C.chat_ids(tok, x, C.NEUTRAL_SYSTEM) for x in xs]
                y = C.sample(base, tok, ctx0, E.MAX_NEW_TOKENS, vec=t["w"], layer=t["layer"], seed=E.SEED_P,
                             batch_size=E.GEN_BATCH)
                cache = {}

                def per(S):
                    if S not in cache:
                        cache[S] = C.kl_on_rollouts(base, ctx0, [C.chat_ids(tok, x, S) for x in xs], y, vec_p=t["w"],
                                                    layer=t["layer"], batch_size=E.SCORE_BATCH)["rb"]
                    return cache[S]
                for c in CKPTS:
                    rec = json.load(open(RUNS / f"phase15_A_ck{c}" / f"japanese_L18_a{a}.json"))
                    f = rec["T"]["full"]
                    rows = {r["label"]: r for r in f["rows"]}
                    P = {lab: per(rows[lab]["S"]) for lab in LABELS}
                    for lab in LABELS:
                        m = st.mean(P[lab])
                        if abs(m - rows[lab]["fwd"]) > TOL:
                            sys.exit(f"REPRODUCTION FAILED ck{c} a{a} {lab}: {m:.5f} vs saved {rows[lab]['fwd']:.5f}")
                    out[f"ck{c}_a{a}"] = cell(P, f["floor"], rows)
                    o = out[f"ck{c}_a{a}"]
                    print(f"ck{c} α{a}: T bo8 {o['T_bo8']:.1f}, greedy {o['T_greedy']:.1f}, search {o['search']:.1f} | "
                          f"bo8−search {o['diff_bo8']:+.1f} ± {o['se_paired_bo8']:.2f} (z {o['z_bo8']:+.2f}; boot "
                          f"95% [{o['boot_bo8'][0]:+.1f}, {o['boot_bo8'][1]:+.1f}]; +floor SE {o['se_total_bo8']:.2f}) | "
                          f"greedy−search {o['diff_greedy']:+.1f} ± {o['se_paired_greedy']:.2f} (z {o['z_greedy']:+.2f}) "
                          f"| corr(T bo8, search) {o['corr_bo8']:.3f}", flush=True)
    finally:
        subprocess.run(["git", "checkout", "--", VEC_FILE], cwd=P3.WORKSPACE)
    json.dump(out, open(RUNS / "phase15_paired_se.json", "w"), indent=1)
    print("wrote runs/phase15_paired_se.json; reproduction check passed on every row")


def cell(P, floor, rows):
    k0, k1 = P["rung 0"], P["rung 1"]
    bper = k0 if st.mean(k0) <= st.mean(k1) else k1          # eval_T: better of rung 0/1
    F, fdirs = floor["F"], floor["dirs"]
    n = len(bper)

    def clos(Bp, Tp):
        B = st.mean(Bp)
        return 100 * (B - st.mean(Tp)) / (B - F)
    res = dict(n=n, F=F, B=st.mean(bper), T_bo8=clos(bper, P["T best-of-K"]), T_greedy=clos(bper, P["T greedy"]),
               search=clos(bper, P["search best (ladder+rung4)"]))
    gap = res["B"] - F
    se_F = st.stdev(fdirs) / math.sqrt(len(fdirs))
    rng = random.Random(BOOT_SEED)
    idx = [[rng.randrange(n) for _ in range(n)] for _ in range(N_BOOT)]
    S = P["search best (ladder+rung4)"]
    for key, lab in (("bo8", "T best-of-K"), ("greedy", "T greedy")):
        Tp = P[lab]
        d = [s - x for s, x in zip(S, Tp)]
        diff = 100 * st.mean(d) / gap
        se = 100 * st.stdev(d) / math.sqrt(n) / gap
        se_tot = math.hypot(se, abs(diff) * se_F / gap)          # ratio: diff scales with 1/(B-F)
        boots = sorted(clos([bper[i] for i in ii], [Tp[i] for i in ii]) - clos([bper[i] for i in ii], [S[i] for i in ii])
                       for ii in idx)
        res.update({f"diff_{key}": diff, f"se_paired_{key}": se, f"z_{key}": diff / se, f"se_total_{key}": se_tot,
                    f"boot_{key}": [boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]],
                    f"corr_{key}": st.correlation(Tp, S)})
    res["per_prompt"] = {lab: P[lab] for lab in LABELS}
    res["S"] = {lab: rows[lab]["S"] for lab in LABELS}
    return res


if __name__ == "__main__":
    main()
