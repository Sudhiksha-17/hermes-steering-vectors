"""Phase 16: exact paired SE of each arm's prompts against the three reference points, per checkpoint x alpha.

Method = phase15_paired_se.py: the eval's held-out scoring repeated exactly (phase3_eval._target, Japanese L18 at the
eval alpha, the same 200 held-out prompts, steered rollouts SEED_P / GEN_BATCH, kl_on_rollouts / SCORE_BATCH), per
prompt. Checks before reporting anything: every T row reproduces its saved eval mean (TOL), and every reference
reproduces its known closure (REF_CLOSURE, to 0.05 points).

References (closure vs floor, points):
  target  D_ja + N_en, the hand-built prompt of the Phase 15 ablation           58.0 / 76.6
  armA    Phase 15 arm A step-200 best-of-8 prompt (per alpha, as evaluated)   56.1 / 73.8
  search  the saved search best (ladder + rung4), the naming prompt            51.5 / 65.1
For T row X and reference R: d_i = KL_R,i - KL_X,i (positive = X closes more), diff = 100 mean(d) / (B - F),
paired SE = 100 sd(d) / sqrt(n) / (B - F), plus a 10k-resample bootstrap CI and floor SE in quadrature.
Writes runs/phase16_paired_se.json. Restores the vector file's saved alpha on exit.
C2 arms are also compared with the same-seed C3 run's step-200 best-of-8 prompt ("C3_same_seed").
Usage: python phase16_paired_se.py [arm ...]       (default: every runs/phase16_<arm>_ck* present)
"""
import glob
import json
import math
import os
import random
import statistics as st
import subprocess
import sys

import phase3_eval as P3

RUNS = P3.RUNS
CKPTS = [50, 100, 150, 200]
ALPHAS = [0.2, 0.3]
T_LABELS = ["T best-of-K", "T greedy"]
N_BOOT, BOOT_SEED = 10000, 0
TOL = 1e-3
REF_TOL = 0.05
VEC_FILE = "vectors/japanese_L18.pt"
REF_CLOSURE = {("target", 0.2): 58.01, ("target", 0.3): 76.56, ("armA", 0.2): 56.08, ("armA", 0.3): 73.83,
               ("search", 0.2): 51.52, ("search", 0.3): 65.12}


def ref_prompts(a):
    ab = json.load(open(RUNS / "phase15_ablation.json"))
    rec = json.load(open(RUNS / "phase15_A_ck200" / f"japanese_L18_a{a}.json"))
    rows = {r["label"]: r for r in rec["T"]["full"]["rows"]}
    return {"target": ab["prompts"]["D_ja+N_en"], "armA": rows["T best-of-K"]["S"],
            "search": rows["search best (ladder+rung4)"]["S"]}, rows


def main():
    arms = sys.argv[1:] or sorted({os.path.basename(p).split("_")[1] for p in glob.glob(str(RUNS / "phase16_*_ck*"))})
    R = P3.load_repo()
    P3.LORA_CKPT = sorted(glob.glob("/workspace/phase15_ckpt/phase2_train_*_p15A/lora_step200"))[-1]  # base only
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
                refs, a_rows = ref_prompts(a)
                floor = json.load(open(RUNS / "phase15_A_ck200" / f"japanese_L18_a{a}.json"))["T"]["full"]["floor"]
                k0, k1 = per(a_rows["rung 0"]["S"]), per(a_rows["rung 1"]["S"])
                bper = k0 if st.mean(k0) <= st.mean(k1) else k1
                F, fdirs = floor["F"], floor["dirs"]
                gap = st.mean(bper) - F
                clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
                RP = {k: per(S) for k, S in refs.items()}
                for k in RP:
                    c = clos(bper, RP[k])
                    if abs(c - REF_CLOSURE[(k, a)]) > REF_TOL:
                        sys.exit(f"REFERENCE REPRODUCTION FAILED {k} a{a}: {c:.2f} vs {REF_CLOSURE[(k, a)]}")
                print(f"α{a}: references reproduce: " + ", ".join(f"{k} {clos(bper, RP[k]):.2f}" for k in RP), flush=True)
                for arm in arms:
                    for c in CKPTS:
                        p = RUNS / f"phase16_{arm}_ck{c}" / f"japanese_L18_a{a}.json"
                        if not p.exists():
                            continue
                        f = json.load(open(p))["T"]["full"]
                        rows = {r["label"]: r for r in f["rows"]}
                        key = f"{arm}_ck{c}_a{a}"
                        o = out[key] = dict(n=len(bper), F=F, B=st.mean(bper), S={}, closure={}, vs={})
                        for lab in T_LABELS:
                            Tp = per(rows[lab]["S"])
                            if abs(st.mean(Tp) - rows[lab]["fwd"]) > TOL:
                                sys.exit(f"REPRODUCTION FAILED {key} {lab}: {st.mean(Tp):.5f} vs {rows[lab]['fwd']:.5f}")
                            o["S"][lab], o["closure"][lab] = rows[lab]["S"], clos(bper, Tp)
                            o["vs"][lab] = {k: compare(bper, Tp, RP[k], F, fdirs, gap, clos) for k in RP}
                            mp = RUNS / f"phase16_C3{arm[2:]}_ck{c}" / f"japanese_L18_a{a}.json"
                            if arm.startswith("C2") and mp.exists():      # C2's cost vs the same-seed G = 24 run
                                mS = {r["label"]: r for r in json.load(open(mp))["T"]["full"]["rows"]}["T best-of-K"]["S"]
                                o["vs"][lab]["C3_same_seed"] = compare(bper, Tp, per(mS), F, fdirs, gap, clos)
                        v = o["vs"]["T best-of-K"]
                        print(f"{key}: bo8 {o['closure']['T best-of-K']:.1f} greedy {o['closure']['T greedy']:.1f} | "
                              + " | ".join(f"bo8−{k} {v[k]['diff']:+.1f} ± {v[k]['se']:.2f}" for k in RP), flush=True)
    finally:
        subprocess.run(["git", "checkout", "--", VEC_FILE], cwd=P3.WORKSPACE)
    json.dump(out, open(RUNS / "phase16_paired_se.json", "w"), indent=1, ensure_ascii=False)
    print("wrote runs/phase16_paired_se.json; every T row and reference reproduced")


def compare(bper, Tp, Rp, F, fdirs, gap, clos):
    n = len(Tp)
    d = [r - x for r, x in zip(Rp, Tp)]
    diff = 100 * st.mean(d) / gap
    se = 100 * st.stdev(d) / math.sqrt(n) / gap
    se_F = st.stdev(fdirs) / math.sqrt(len(fdirs))
    rng = random.Random(BOOT_SEED)
    boots = sorted(clos([bper[i] for i in ii], [Tp[i] for i in ii]) - clos([bper[i] for i in ii], [Rp[i] for i in ii])
                   for ii in ([rng.randrange(n) for _ in range(n)] for _ in range(N_BOOT)))
    return dict(diff=diff, se=se, z=diff / se if se else float("nan"), se_total=math.hypot(se, abs(diff) * se_F / gap),
                ci=[boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]], corr=st.correlation(Tp, Rp))


if __name__ == "__main__":
    main()
