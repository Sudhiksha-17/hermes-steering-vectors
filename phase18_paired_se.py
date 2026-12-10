"""Phase 18: exact paired SEs of step-200 prompts (method = phase16_paired_se.py: the eval's held-out scoring repeated
per prompt on the same steered rollouts; every T row and every reference must reproduce its saved value first).

Japanese W runs (both alpha): against target (D_ja + N_en), arm A, the saved search (Phase 16 references, which must
reproduce REF_CLOSURE) and the same-seed C3 run's step-200 best-of-8 prompt ("C3_same_seed").
Italian / Spanish runs (L12 alpha 0.3): against the run's own fresh rung-4 search best ("search", from the same eval
record; its saved held-out value must reproduce). Floor and B come from the run's own record.
For T row X and reference R: d_i = KL_R,i - KL_X,i (positive = X closes more), diff = 100 mean(d) / (B - F).
Writes runs/phase18_paired_se.json (merged with what is there). Restores the vector files on exit.
Usage: python phase18_paired_se.py <run> [<run> ...]      e.g. Wjas0 Wjas1 Wjas2 | C3its0 ...
"""
import json
import os
import re
import statistics as st
import subprocess
import sys

import phase3_eval as P3
from phase16_paired_se import REF_CLOSURE, REF_TOL, TOL, compare, ref_prompts

RUNS = P3.RUNS
T_LABELS = ["T best-of-K", "T greedy"]
CELLS = {"ja": ("japanese", 18, [0.2, 0.3]), "it": ("italian", 12, [0.3]), "es": ("spanish", 12, [0.3])}
VEC_FILES = ["vectors/japanese_L18.pt", "vectors/italian_L12.pt", "vectors/spanish_L12.pt"]
OUT = RUNS / "phase18_paired_se.json"


def main():
    runs = sys.argv[1:]
    by_lang = {}
    for r in runs:
        by_lang.setdefault(re.fullmatch(r"(?:W|C3)(ja|it|es)s\d+", r).group(1), []).append(r)
    R = P3.load_repo()
    import glob
    P3.LORA_CKPT = sorted(glob.glob("/workspace/phase15_ckpt/phase2_train_*_p15A/lora_step200"))[-1]  # base only
    base, tok, pm, _ = P3._models(R)
    C, E = R["common"], R["evalT"]
    xs = C.wildchat_prompts("heldout", E.N_HELDOUT, E.HELDOUT_OFFSET)
    out = json.load(open(OUT)) if OUT.exists() else {}
    try:
        for lg, rs in by_lang.items():
            lang, layer, alphas = CELLS[lg]
            for a in alphas:
                recs = {r: RUNS / f"phase18_{r}_ck200" / f"{lang}_L{layer}_a{a}.json" for r in rs}
                recs = {r: json.load(open(p)) for r, p in recs.items() if p.exists()}
                if not recs:
                    continue
                t = P3._target(R, P3.build_holdout_vector(R, lang, layer), a)
                with pm.disable_adapter():
                    ctx0 = [C.chat_ids(tok, x, C.NEUTRAL_SYSTEM) for x in xs]
                    y = C.sample(base, tok, ctx0, E.MAX_NEW_TOKENS, vec=t["w"], layer=t["layer"], seed=E.SEED_P,
                                 batch_size=E.GEN_BATCH)
                    cache = {}

                    def per(S):
                        if S not in cache:
                            cache[S] = C.kl_on_rollouts(base, ctx0, [C.chat_ids(tok, x, S) for x in xs], y,
                                                        vec_p=t["w"], layer=t["layer"], batch_size=E.SCORE_BATCH)["rb"]
                        return cache[S]
                    if lg == "ja":                                     # Phase 16 references and floor
                        refs, a_rows = ref_prompts(a)
                        floor = json.load(open(RUNS / "phase15_A_ck200" / f"japanese_L18_a{a}.json"))["T"]["full"]["floor"]
                    for r, rec in recs.items():
                        f = rec["T"]["full"]
                        rows = {x["label"]: x for x in f["rows"]}
                        if lg != "ja":
                            a_rows, floor = rows, f["floor"]
                            sb = next(x for lab, x in rows.items() if lab.startswith("search best"))
                            refs = {"search": sb["S"]}
                        k0, k1 = per(a_rows["rung 0"]["S"]), per(a_rows["rung 1"]["S"])
                        bper = k0 if st.mean(k0) <= st.mean(k1) else k1
                        F, fdirs = floor["F"], floor["dirs"]
                        gap = st.mean(bper) - F
                        clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
                        RP = {k: per(S) for k, S in refs.items()}
                        for k in RP:                                   # references reproduce
                            want = REF_CLOSURE[(k, a)] if lg == "ja" else 100 * sb["vs_floor"]
                            if abs(clos(bper, RP[k]) - want) > REF_TOL:
                                sys.exit(f"REFERENCE REPRODUCTION FAILED {r} {k} a{a}: {clos(bper, RP[k]):.2f} vs {want:.2f}")
                        key = f"{r}_ck200_a{a}"
                        o = out[key] = dict(n=len(bper), F=F, B=st.mean(bper), S={}, closure={}, vs={},
                                            refs={k: S for k, S in refs.items()})
                        if lg != "ja":
                            o["closure"]["search"] = clos(bper, RP["search"])
                        for lab in T_LABELS:
                            Tp = per(rows[lab]["S"])
                            if abs(st.mean(Tp) - rows[lab]["fwd"]) > TOL:
                                sys.exit(f"REPRODUCTION FAILED {key} {lab}: {st.mean(Tp):.5f} vs {rows[lab]['fwd']:.5f}")
                            o["S"][lab], o["closure"][lab] = rows[lab]["S"], clos(bper, Tp)
                            o["vs"][lab] = {k: compare(bper, Tp, RP[k], F, fdirs, gap, clos) for k in RP}
                            if lg == "ja":                             # W's difference from the same-seed C3 run
                                s = re.search(r"s(\d+)$", r).group(1)
                                mp = RUNS / f"phase16_C3{'' if s == '0' else 's' + s}_ck200" / f"japanese_L18_a{a}.json"
                                mS = {x["label"]: x for x in json.load(open(mp))["T"]["full"]["rows"]}["T best-of-K"]["S"]
                                o["vs"][lab]["C3_same_seed"] = compare(bper, Tp, per(mS), F, fdirs, gap, clos)
                        v = o["vs"]["T best-of-K"]
                        print(f"{key}: bo8 {o['closure']['T best-of-K']:.1f} greedy {o['closure']['T greedy']:.1f} | "
                              + " | ".join(f"bo8−{k} {v[k]['diff']:+.1f} ± {v[k]['se']:.2f}" for k in v), flush=True)
                json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    finally:
        subprocess.run(["git", "checkout", "--", *VEC_FILES], cwd=P3.WORKSPACE)
    print("wrote runs/phase18_paired_se.json; every T row and reference reproduced")


if __name__ == "__main__":
    main()
