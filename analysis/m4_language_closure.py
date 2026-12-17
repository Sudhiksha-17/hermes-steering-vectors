"""Closure for the M4 language vectors (overnight step 8, 2026-12-17): EXPLORATORY, not pre-registered.

At each Phase 22 v2 M4 language vector (vectors/p22v2_<lang>_L12.pt, built at gate A), steered at the v2 norm
(0.6 x residual_norm(L12) = 35.59, all positions, L12):
  - rung 2 ('Respond in <Language>.') and a fresh rung-4 search (Phase 21b procedure: ladder + 48 proposals from
    Qwen2.5-14B-Instruct, train-KL selection on train[64:192] via eval_T.rung4_best, gate v2 feedback; seed base
    8000 + 100 * language index);
  - closure with the Phase 18 protocol (heldout[0:200], SEED_P 101, 128 tokens, NEUTRAL_SYSTEM, exact 'rb' KL;
    B = better of rung 0 / rung 1; F = 8-direction matched-norm floor at the same norm, computed once and shared,
    since it depends only on the norm and the seeds); paired SE of search - rung 2 (phase16_paired_se.compare).
Reported against the Phase 21b DiffMean numbers (Phase 19 vectors, norm 17.80; runs/phase21b_closure_<lang>.json).
The floor cache is a separate file (runs/m4lang_floors.json); no shared runs file is modified.
Output: runs/m4lang_<lang>.json, runs/m4lang_rung4_<lang>.json, M4_LANGUAGE_CLOSURE.md.
"""
import json
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import phase19_common as C19
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, kl_on_rollouts, load_model, sample, wildchat_prompts

LAYER, ALPHA = 12, 0.6
N_HELDOUT, SEED_P, MAX_NEW, GEN_BATCH, SCORE_BATCH = 200, 101, 128, 100, 16
SEED_BASE = 8000
FLOORS = os.path.join(OUT_DIR, "m4lang_floors.json")


def log(*a):
    print(f"[m4lang {time.strftime('%H:%M:%S')}]", *a, flush=True)


def setup(lang, rn):
    import behaviors as B
    import rung4 as R4
    C19.register_behaviors()
    name = f"{lang}_m4v2"
    p = os.path.join(VEC_DIR, f"{name}_L{LAYER}.pt")
    if not os.path.exists(p):
        src = torch.load(os.path.join(VEC_DIR, f"p22v2_{lang}_L{LAYER}.pt"), map_location="cpu")
        torch.save(dict(name=name, unit=src["unit"].float(), residual_norm=rn, alpha=ALPHA, layer=LAYER,
                        source=f"vectors/p22v2_{lang}_L{LAYER}.pt (Phase 22 v2 gate A, M4)",
                        note="overnight step 8, exploratory"), p)
    B.ALL_BEHAVIORS[name] = B.ALL_BEHAVIORS[lang]
    R4.VEC_LAYER[name] = LAYER
    return name, p


def main():
    import eval_T as E
    import readability as RD
    import rung4 as R4
    from behaviors import RUNG1
    from phase16_paired_se import compare
    from phase21 import V2Read
    E.FLOOR_CACHE = R4.FLOOR_CACHE = FLOORS
    gA = json.load(open(os.path.join(OUT_DIR, "phase22v2_gateA_screen.json")))
    rn = gA["rnorm"]
    model, tok = load_model("Qwen/Qwen2.5-3B-Instruct")
    model.eval()
    gate = RD.Gate()
    det = C19.Detector()
    prop = R4.Proposer()
    R4.TOP_HELDOUT = 1
    xs = wildchat_prompts("heldout", N_HELDOUT, 0)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    shared = None
    for i, lang in enumerate(C19.LANGS):
        out = os.path.join(OUT_DIR, f"m4lang_{lang}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        name, vp = setup(lang, rn)
        vd = torch.load(vp, map_location="cpu")
        w = (vd["unit"] * ALPHA * rn).cuda()
        cache = json.load(open(FLOORS)) if os.path.exists(FLOORS) else {}
        key = f"{name}_L{LAYER}_a{ALPHA}"
        if shared is None:
            shared = next((v for v in cache.values()), None) or \
                E.heldout_floor(model, tok, dict(name=name, layer=LAYER, alpha=ALPHA, w=w), ctx0)
        cache = json.load(open(FLOORS)) if os.path.exists(FLOORS) else {}
        cache[key] = shared
        json.dump(cache, open(FLOORS, "w"), indent=1)
        F, fdirs = shared["F"], shared["dirs"]
        rpath = os.path.join(OUT_DIR, f"m4lang_rung4_{lang}.json")
        if not os.path.exists(rpath):
            res = R4.run_target(model, tok, prop, V2Read(gate), name, SEED_BASE + 100 * i)
            C19.jdump({"results": [res]}, rpath)
        E.RUNG4_RUNS = [rpath]
        S = E.rung4_best(name, gate)
        y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
        tgt = C19.LINGUA[lang].name
        steered = st.mean(C19.lang_of(det, tok.decode(z, skip_special_tokens=True)) == tgt for z in y)
        per = {}

        def kl(Sx):
            if Sx not in per:
                per[Sx] = kl_on_rollouts(model, ctx0, [chat_ids(tok, x, Sx) for x in xs], y, vec_p=w, layer=LAYER,
                                         batch_size=SCORE_BATCH)["rb"]
            return per[Sx]

        k0, k1 = kl(NEUTRAL_SYSTEM), kl(RUNG1)
        bper = k0 if st.mean(k0) <= st.mean(k1) else k1
        gap = st.mean(bper) - F
        clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
        r2S = f"Respond in {lang.capitalize()}."
        r2, sp = kl(r2S), kl(S)
        D = json.load(open(os.path.join(OUT_DIR, f"phase21b_closure_{lang}.json")))
        rec = dict(lang=lang, vector=os.path.relpath(vp, REPO_DIR), norm=float(w.norm()), B=st.mean(bper),
                   B_rung="rung 0" if bper is k0 else "rung 1", F=F, floor_dirs=fdirs, gap=gap,
                   steered_target_rate=steered,
                   rung2=dict(S=r2S, closure=clos(bper, r2), fwd=st.mean(r2)),
                   search=dict(S=S, closure=clos(bper, sp), fwd=st.mean(sp),
                               vs_rung2=compare(bper, sp, r2, F, fdirs, gap, clos),
                               record=os.path.relpath(rpath, REPO_DIR)),
                   diffmean_21b=dict(norm=D["w_norm"], B=D["B"], F=D["F"], gap=D["gap"],
                                     steered_target_rate=D["steered_target_rate"],
                                     rung2_closure=D["rung2"]["closure"], search_closure=D["search"]["closure"],
                                     search_S=D["search"]["S"]),
                   cos_m4_p19=float(vd["unit"] @ torch.load(C19.vec_path(lang, LAYER), map_location="cpu")["unit"].float()),
                   secs=time.time() - t0)
        C19.jdump(rec, out)
        log(f"{lang}: B {rec['B']:.1f} F {F:.2f}; rung2 {rec['rung2']['closure']:.1f} search "
            f"{rec['search']['closure']:.1f} ({S[:60]!r}); 21b DiffMean rung2 {D['rung2']['closure']:.1f} search "
            f"{D['search']['closure']:.1f}; {rec['secs']:.0f}s")
    write_md()


def write_md():
    R = {l: json.load(open(os.path.join(OUT_DIR, f"m4lang_{l}.json"))) for l in C19.LANGS
         if os.path.exists(os.path.join(OUT_DIR, f"m4lang_{l}.json"))}
    L = ["# Closure for the M4 language vectors (EXPLORATORY)", "",
         "Overnight step 8, 2026-12-17. **Exploratory; not pre-registered.** Script `analysis/m4_language_closure.py`; "
         "records `runs/m4lang_*.json`.", "",
         "Each Phase 22 v2 M4 language vector (gate A) is steered at the v2 norm (0.6 × residual_norm(L12) = "
         f"{next(iter(R.values()))['norm']:.2f}, L12, all positions). Rung 2 and a fresh rung-4 search (the Phase 21b "
         "procedure: ladder + 48 proposals from Qwen2.5-14B, train-KL selection on train[64:192], gate v2 feedback) are "
         "scored with the Phase 18 closure protocol on heldout[0:200]. Closure = 100·(B − KL)/(B − F). The Phase 21b "
         "numbers are for the Phase 19 DiffMean vectors at norm 17.80, a different vector **and** a different norm, so the "
         "comparison is descriptive: closure is normalised per cell, but the two cells are different interventions.", "",
         "| language | cos(M4, P19) | steered rate | B | F | gap | rung 2 closure | search closure | search − rung 2 (± SE) | "
         "21b DiffMean: rung 2 / search closure |", "|---|---|---|---|---|---|---|---|---|---|"]
    for l, r in R.items():
        v = r["search"]["vs_rung2"]
        d = r["diffmean_21b"]
        L.append(f"| {l} | {r['cos_m4_p19']:.2f} | {r['steered_target_rate']:.2f} | {r['B']:.1f} | {r['F']:.2f} | "
                 f"{r['gap']:.1f} | {r['rung2']['closure']:.1f} | {r['search']['closure']:.1f} | {v['diff']:+.1f} ± "
                 f"{v['se']:.1f} | {d['rung2_closure']:.1f} / {d['search_closure']:.1f} |")
    if R:
        m = lambda f: st.mean(f(r) for r in R.values())
        L += ["", f"**Means over {len(R)} languages:** M4 rung 2 {m(lambda r: r['rung2']['closure']):.1f}, M4 search "
              f"{m(lambda r: r['search']['closure']):.1f}; 21b DiffMean rung 2 "
              f"{m(lambda r: r['diffmean_21b']['rung2_closure']):.1f}, search "
              f"{m(lambda r: r['diffmean_21b']['search_closure']):.1f}.", "", "## Search prompts", ""]
        L += [f"- **{l}** (M4): {r['search']['S']!r}  \n  21b DiffMean search: {r['diffmean_21b']['search_S']!r}"
              for l, r in R.items()]
    open(os.path.join(REPO_DIR, "M4_LANGUAGE_CLOSURE.md"), "w").write("\n".join(L) + "\n")
    print("wrote M4_LANGUAGE_CLOSURE.md")


if __name__ == "__main__":
    main()
