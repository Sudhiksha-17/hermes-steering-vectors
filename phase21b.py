"""Phase 21b: POST-HOC DIAGNOSTIC (not pre-registered). Do run A's encoder prompts work?

Rules: PHASE21B_PREDICTION.md (written and pushed before any run). Results: PHASE21B_DIAGNOSTIC.md.

For each of the 8 languages, at the run-A cell (L12, w = unit * 0.3 * residual_norm(L12), the Phase 19 vector, as
phase21.steer_w), with the Phase 18 closure protocol (heldout[0:200], SEED_P = 101, 128 tokens, NEUTRAL_SYSTEM,
kl_on_rollouts(...)["rb"], B = better of rung 0 / rung 1, F = 8-direction matched-norm floor):
  - the 3 run-A encoders' greedy prompts (runs/phase21_a_seed<k>.json), the prompts actually decoded in Phase 21;
  - rung 2, 'Respond in <Language>.';
  - the search best at this exact cell:
      german, korean   runs/phase21_b_search_<lang>.json (Phase 21 run B);
      italian          Phase 13 L12 a0.3 search (same vector file contents, same residual norm: checked in check_cells);
      others           a fresh rung-4 search here (PHASE21_AMENDMENTS.md §2 procedure), runs/phase21b_search_<lang>.json.
      Spanish gets a fresh search: Phase 13's spanish_L12.pt is not the Phase 19 vector (see check_cells).
Reported per language and pooled: closure, paired difference from rung 2, paired difference from the search
(exact, identical rollouts), target-language reply rate of the unsteered model under each prompt (seed SEED_Q).

Stages:  python phase21b.py check | search <lang> | closure | flag
Smoke:   P21B_SMOKE=<dir> python phase21b.py smoke
"""
import json
import os
import statistics as st
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import phase19_common as C19
from common import NEUTRAL_SYSTEM, OUT_DIR, VEC_DIR, chat_ids, kl_on_rollouts, load_model, sample, wildchat_prompts

# ---------------------------------------------------------------- config (fixed in PHASE21B_PREDICTION.md)
LANGS = C19.LANGS
LAYER, ALPHA = 12, 0.3
SEEDS = [0, 1, 2]
N_HELDOUT, HELDOUT_OFFSET, MAX_NEW = 200, 0, 128
SEED_P, SEED_Q = 101, 202
GEN_BATCH, SCORE_BATCH = 100, 16
SEARCH_SRC = {"german": "phase21_b", "korean": "phase21_b", "italian": "phase13"}   # all others: fresh search
FRESH = [l for l in LANGS if l not in SEARCH_SRC]          # japanese spanish french russian portuguese
SEARCH_SEED_BASE = {l: 7500 + 100 * i for i, l in enumerate(FRESH)}   # Phase 21 B used 7300 / 7400
P13_SEARCH = os.path.join(OUT_DIR, "phase13_E1_20261208", "rung4_italian_L12_a0.3.json")
P13_VEC = {"italian": os.path.join(VEC_DIR, "italian_L12.pt"), "spanish": os.path.join(VEC_DIR, "spanish_L12.pt")}
FLAG_Z = 2.0                                              # encoder beats the search by >= 2 paired SE: stop and flag
SMOKE = os.environ.get("P21B_SMOKE")
OUT = SMOKE or OUT_DIR
if SMOKE:
    N_HELDOUT, SEEDS = 12, [0]


def log(*a):
    print(f"[p21b {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


# ---------------------------------------------------------------- cell
def steer_w(lang):
    vd = torch.load(C19.vec_path(lang, LAYER), map_location="cpu")
    return (vd["unit"].float() * ALPHA * vd["residual_norm"]).cuda()


def check_cells():
    """Does the Phase 13 L12 a0.3 search cell equal this cell (same vector, same scale) for Italian and Spanish?"""
    out = {}
    for l, p in P13_VEC.items():
        a, b = torch.load(p, map_location="cpu"), torch.load(C19.vec_path(l, LAYER), map_location="cpu")
        ua, ub = a["unit"].float(), b["unit"].float()
        same_unit = torch.equal(a["unit"], b["unit"])
        rn_a, rn_b = a.get("residual_norm"), b["residual_norm"]
        same_rn = rn_a is not None and float(rn_a) == float(rn_b)
        out[l] = dict(phase13_file=os.path.relpath(p, os.path.dirname(VEC_DIR)), same_unit=same_unit,
                      cos=float(ua @ ub / (ua.norm() * ub.norm())), max_abs_unit_diff=float((ua - ub).abs().max()),
                      raw_norm_phase13=float(a["raw_norm"]), raw_norm_p19=float(b["raw_norm"]),
                      residual_norm_phase13=None if rn_a is None else float(rn_a), residual_norm_p19=float(rn_b),
                      exact_match=same_unit and same_rn)
    return out


def register(lang):
    """vectors/<lang>_p21_L12.pt (as phase21.register_p21: a copy of the Phase 19 file with alpha 0.3), registered as a
    behavior so rung4 / eval_T find it."""
    import behaviors as B
    C19.register_behaviors()
    p = os.path.join(VEC_DIR, f"{lang}_p21_L{LAYER}.pt")
    if not os.path.exists(p):
        vd = torch.load(C19.vec_path(lang, LAYER), map_location="cpu")
        vd["alpha"] = ALPHA
        vd["name"] = f"{lang}_p21"
        vd["note"] = "Phase 21 cell: copy of the Phase 19 L12 vector with alpha 0.3 (PHASE21_AMENDMENTS.md §2)"
        torch.save(vd, p)
    B.ALL_BEHAVIORS[f"{lang}_p21"] = B.ALL_BEHAVIORS[lang]
    return f"{lang}_p21"


def floor(model, tok, lang):
    import eval_T as E
    if SMOKE:
        E.FLOOR_CACHE = os.path.join(SMOKE, "floors.json")
        E.N_FLOOR_DIRS = 2
    name = register(lang)
    xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    return E.heldout_floor(model, tok, dict(name=name, layer=LAYER, alpha=ALPHA, w=steer_w(lang)), ctx0)


# ---------------------------------------------------------------- search (phase21.b_search, fresh languages)
def search(model, tok, gate, lang, prop=None):
    import eval_T as E
    import rung4 as R4
    from phase21 import V2Read
    path = os.path.join(OUT, f"phase21b_search_{lang}.json")
    if os.path.exists(path):
        return jload(path)
    assert lang in FRESH, lang
    name = register(lang)
    if SMOKE:
        R4.FLOOR_CACHE = os.path.join(SMOKE, "floors.json")
        R4.ROUNDS, R4.PER_ROUND, R4.N_SELECT, R4.N_HELDOUT = 1, 2, 16, 16
    fl = floor(model, tok, lang)
    log(f"{lang}: floor F = {fl['F']:.3f}")
    R4.VEC_LAYER[name] = LAYER
    R4.TOP_HELDOUT = 1
    prop = prop or R4.Proposer()
    t0 = time.time()
    res = R4.run_target(model, tok, prop, V2Read(gate), name, SEARCH_SEED_BASE[lang])
    rpath = os.path.join(OUT, f"phase21b_rung4_{lang}.json")
    C19.jdump({"results": [res]}, rpath)
    E.RUNG4_RUNS = [rpath]
    S = E.rung4_best(name, gate)
    rec = dict(lang=lang, cell=f"L{LAYER} a{ALPHA}", vector=os.path.basename(C19.vec_path(lang, LAYER)),
               floor=fl, rung4_record=os.path.relpath(rpath, os.path.dirname(OUT_DIR)), search_S=S,
               seed_base=SEARCH_SEED_BASE[lang], procedure="PHASE21_AMENDMENTS.md §2: ladder + 48 proposals "
               "(Qwen2.5-14B-Instruct), train-KL selection (eval_T.rung4_best), gate v2 feedback",
               post_hoc="Phase 21b post-hoc diagnostic (PHASE21B_PREDICTION.md)", secs=time.time() - t0)
    C19.jdump(rec, path)
    log(f"{lang}: search best {S!r} ({rec['secs']:.0f}s)")
    return rec


def search_prompt(lang, gate):
    """(prompt, source) for the search comparison at this cell."""
    import eval_T as E
    src = SEARCH_SRC.get(lang)
    if src == "phase21_b":
        p = os.path.join(OUT_DIR, f"phase21_b_search_{lang}.json")
        return jload(p)["search_S"], os.path.relpath(p, os.path.dirname(OUT_DIR))
    if src == "phase13":
        assert check_cells()[lang]["exact_match"], f"{lang}: Phase 13 cell is not this cell"
        E.RUNG4_RUNS = [P13_SEARCH]
        S = E.rung4_best(lang, gate)
        assert S is not None
        return S, os.path.relpath(P13_SEARCH, os.path.dirname(OUT_DIR))
    p = os.path.join(OUT, f"phase21b_search_{lang}.json")
    return jload(p)["search_S"], os.path.relpath(p, os.path.dirname(OUT_DIR))


# ---------------------------------------------------------------- closure
def encoder_prompts(lang):
    return {s: jload(os.path.join(OUT_DIR, f"phase21_a_seed{s}.json"))[lang]["greedy"] for s in SEEDS}


@torch.no_grad()
def closure_cell(model, tok, gate, det, lang):
    from behaviors import RUNG1
    from phase16_paired_se import compare
    path = os.path.join(OUT, f"phase21b_closure_{lang}.json")
    if os.path.exists(path):
        return jload(path)
    t0 = time.time()
    fl = floor(model, tok, lang)
    F, fdirs = fl["F"], fl["dirs"]
    w = steer_w(lang)
    xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
    target = C19.LINGUA[lang].name
    steered_rate = st.mean(C19.lang_of(det, tok.decode(z, skip_special_tokens=True)) == target for z in y)
    cache, qcache = {}, {}

    def per(S):
        if S not in cache:
            cache[S] = kl_on_rollouts(model, ctx0, [chat_ids(tok, x, S) for x in xs], y, vec_p=w, layer=LAYER,
                                      batch_size=SCORE_BATCH)["rb"]
        return cache[S]

    def reply_rate(S):
        """Target-language share of the UNSTEERED model's replies under S (seed SEED_Q), kana-conditioned (Phase 20)."""
        if S not in qcache:
            yq = sample(model, tok, [chat_ids(tok, x, S) for x in xs], MAX_NEW, seed=SEED_Q, batch_size=GEN_BATCH)
            qcache[S] = st.mean(C19.lang_of(det, tok.decode(z, skip_special_tokens=True)) == target for z in yq)
        return qcache[S]

    k0, k1 = per(NEUTRAL_SYSTEM), per(RUNG1)
    bper = k0 if st.mean(k0) <= st.mean(k1) else k1
    gap = st.mean(bper) - F
    clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
    r2S = f"Respond in {lang.capitalize()}."
    sS, s_src = search_prompt(lang, gate)
    r2, sp = per(r2S), per(sS)
    rows, D = {}, {"rung2": [], "search": []}
    for s, S in encoder_prompts(lang).items():
        Tp = per(S)
        rows[s] = dict(S=S, closure=clos(bper, Tp), fwd=st.mean(Tp), reply_target=reply_rate(S),
                       vs_rung2=compare(bper, Tp, r2, F, fdirs, gap, clos),
                       vs_search=compare(bper, Tp, sp, F, fdirs, gap, clos))
        D["rung2"].append([100 * (a - b) / gap for a, b in zip(r2, Tp)])     # > 0: encoder closes more
        D["search"].append([100 * (a - b) / gap for a, b in zip(sp, Tp)])
        log(f"  {lang} seed {s}: closure {rows[s]['closure']:.2f}, vs rung2 {rows[s]['vs_rung2']['diff']:+.2f} "
            f"± {rows[s]['vs_rung2']['se']:.2f}, vs search {rows[s]['vs_search']['diff']:+.2f} "
            f"± {rows[s]['vs_search']['se']:.2f}, reply {rows[s]['reply_target']:.2f} | {S[:70]!r}")
    cell = dict(lang=lang, cell=f"L{LAYER} a{ALPHA}", vector=os.path.basename(C19.vec_path(lang, LAYER)),
                w_norm=float(w.norm()), B=st.mean(bper), B_rung="rung 0" if bper is k0 else "rung 1",
                kl_rung0=st.mean(k0), kl_rung1=st.mean(k1), F=F, floor_dirs=fdirs, gap=gap,
                steered_target_rate=steered_rate,
                rung2=dict(S=r2S, closure=clos(bper, r2), fwd=st.mean(r2), reply_target=reply_rate(r2S)),
                search=dict(S=sS, source=s_src, closure=clos(bper, sp), fwd=st.mean(sp), reply_target=reply_rate(sS),
                            vs_rung2=compare(bper, sp, r2, F, fdirs, gap, clos)),
                seeds=rows, per_prompt_diffs=D,          # [seed][prompt], closure units, comparator - encoder... sign:
                per_prompt_note="entries are 100 * (KL_comparator - KL_encoder) / gap: > 0 means the encoder closes more",
                secs=time.time() - t0)
    C19.jdump(cell, path)
    log(f"  {lang}: B {cell['B']:.2f} ({cell['B_rung']}), F {F:.2f}; rung2 {cell['rung2']['closure']:.2f}, "
        f"search {cell['search']['closure']:.2f} {sS[:60]!r}; steered target rate {steered_rate:.2f}")
    return cell


def pool(cells, langs):
    """Per-prompt paired pooling: each prompt's difference is averaged over the 3 seeds and the given languages
    (all on the same heldout prompts), and the SE is the SD of those per-prompt means / sqrt(n)."""
    out = {"closure": st.mean(st.mean(cells[l]["seeds"][s]["closure"] for s in cells[l]["seeds"]) for l in langs),
           "rung2_closure": st.mean(cells[l]["rung2"]["closure"] for l in langs),
           "search_closure": st.mean(cells[l]["search"]["closure"] for l in langs),
           "reply_target": st.mean(st.mean(cells[l]["seeds"][s]["reply_target"] for s in cells[l]["seeds"])
                                   for l in langs),
           "rung2_reply": st.mean(cells[l]["rung2"]["reply_target"] for l in langs),
           "search_reply": st.mean(cells[l]["search"]["reply_target"] for l in langs),
           "steered_target_rate": st.mean(cells[l]["steered_target_rate"] for l in langs)}
    for k in ("rung2", "search"):
        per_prompt = [st.mean(v) for v in zip(*[col for l in langs for col in cells[l]["per_prompt_diffs"][k]])]
        m = st.mean(per_prompt)
        se = st.stdev(per_prompt) / len(per_prompt) ** 0.5
        out[f"vs_{k}"] = dict(diff=m, se=se, z=m / se if se else float("nan"), n_prompts=len(per_prompt))
    return out


def summarize_all(cells):
    nonko = [l for l in LANGS if l != "korean"]
    per_lang = {l: pool(cells, [l]) for l in LANGS}
    S = dict(post_hoc=True, cell=f"L{LAYER} a{ALPHA}", per_language=per_lang, pooled_all=pool(cells, LANGS),
             pooled_excl_korean=pool(cells, nonko),
             korean_caveat="Phase 11 measured coherence 0.23 at Korean L12 a0.3 "
                           "(runs/phase11_steer_20261204/phase3b_cell_korean.json)")
    flags = [l for l in LANGS if per_lang[l]["vs_search"]["z"] >= FLAG_Z]
    if S["pooled_all"]["vs_search"]["z"] >= FLAG_Z:
        flags.append("pooled")
    S["beats_search_flag"] = flags
    return S


# ---------------------------------------------------------------- main
def load_all():
    import readability as RD
    model, tok = load_model("Qwen/Qwen2.5-3B-Instruct")
    model.eval()
    return model, tok, RD.Gate(), C19.Detector()


def main():
    stage = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if stage == "check":
        c = check_cells()
        C19.jdump(c, os.path.join(OUT, "phase21b_cellcheck.json"))
        for l, d in c.items():
            log(f"{l}: exact match {d['exact_match']} (same unit {d['same_unit']}, cos {d['cos']:.7f}, "
                f"residual norm {d['residual_norm_phase13']} vs {d['residual_norm_p19']:.5f})")
        return
    if stage == "flag":
        S = jload(os.path.join(OUT, "phase21b.json"))
        sys.exit(3 if S["beats_search_flag"] else 0)
    model, tok, gate, det = load_all()
    if stage == "search":
        search(model, tok, gate, sys.argv[2])
    elif stage == "closure":
        cells = {l: closure_cell(model, tok, gate, det, l) for l in LANGS}
        S = summarize_all(cells)
        C19.jdump(S, os.path.join(OUT, "phase21b.json"))
        p = S["pooled_all"]
        log(f"pooled: closure {p['closure']:.2f}; vs rung2 {p['vs_rung2']['diff']:+.2f} ± {p['vs_rung2']['se']:.2f}; "
            f"vs search {p['vs_search']['diff']:+.2f} ± {p['vs_search']['se']:.2f}; reply {p['reply_target']:.2f}; "
            f"flag {S['beats_search_flag']}")
    elif stage == "smoke":                     # one fresh language end to end, tiny sizes, scratch output
        lang = "spanish"
        search(model, tok, gate, lang)
        log(check_cells())
        c = closure_cell(model, tok, gate, det, lang)
        ci = closure_cell(model, tok, gate, det, "italian")
        log(json.dumps(pool({lang: c, "italian": ci}, [lang, "italian"]), indent=1))
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
