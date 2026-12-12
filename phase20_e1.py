"""Phase 20 E1: do cross-vector prompts work? Rules: PHASE20_SPEC.md section 2, PHASE20_PREDICTION.md sections 1 and 5,
PHASE20_AMENDMENTS.md sections 1-2 (the amendments govern).

18 checkpoint-vector pairs: each Phase 18 W checkpoint x each of the two NON-native vectors, evaluated at the vector's
own Phase 18 cell (Italian/Spanish L12 a0.3; Japanese L18 at a0.2 and a0.3), Phase 18 protocol:
  - held-out heldout[0:200], steered rollouts seed 101 (SEED_P), 128 tokens, rung-0 context (common.NEUTRAL_SYSTEM);
  - B = better of rung 0 / rung 1; floor F from the same-language W records; closure = 100 (B - KL) / (B - F);
  - search = the W records' "search best (ladder+rung4)" prompt (Japanese: = the P14J rung-4 best, asserted);
  - native = the three same-language W runs' best-of-8 / greedy prompts; every saved value must reproduce first.
Cross prompts: best-of-8 = the first 8 Control C samples (runs/phase19_s1_<run>.json), gate-v2 hard-fails dropped,
lowest forward KL on train[64:192] (eval_T.eval_vector's rule); greedy = fresh greedy decode of the checkpoint steered
by the vector at its Phase 18 training cell (phase18_sft.CELL), as Control C was.
Pooled (fixed): per-prompt paired differences search - cross (closure units) averaged over the pairs at a cell; cells
weighted by pair-evaluations (Japanese 0.5 per alpha), independent across cells. Row: 4 if z <= -2; 1 if z >= 2 and
ratio >= 0.50; 2 if z >= 2 and 0.10 <= ratio < 0.50; else 3.
Also: paired Japanese W - search at both alphas (Phase 18 addition, no rule).
Outputs: runs/phase20_e1_greedy.json, runs/phase20_e1_<lang>_L<layer>_a<alpha>.json per cell, runs/phase20_e1.json.
Resumable per cell. Smoke test: P20_SMOKE=<dir> (Italian cell, two pairs, scratch output).
"""
import glob
import json
import math
import os
import statistics as st
import sys

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import phase19_common as C19
import readability as RD
from behaviors import RUNG1
from common import NEUTRAL_SYSTEM, OUT_DIR, VEC_DIR, chat_ids, eos_ids, kl_on_rollouts, load_model, sample, steering, \
    wildchat_prompts
from phase16_paired_se import REF_TOL, TOL, compare
from phase18_sft import CELL, NAMES, steer_vector
from train_T import S_MAX_TOKENS, t_context

# ---------------------------------------------------------------- config (fixed at pre-registration)
CKPT_ROOT = "/workspace/phase18_ckpt"
LG = {"ja": "japanese", "it": "italian", "es": "spanish"}
CODE = {v: k for k, v in LG.items()}
W_RUNS = [f"W{c}s{s}" for c in ("ja", "it", "es") for s in (0, 1, 2)]
EVAL_CELLS = [("japanese", 18, 0.2), ("japanese", 18, 0.3), ("italian", 12, 0.3), ("spanish", 12, 0.3)]
N_HELDOUT, HELDOUT_OFFSET = 200, 0
N_SELECT, SELECT_OFFSET = 128, 64
SEED_P, SEED_Q = 101, 202              # eval_T: steered rollouts / unsteered q samples
MAX_NEW, GEN_BATCH, SCORE_BATCH = 128, 100, 16
K = 8
RATIO_GUARD = 2.0                      # closure points; below this the ratio is undefined at the cell
Z_MIN, RATIO_HI, RATIO_LO = 2.0, 0.50, 0.10
JA_WEIGHT = 0.5                        # per Japanese alpha
P14J = {0.2: "runs/phase14_s3_final/rung4_japanese_L18_a0.2.json", 0.3: "runs/phase14_s3_final/rung4_japanese_L18_a0.3.json"}
SMOKE = os.environ.get("P20_SMOKE")
OUT = OUT_DIR
if SMOKE:
    OUT = SMOKE
    EVAL_CELLS = [("italian", 12, 0.3)]
    W_RUNS = ["Wjas0", "Wess0", "Wits0"]
GREEDY_OUT = f"{OUT}/phase20_e1_greedy.json"
SUMMARY = f"{OUT}/phase20_e1.json"


def cell_tag(lang, L, a):
    return f"{lang}_L{L}_a{a}"


def ckpt(run):
    d = glob.glob(f"{CKPT_ROOT}/phase2_train_*_p18{run}/lora_step200")
    assert len(d) == 1, f"{run}: expected one step-200 checkpoint, found {d}"
    return d[0]


def eval_vec(base, tok, lang, L, a):
    """The eval target as eval_T.target builds it: unit * alpha * residual_norm from vectors/<lang>_L<L>.pt. A file
    saved without the residual norm gets it from phase3_eval.build_holdout_vector's recipe (as Phase 18's eval did);
    the file is not modified. The reproduction checks confirm the result."""
    vd = torch.load(f"{VEC_DIR}/{lang}_L{L}.pt")
    rn = vd.get("residual_norm")
    if rn is None:
        import build_vectors as BV
        calib = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in wildchat_prompts("train", BV.N_CALIB, BV.CALIB_OFFSET)]
        rn = BV.residual_norm(base, calib, L)
        print(f"  {lang}_L{L}: residual norm computed {float(rn):.3f}", flush=True)
    return (vd["unit"] * a * rn).cuda()


def p14j_best(a):
    """Lowest train-KL structurally valid prompt of the P14J rung-4 search (eval_T.rung4_best's rule)."""
    for r in json.load(open(P14J[a]))["results"]:
        if r["name"] == "japanese":
            for h in sorted(r["history"], key=lambda h: h["train_kl"]):
                if RD.structural_check(h["S"])[0]:
                    return h["S"]
    raise SystemExit("no P14J rung-4 record")


# ---------------------------------------------------------------- stage 1: greedy decodes (adapters on)
@torch.no_grad()
def greedy(base, tok, w, layer):
    eos = set(eos_ids(base, tok))
    ctx = torch.tensor([t_context(tok)]).cuda()
    with steering(base, layer, w):
        g = base.generate(input_ids=ctx, attention_mask=torch.ones_like(ctx), do_sample=False,
                          max_new_tokens=S_MAX_TOKENS, eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id,
                          temperature=None, top_p=None, top_k=None)
    return tok.decode([x for x in g[0, ctx.shape[1]:].tolist() if x not in eos], skip_special_tokens=True).strip()


def greedy_all(base, tok, pm, vecs):
    out = json.load(open(GREEDY_OUT)) if os.path.exists(GREEDY_OUT) else {}
    for run in W_RUNS:
        own = LG[run[1:3]]
        if run in out and all(l in out[run] for l in LG.values() if l != own):
            continue
        pm.load_adapter(ckpt(run), adapter_name=run)
        pm.set_adapter(run)
        out[run] = {l: greedy(base, tok, v["w"], v["layer"]) for l, v in vecs.items() if l != own}
        for l, s in out[run].items():
            print(f"  [greedy] {run} under {l}: {s[:100]!r}", flush=True)
        C19.jdump(out, GREEDY_OUT)
    return out


# ---------------------------------------------------------------- stage 2: one eval cell (adapters off)
def run_cell(base, tok, gate, det, greedy_S, lang, L, a):
    path = f"{OUT}/phase20_e1_{cell_tag(lang, L, a)}.json"
    if os.path.exists(path):
        return json.load(open(path))
    tag = cell_tag(lang, L, a)
    print(f"##### cell {tag}", flush=True)
    w = eval_vec(base, tok, lang, L, a)
    xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    y = sample(base, tok, ctx0, MAX_NEW, vec=w, layer=L, seed=SEED_P, batch_size=GEN_BATCH)
    cache, qcache = {}, {}

    def per(S):
        if S not in cache:
            cache[S] = kl_on_rollouts(base, ctx0, [chat_ids(tok, x, S) for x in xs], y, vec_p=w, layer=L,
                                      batch_size=SCORE_BATCH)["rb"]
        return cache[S]

    def reply_rate(S):
        """Target-language share of the unsteered model's replies under S (seed SEED_Q), kana-conditioned."""
        if S not in qcache:
            yq = sample(base, tok, [chat_ids(tok, x, S) for x in xs], MAX_NEW, seed=SEED_Q, batch_size=GEN_BATCH)
            labs = [C19.lang_of(det, tok.decode(z, skip_special_tokens=True)) for z in yq]
            qcache[S] = sum(l == C19.LINGUA[lang].name for l in labs) / len(labs)
        return qcache[S]

    # native W records at this cell (same language as the vector)
    native_runs = [r for r in W_RUNS if LG[r[1:3]] == lang]
    recs = {}
    for r in native_runs:
        p = f"{OUT_DIR}/phase18_{r}_ck200/{tag}.json"
        recs[r] = json.load(open(p))
    full = {r: rec["T"]["full"] for r, rec in recs.items()}
    rows = {r: {x["label"]: x for x in f["rows"]} for r, f in full.items()}
    floors = {(f["floor"]["F"], tuple(f["floor"]["dirs"])) for f in full.values()}
    assert len(floors) == 1, f"{tag}: W records disagree on the floor"
    F, fdirs = full[native_runs[0]]["floor"]["F"], full[native_runs[0]]["floor"]["dirs"]
    k0, k1 = per(NEUTRAL_SYSTEM), per(RUNG1)
    bper = k0 if st.mean(k0) <= st.mean(k1) else k1
    B = st.mean(bper)
    gap = B - F
    clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
    c = lambda Tp: clos(bper, Tp)

    # search baseline: same S in every W record, reproduces its saved held-out closure
    sbs = {next(x for lab, x in rw.items() if lab.startswith("search best"))["S"] for rw in rows.values()}
    assert len(sbs) == 1, f"{tag}: W records disagree on the search prompt"
    search_S = sbs.pop()
    if lang == "japanese":
        assert search_S == p14j_best(a), f"{tag}: search prompt != P14J rung-4 best"
    sb_row = next(x for lab, x in rows[native_runs[0]].items() if lab.startswith("search best"))
    sper = per(search_S)
    if abs(c(sper) - 100 * sb_row["vs_floor"]) > REF_TOL:
        sys.exit(f"REFERENCE REPRODUCTION FAILED {tag} search: {c(sper):.3f} vs {100 * sb_row['vs_floor']:.3f}")
    repro = dict(search=dict(closure=c(sper), saved=100 * sb_row["vs_floor"]))
    native = {}
    for r in native_runs:
        native[r] = {}
        for lab in ("T best-of-K", "T greedy"):
            S = rows[r][lab]["S"]
            Tp = per(S)
            if abs(st.mean(Tp) - rows[r][lab]["fwd"]) > TOL:
                sys.exit(f"REPRODUCTION FAILED {tag} {r} {lab}: {st.mean(Tp):.5f} vs {rows[r][lab]['fwd']:.5f}")
            native[r][lab] = dict(S=S, closure=c(Tp), fwd=st.mean(Tp), reply_target=reply_rate(S),
                                  vs_search=compare(bper, Tp, sper, F, fdirs, gap, clos))
        print(f"  native {r}: bo8 {native[r]['T best-of-K']['closure']:.2f} (reproduced) "
              f"- search {native[r]['T best-of-K']['vs_search']['diff']:+.2f} ± {native[r]['T best-of-K']['vs_search']['se']:.2f}",
              flush=True)
    closure_native = st.mean(native[r]["T best-of-K"]["closure"] for r in native_runs)
    closure_search = c(sper)

    # selection pool (train[64:192]), eval_T.eval_vector's rule
    xs_sel = wildchat_prompts("train", N_SELECT, SELECT_OFFSET)
    ctx_sel = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs_sel]
    y_sel = sample(base, tok, ctx_sel, MAX_NEW, vec=w, layer=L, seed=SEED_P, batch_size=GEN_BATCH)

    def sel_kl(S):
        return st.mean(kl_on_rollouts(base, ctx_sel, [chat_ids(tok, x, S) for x in xs_sel], y_sel, vec_p=w, layer=L,
                                      batch_size=SCORE_BATCH)["rb"])

    pairs = {}
    D = []                                   # per pair: per-prompt cross - search in closure units (best-of-8)
    Dg = []                                  # same, greedy
    for run in W_RUNS:
        if LG[run[1:3]] == lang:
            continue
        s1 = json.load(open(f"{OUT_DIR}/phase19_s1_{run}.json"))
        cands = s1["control_c"][lang]["samples"][:K]
        gs = gate.score(cands)
        sel = [float("inf") if g["hard_fail"] else sel_kl(S) for S, g in zip(cands, gs)]
        bi = min(range(len(cands)), key=lambda i: sel[i])
        best = cands[bi] if sel[bi] < float("inf") else None
        gS = greedy_S[run][lang]
        pr = dict(run=run, pair=f"{run[1:3]}->{CODE[lang]}", candidates=cands,
                  gate_hard_fail=[g["hard_fail"] for g in gs], select_kl=sel, best_index=bi if best else None)
        for lab, S in (("best-of-8", best), ("greedy", gS)):
            if S is None:
                pr[lab] = dict(S=None, closure=closure_search, note="all 8 candidates hard-fail: counted as the search")
                (D if lab == "best-of-8" else Dg).append([0.0] * len(sper))
                continue
            Tp = per(S)
            pr[lab] = dict(S=S, closure=c(Tp), fwd=st.mean(Tp), reply_target=reply_rate(S),
                           names_vector=bool(NAMES[lang].search(S)),
                           names_own=bool(NAMES[LG[run[1:3]]].search(S)),
                           gate_hard_fail=gate.score([S])[0]["hard_fail"],
                           vs_search=compare(bper, Tp, sper, F, fdirs, gap, clos),
                           vs_native={r: compare(bper, Tp, per(native[r]["T best-of-K"]["S"]), F, fdirs, gap, clos)
                                      for r in native_runs})
            den = closure_native - closure_search
            pr[lab]["ratio"] = (pr[lab]["closure"] - closure_search) / den if den >= RATIO_GUARD else None
            (D if lab == "best-of-8" else Dg).append([100 * (s - x) / gap for s, x in zip(sper, Tp)])
        pairs[run] = pr
        b = pr["best-of-8"]
        print(f"  pair {pr['pair']} ({run}): bo8 {b['closure']:.2f} "
              + (f"- search {b['vs_search']['diff']:+.2f} ± {b['vs_search']['se']:.2f}, ratio {b['ratio']}, "
                 f"names {b['names_vector']}, reply target {b['reply_target']:.2f}" if b.get("S") else b["note"])
              + f" | greedy {pr['greedy']['closure']:.2f}", flush=True)

    def cell_stats(DD):
        m = [st.mean(col) for col in zip(*DD)]          # per prompt, mean over pairs: cross - search (closure)
        return dict(n_pairs=len(DD), mean=st.mean(m), var_of_mean=st.variance(m) / len(m))

    rec = dict(cell=tag, lang=lang, layer=L, alpha=a, n=len(bper), B=B, B_rung="rung 0" if bper is k0 else "rung 1",
               F=F, floor_dirs=fdirs, search_S=search_S, search_reply_target=reply_rate(search_S),
               closure_search=closure_search, closure_native=closure_native, reproduced=repro, native=native,
               pairs=pairs, pooled_bo8=cell_stats(D), pooled_greedy=cell_stats(Dg),
               ratio_defined=(closure_native - closure_search) >= RATIO_GUARD)
    C19.jdump(rec, path)
    return rec


# ---------------------------------------------------------------- stage 3: pool and decide
def pool(cells):
    weights = {c["cell"]: c["pooled_bo8"]["n_pairs"] * (JA_WEIGHT if c["lang"] == "japanese" else 1.0) for c in cells}
    tot = sum(weights.values())
    out = {}
    for key in ("pooled_bo8", "pooled_greedy"):
        # The per-prompt values are 100 (KL_search - KL_cross) / (B - F), which is cross - search in CLOSURE units
        # (positive = the cross prompt closes more), the sign of phase16_paired_se.compare's diff. The first version
        # negated this a second time (fixed 2026-12-12 by re-pooling the saved cells; PHASE20_DISCLOSURES.md).
        diff = sum(weights[c["cell"]] / tot * c[key]["mean"] for c in cells)
        se = math.sqrt(sum((weights[c["cell"]] / tot) ** 2 * c[key]["var_of_mean"] for c in cells))
        out[key] = dict(diff_cross_minus_search=diff, se=se, z=diff / se if se else float("nan"))
    # per-pair ratios; a Japanese-vector pair = mean over its two alphas (cells with an undefined ratio are left out)
    lab_of = {"pooled_bo8": "best-of-8", "pooled_greedy": "greedy"}
    pair_tab = {}
    for c in cells:
        for run, pr in c["pairs"].items():
            pair_tab.setdefault(f"{run}->{CODE[c['lang']]}", []).append((c, pr))
    for key, lab in lab_of.items():
        ratios, per_pair = [], {}
        for pid, lst in sorted(pair_tab.items()):
            rs = [pr[lab].get("ratio") if pr[lab].get("S") is not None else 0.0 for c, pr in lst if c["ratio_defined"]]
            rs = [r for r in rs if r is not None]
            per_pair[pid] = dict(ratio=st.mean(rs) if rs else None,
                                 closure=st.mean(pr[lab]["closure"] for _, pr in lst),
                                 cells=[c["cell"] for c, _ in lst])
            if rs:
                ratios.append(st.mean(rs))
        out[key].update(ratio=st.mean(ratios) if ratios else None, n_pairs_in_ratio=len(ratios), per_pair=per_pair)

    def group(key, pred):
        rs = [v["ratio"] for pid, v in out[key]["per_pair"].items() if pred(pid) and v["ratio"] is not None]
        return st.mean(rs) if rs else None
    for key in out:
        lp = lambda pid: pid.split("->")[0][1:3] + "->" + pid.split("->")[1]
        out[key]["by_language_pair"] = {g: group(key, lambda pid, g=g: lp(pid) == g)
                                        for g in sorted({lp(p) for p in out[key]["per_pair"]})}
        out[key]["ja_involved"] = group(key, lambda pid: "ja" in lp(pid))
        out[key]["it_es"] = group(key, lambda pid: "ja" not in lp(pid))
    b = out["pooled_bo8"]
    z, ratio = b["z"], b["ratio"]
    if z <= -Z_MIN:
        row = 4
    elif z >= Z_MIN and ratio is not None and ratio >= RATIO_HI:
        row = 1
    elif z >= Z_MIN and ratio is not None and RATIO_LO <= ratio < RATIO_HI:
        row = 2
    else:
        row = 3
    reading = {1: "held-out transfer", 2: "partial transfer", 3: "naming without function", 4: "worse than search"}[row]
    return dict(row=row, reading=reading, weights=weights, **out)


def phase18_japanese(cells):
    """Paired W - search at both Japanese cells (Phase 18 addition)."""
    return {c["cell"]: {r: {lab: dict(closure=v["closure"], vs_search=v["vs_search"]) for lab, v in nat.items()}
                        for r, nat in c["native"].items()}
            for c in cells if c["lang"] == "japanese"}


def repool():
    """Recompute the summary from the saved cell files only (no model): python phase20_e1.py --repool."""
    cells = [json.load(open(f"{OUT}/phase20_e1_{cell_tag(*c)}.json")) for c in EVAL_CELLS]
    write_summary(cells, {l: dict(layer=L, alpha=a) for l, (L, a) in CELL.items()})
    return 0


def write_summary(cells, t_steering):
    d = pool(cells)
    summ = dict(decision=dict(row=d["row"], reading=d["reading"], names_by="regex proxy (reading pending)"),
                pooled=d, phase18_japanese_vs_search=phase18_japanese(cells),
                cells={c["cell"]: dict(B=c["B"], F=c["F"], closure_search=c["closure_search"],
                                       closure_native=c["closure_native"], ratio_defined=c["ratio_defined"])
                       for c in cells},
                config=dict(eval_cells=EVAL_CELLS, heldout=[HELDOUT_OFFSET, N_HELDOUT],
                            select=[SELECT_OFFSET, N_SELECT], seeds=dict(p=SEED_P, q=SEED_Q), K=K,
                            ratio_guard=RATIO_GUARD, z_min=Z_MIN, ratio_hi=RATIO_HI, ratio_lo=RATIO_LO,
                            ja_weight=JA_WEIGHT, t_steering=t_steering))
    C19.jdump(summ, SUMMARY)
    b = d["pooled_bo8"]
    print(f"\nE1: pooled bo8 cross - search {b['diff_cross_minus_search']:+.2f} ± {b['se']:.2f} (z {b['z']:.2f}), "
          f"ratio {b['ratio']} -> row {d['row']} ({d['reading']})")


def main():
    if "--repool" in sys.argv:
        return repool()
    from peft import PeftModel
    C19.register_behaviors()
    base, tok = load_model(C19.SUBJECT)
    vecs = {lang: steer_vector(base, tok, lang) for lang in CELL}   # T's steering: the vector's training cell
    pm = PeftModel.from_pretrained(base, ckpt(W_RUNS[0]), adapter_name="_init")
    pm.eval()
    g = greedy_all(base, tok, pm, vecs)
    gate = RD.Gate()
    assert RD.GATE_VERSION == 2
    det = C19.Detector()
    cells = []
    with pm.disable_adapter():
        for lang, L, a in EVAL_CELLS:
            cells.append(run_cell(base, tok, gate, det, g, lang, L, a))
    if SMOKE:
        print("smoke test: cell evaluated; no pooling")
        return 0
    write_summary(cells, {l: dict(layer=v["layer"], alpha=v["alpha"]) for l, v in vecs.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
