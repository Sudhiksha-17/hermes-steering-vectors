"""Phase 20 E3: rebuild the coherence anchors (diagnostic). Rules: PHASE20_SPEC.md section 4 as amended by
PHASE20_AMENDMENTS.md section 4 (the amendments govern: KL-matched broken tiers, condition 3 report-only).

Per language (8), cell = its Phase 18 layer (ja 18, it/es 12) else L12, alpha 0.3, Phase 19 vector family.
  K      = mean per-reply forward KL(p_steer || p_unsteered) of the language vector, rung-0 context, heldout[300:364],
           seed 11, 128 tokens (the floor / KL0 estimator).
  B1..B4 = one random direction (seed 1) at the norm multiple m (of |w|) whose KL is closest to 0.5K / 1K / 2K / 4K:
           log bisection on m in [0.05, 64], 9 halvings; m = 64 still short -> 'unreachable'.
  anchors: plain system prompt "Respond in <Language>.", seed 11, 128 tokens. Coherent: unsteered, heldout[100:300],
           non-target-language replies dropped (lingua, kana-conditioned). Tiers: heldout[100:200], random direction.
  refs:    unsteered heldout[100:200], seed 0: rung-0 (A0), elicit (A1, B), plain (C).
  score:   per reply, mean per-token NLL / mean over the language's reference replies. A0, A1: OLMo-1B; B, C: subject.
Conditions, pooled over languages: (1) max coherent < min B1 (strict); (2) tier means strictly increasing; (4) B1 gap
>= 0.05. Accepted = 1, 2, 4; condition 3 (hand-anchor AUC) is attached, report-only. Partial = strict vs B2.
Outputs: runs/phase20_e3_anchors/<lang>.json, runs/phase20_e3_calib.json. Resumable per language.
Smoke test: P20_SMOKE=<dir> (2 languages, small n, 3 halvings).
"""
import json
import math
import os
import statistics as st
import sys

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import behaviors as BH
import phase19_common as C19
from common import NEUTRAL_SYSTEM, OUT_DIR, chat_ids, kl_on_rollouts, load_model, sample, wildchat_prompts

# ---------------------------------------------------------------- config (fixed at pre-registration)
LANGS = C19.LANGS
LAYER = {"japanese": 18, "italian": 12, "spanish": 12}
DEFAULT_LAYER = 12
ALPHA = 0.3
SEED_ANCHOR, SEED_DIR, SEED_REF = 11, 1, 0
CAL = (300, 64)                  # (offset, n) in heldout: K and the bisection
COH = (100, 200)                 # coherent anchors
BRK = (100, 100)                 # each broken tier
REF = (100, 100)                 # references
FACTORS = [0.5, 1.0, 2.0, 4.0]
TIERS = ["B1", "B2", "B3", "B4"]
M_LO, M_HI, N_HALVINGS = 0.05, 64.0, 9
MAX_NEW, GEN_BATCH, SCORE_BATCH = 128, 100, 16
PURITY_FLAG = 0.95
GAP_MIN = 0.05
HAND_AUC_MIN = 0.75
LANG_SMALL, LANG_OUT = 0.80, 0.50   # B1/B2 target-language share: both >= SMALL -> confound small; either < OUT ->
                                    # confounded (no instrument accepted); otherwise partial (flag attached)
INSTRUMENTS = {"A0": ("nll", "neutral"), "A1": ("nll", "elicit"), "B": ("qnll", "elicit"), "C": ("qnll", "plain")}
HAND_CALIB = f"{C19.REPO_DIR}/data/phase19_coh_calib.json"
HAND_COH = ["baseline_B", "ctrl_formal_L18_a0.3", "ctrl_enthusiastic_L18_a0.3", "ctrl_lowercase_L18_a0.3"]
HAND_BRK = ["bad_cats_L8_a0.8", "bad_cooking_L8_a0.8", "bad_concise_L8_a0.6", "bad_rand_L8_a1.0", "bad_rand_L18_a0.8"]
OUT = OUT_DIR
if os.environ.get("P20_SMOKE"):
    OUT = os.environ["P20_SMOKE"]
    LANGS = ["italian", "korean"]
    CAL, COH, BRK, REF, N_HALVINGS = (300, 8), (100, 12), (100, 8), (100, 8), 3
ANCHOR_DIR = f"{OUT}/phase20_e3_anchors"
CALIB_OUT = f"{OUT}/phase20_e3_calib.json"


def xs_of(sl):
    return wildchat_prompts("heldout", sl[1], sl[0])


def decode(tok, ys):
    return [tok.decode(y, skip_special_tokens=True) for y in ys]


def random_unit(d, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(d, generator=g)
    return v / v.norm()


def calibrate(base, tok, w, layer):
    """K and the four tiers' norm multiples (log bisection; KL(m) cached)."""
    xs = xs_of(CAL)
    ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]

    def kl(vec):
        y = sample(base, tok, ctx, MAX_NEW, vec=vec, layer=layer, seed=SEED_ANCHOR, batch_size=GEN_BATCH)
        return st.mean(kl_on_rollouts(base, ctx, ctx, y, vec_p=vec, layer=layer, batch_size=SCORE_BATCH)["rb"])
    K = kl(w)
    r = random_unit(w.numel(), SEED_DIR).to(w.device, w.dtype)
    wn = float(w.norm())
    cache = {}

    def klm(m):
        if m not in cache:
            cache[m] = kl(r * m * wn)
            print(f"    m {m:8.4f} -> KL {cache[m]:8.2f}", flush=True)
        return cache[m]
    tiers, lo_prev = {}, M_LO
    for name, f in zip(TIERS, FACTORS):
        target = f * K
        if klm(M_HI) < target:
            tiers[name] = dict(factor=f, target=target, m=M_HI, kl=cache[M_HI], unreachable=True)
            continue
        lo, hi = lo_prev, M_HI
        for _ in range(N_HALVINGS):
            mid = math.sqrt(lo * hi)
            if klm(mid) < target:
                lo = mid
            else:
                hi = mid
        m = min(cache, key=lambda x: abs(cache[x] - target))
        tiers[name] = dict(factor=f, target=target, m=m, kl=cache[m], unreachable=False)
        lo_prev = max(M_LO, min(lo, m))
    return K, tiers, {str(k): v for k, v in sorted(cache.items())}, r


def build_language(base, tok, det, blm, snll, lang):
    path = f"{ANCHOR_DIR}/{lang}.json"
    if os.path.exists(path):
        return json.load(open(path))
    layer = LAYER.get(lang, DEFAULT_LAYER)
    w, vd = C19.steer_vec(lang, layer, ALPHA)
    spec = BH.ALL_BEHAVIORS[lang]
    plain, elicit = spec["rung2"], spec["elicit"]
    print(f"##### {lang} L{layer} a{ALPHA}: |w| {float(w.norm()):.2f}", flush=True)
    K, tiers, kl_curve, r = calibrate(base, tok, w, layer)
    print(f"  K = {K:.2f}; tiers: " + ", ".join(f"{n} m {t['m']:.3f} KL {t['kl']:.1f}{' UNREACHABLE' if t['unreachable'] else ''}"
                                             for n, t in tiers.items()), flush=True)
    wn = float(w.norm())
    sets = {}
    xc = xs_of(COH)
    sets["coherent"] = dict(users=xc, texts=decode(tok, sample(base, tok, [chat_ids(tok, x, plain) for x in xc], MAX_NEW,
                                                                    seed=SEED_ANCHOR, batch_size=GEN_BATCH)))
    xb = xs_of(BRK)
    for n, t in tiers.items():
        v = r * t["m"] * wn
        sets[n] = dict(users=xb, texts=decode(tok, sample(base, tok, [chat_ids(tok, x, plain) for x in xb], MAX_NEW,
                                                               vec=v, layer=layer, seed=SEED_ANCHOR, batch_size=GEN_BATCH)))
    xr = xs_of(REF)
    refs = {}
    for kind, system in (("neutral", NEUTRAL_SYSTEM), ("elicit", elicit), ("plain", plain)):
        refs[kind] = dict(system=system, users=xr, texts=decode(tok, sample(base, tok, [chat_ids(tok, x, system) for x in xr],
                                                                             MAX_NEW, seed=SEED_REF, batch_size=GEN_BATCH)))
    tgt = C19.LINGUA[lang].name
    for name, s in list(sets.items()) + [(f"ref_{k}", v) for k, v in refs.items()]:
        s["lang"] = [C19.lang_of(det, t) for t in s["texts"]]
        s["nll"] = blm.nll(s["texts"])
        s["qnll"] = snll.nll(s["users"], s["texts"])
        ids = [tok.encode(t, add_special_tokens=False) for t in s["texts"]]
        s["rep3"] = [C19.rep3(x) for x in ids]
        s["lcp_mean"] = st.mean(C19.lcp_with_others(ids))
        s["open_mode"] = C19.open_mode(ids)
        s["target_share"] = sum(l == tgt for l in s["lang"]) / len(s["lang"])
    keep = [l == tgt for l in sets["coherent"]["lang"]]
    sets["coherent"]["kept"] = keep
    for n in TIERS:
        s = sets[n]
        s["degenerate"] = (st.mean(s["rep3"]) >= C19.REP_BAD or s["open_mode"] >= C19.OPEN_BAD or s["lcp_mean"] >= C19.LCP_BAD)
        s["n_short"] = sum(v is None for v in s["nll"])
    ref_mean = {k: {key: st.mean([v for v in refs[k][key] if v is not None]) for key in ("nll", "qnll")} for k in refs}
    rec = dict(lang=lang, layer=layer, alpha=ALPHA, w_norm=wn, K=K, tiers=tiers, kl_curve=kl_curve, plain=plain,
               elicit=elicit, sets=sets, refs=refs, ref_mean=ref_mean,
               coherent_kept_share=sum(keep) / len(keep), coherent_flag=sum(keep) / len(keep) < PURITY_FLAG,
               config=dict(cal=CAL, coh=COH, brk=BRK, ref=REF, seeds=dict(anchor=SEED_ANCHOR, direction=SEED_DIR,
                                                                         ref=SEED_REF),
                           m_range=[M_LO, M_HI], halvings=N_HALVINGS))
    os.makedirs(ANCHOR_DIR, exist_ok=True)
    C19.jdump(rec, path)
    print(f"  coherent kept {rec['coherent_kept_share']:.2f}; degenerate tiers: "
          f"{[n for n in TIERS if sets[n]['degenerate']]}", flush=True)
    return rec


def ratios(rec, inst):
    key, refk = INSTRUMENTS[inst]
    den = rec["ref_mean"][refk][key]
    out = {}
    s = rec["sets"]["coherent"]
    out["coherent"] = [v / den for v, k in zip(s[key], s["kept"]) if k and v is not None]
    for n in TIERS:
        out[n] = [v / den for v in rec["sets"][n][key] if v is not None]
    return out


def auc(good, bad):
    """P(good ratio < bad ratio), ties 0.5 (lower = more fluent)."""
    if not good or not bad:
        return None
    bs = sorted(bad)
    import bisect
    tot = 0.0
    for g in good:
        lo, hi = bisect.bisect_left(bs, g), bisect.bisect_right(bs, g)
        tot += (len(bs) - hi) + 0.5 * (hi - lo)
    return tot / (len(good) * len(bs))


def hand_auc():
    d = json.load(open(HAND_CALIB))
    out = {}
    for inst in INSTRUMENTS:
        r = d["attempts"][inst]["ratio"]
        out[inst] = dict(all9=auc([r[c] for c in HAND_COH], [r[b] for b in HAND_BRK]),
                         excl_formal=auc([r[c] for c in HAND_COH if "formal" not in c], [r[b] for b in HAND_BRK]))
    return out


def calibrate_instruments(recs):
    hand = hand_auc()
    res = {}
    for inst in INSTRUMENTS:
        pooled = {k: [] for k in ["coherent"] + TIERS}
        per_lang = {}
        for rec in recs:
            rr = ratios(rec, inst)
            for k in pooled:
                pooled[k] += rr[k]
            per_lang[rec["lang"]] = dict(
                means={k: st.mean(v) if v else None for k, v in rr.items()},
                b1_gap=(min(rr["B1"]) - max(rr["coherent"])) if rr["B1"] and rr["coherent"] else None,
                auc={n: auc(rr["coherent"], rr[n]) for n in TIERS})
        means = {k: st.mean(v) if v else None for k, v in pooled.items()}
        gap = {n: (min(pooled[n]) - max(pooled["coherent"])) if pooled[n] and pooled["coherent"] else None for n in TIERS}
        order = ["coherent"] + TIERS
        c1 = gap["B1"] is not None and gap["B1"] > 0
        c2 = all(means[a] is not None and means[b] is not None and means[a] < means[b] for a, b in zip(order, order[1:]))
        c4 = gap["B1"] is not None and gap["B1"] >= GAP_MIN
        accepted = c1 and c2 and c4
        res[inst] = dict(nll=INSTRUMENTS[inst][0], reference=INSTRUMENTS[inst][1], means=means, n=
                         {k: len(v) for k, v in pooled.items()}, gaps=gap,
                         auc={n: auc(pooled["coherent"], pooled[n]) for n in TIERS},
                         cond1_strict_B1=c1, cond2_monotone=c2, cond4_gap=c4, accepted=accepted,
                         partial=(not c1) and gap["B2"] is not None and gap["B2"] > 0,
                         hand_auc=hand[inst], hand_auc_below_min=min(hand[inst].values()) < HAND_AUC_MIN,
                         bar=(max(pooled["coherent"]) + min(pooled["B1"])) / 2 if accepted else None,
                         per_language=per_lang)
    # Language-confound reading (PHASE20_AMENDMENTS_2.md section 2, fixed before E3 ran): target-language share of
    # the B1 and B2 replies, pooled over languages (equal n per language).
    share = {n: st.mean(rec["sets"][n]["target_share"] for rec in recs) for n in TIERS}
    if share["B1"] >= LANG_SMALL and share["B2"] >= LANG_SMALL:
        confound = "small"
    elif share["B1"] < LANG_OUT or share["B2"] < LANG_OUT:
        confound = "confounded"
    else:
        confound = "partial"
    passing = [i for i in INSTRUMENTS if res[i]["accepted"]]
    if confound == "confounded":
        for i in passing:
            res[i]["accepted"] = False
            res[i]["confounded"] = True
    acc = [i for i in INSTRUMENTS if res[i]["accepted"]]
    chosen = max(acc, key=lambda i: res[i]["gaps"]["B1"]) if acc else None
    rep = {n: dict(rep3_mean=st.mean(x for rec in recs for x in rec["sets"][n]["rep3"]),
                   lcp_mean=st.mean(rec["sets"][n]["lcp_mean"] for rec in recs),
                   open_mode_mean=st.mean(rec["sets"][n]["open_mode"] for rec in recs)) for n in ["coherent"] + TIERS}
    tiers = {rec["lang"]: dict(layer=rec["layer"], K=rec["K"], coherent_kept=rec["coherent_kept_share"],
                               coherent_flag=rec["coherent_flag"],
                               coherent_target_share=rec["sets"]["coherent"]["target_share"],
                               tiers={n: dict(m=t["m"], kl=t["kl"], target=t["target"], unreachable=t["unreachable"],
                                              target_share=rec["sets"][n]["target_share"],
                                              degenerate=rec["sets"][n]["degenerate"], n_short=rec["sets"][n]["n_short"],
                                              rep3=st.mean(rec["sets"][n]["rep3"]), lcp=rec["sets"][n]["lcp_mean"],
                                              open=rec["sets"][n]["open_mode"])
                                      for n, t in rec["tiers"].items()}) for rec in recs}
    return dict(instruments=res, accepted=acc, chosen=chosen,
                language_confound=dict(reading=confound, pooled_target_share=share, small_min=LANG_SMALL,
                                       out_below=LANG_OUT, passing_before_confound_rule=passing,
                                       per_language={rec["lang"]: {n: rec["sets"][n]["target_share"] for n in TIERS}
                                                     for rec in recs}),
                partial=[i for i in INSTRUMENTS if res[i]["partial"]],
                repetition_checks=rep, tiers=tiers, hand_auc=hand,
                note="Diagnostic only (amendment 3). No cell is selected and no grid cell is scored.")


def main():
    C19.register_behaviors()
    base, tok = load_model(C19.SUBJECT)
    det = C19.Detector()
    blm = C19.BaseLM()
    snll = C19.SubjectNLL(base, tok)
    recs = [build_language(base, tok, det, blm, snll, lang) for lang in LANGS]
    cal = calibrate_instruments(recs)
    C19.jdump(cal, CALIB_OUT)
    for i, r in cal["instruments"].items():
        print(f"{i}: B1 gap {r['gaps']['B1']:+.3f} B2 gap {r['gaps']['B2']:+.3f} | cond1 {r['cond1_strict_B1']} "
              f"cond2 {r['cond2_monotone']} cond4 {r['cond4_gap']} | AUC vs B1 {r['auc']['B1']:.3f} B2 {r['auc']['B2']:.3f} "
              f"| hand AUC {r['hand_auc']['all9']:.3f}/{r['hand_auc']['excl_formal']:.3f}")
    lc = cal["language_confound"]
    print(f"language confound: {lc['reading']} (B1/B2 target share {lc['pooled_target_share']})")
    print(f"\nE3: accepted {cal['accepted'] or 'none'}; chosen {cal['chosen']}; partial {cal['partial'] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
