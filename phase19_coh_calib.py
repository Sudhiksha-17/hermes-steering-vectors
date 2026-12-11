"""Phase 19 pre-screen: calibrate the coherence instrument on fixed, hand-labelled anchors BEFORE any grid cell is
scored (PHASE19_PRESCREEN_PREDICTION.md section 3; user amendments 1-3 of 2026-12-11).

Anchors: the Phase 4 rescreen calibration sets (runs/phase4_rescreen_calib/calib.json; pool prompts train[192:448];
hand-labelled in Phase 4). COHERENT = unsteered baseline (replies 128-255; replies 0-127 are its own reference),
formal, enthusiastic, lowercase controls. BROKEN = cats, cooking, concise, random L8, random L18 anchors.

Score per anchor: r = (cell NLL) / (reference NLL), lower = more fluent. Acceptance (amendment 1) is SEPARATION:
max r over coherent < min r over broken, strictly. Then the bar r* = midpoint of the gap, and the NLL component is
mapped so r* scores exactly COH_MIN (phase19_common.r_bad_for). Fewer than 15 anchors per class -> provisional.

Attempts, in the order fixed by the user, all disclosed:
  A0  OLMo-1B NLL, unprompted reference                 (spec 3.3 as written; failed the original bar test)
  A1  OLMo-1B NLL, behavior-prompted reference          (failed the original bar test)
  B   subject (Qwen) NLL, behavior-prompted reference   (amendment: "test Qwen NLL")
  C   subject (Qwen) NLL, plain-language reference      (amendment 2: "Respond in English." for these anchors)
A0/A1 are re-scored under the separation rule for the record only; the first of B, C that separates is the instrument.
If neither separates: accepted = False and S2 selects no cells (amendment 3 fallback).
"""
import json
import os
import sys

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch
from transformers import AutoTokenizer

import phase19_common as C

SRC = f"{C.REPO_DIR}/runs/phase4_rescreen_calib/calib.json"
COHERENT = ["baseline_B", "ctrl_formal_L18_a0.3", "ctrl_enthusiastic_L18_a0.3", "ctrl_lowercase_L18_a0.3"]
BROKEN = ["bad_cats_L8_a0.8", "bad_cooking_L8_a0.8", "bad_concise_L8_a0.6", "bad_rand_L8_a1.0", "bad_rand_L18_a0.8"]
BASELINE_SPLIT = 128
PROVISIONAL_BELOW = 15
REFS = f"{C.OUT_DIR}/phase19_coh_calib_refs.json"
POOL_OFFSET, N_POOL, SEED_P = 192, 256, 101         # the Phase 4 calibration pool (rescreen_p4 config)
PLAIN = "Respond in English."                       # amendment 2's plain-language prompt, for English anchors
BEHAVIOR_OF = {"bad_cats_L8_a0.8": "cats", "bad_cooking_L8_a0.8": "cooking", "bad_concise_L8_a0.6": "concise",
               "ctrl_formal_L18_a0.3": "formal", "ctrl_enthusiastic_L18_a0.3": "enthusiastic",
               "ctrl_lowercase_L18_a0.3": "lowercase"}
ATTEMPTS = [("A0", "nll", "unprompted"), ("A1", "nll", "behavior"), ("B", "qnll", "behavior"), ("C", "qnll", "plain")]
CANDIDATES = ["B", "C"]


def texts_of(entry):
    return [x if isinstance(x, str) else "" for x in entry["samples"]]


def gen_refs(model, tok, xs):
    """Cached: unsteered replies under each behavior's elicit prompt and under PLAIN, pool prompts, seed 101."""
    out = json.load(open(REFS)) if os.path.exists(REFS) else {}
    import behaviors as B
    from common import chat_ids, sample
    for b, system in [(b, B.ALL_BEHAVIORS[b]["elicit"]) for b in sorted(set(BEHAVIOR_OF.values()))] + [("plain", PLAIN)]:
        if b in out:
            continue
        ys = sample(model, tok, [chat_ids(tok, x, system) for x in xs], 128, seed=SEED_P, batch_size=128)
        out[b] = [tok.decode(y, skip_special_tokens=True) for y in ys]
        print(f"  reference {b}: {len(out[b])} replies", flush=True)
        C.jdump(out, REFS)
    return out


def separation(r):
    hi = max(r[k] for k in COHERENT)
    lo = min(r[k] for k in BROKEN)
    return dict(max_coherent=hi, min_broken=lo, gap=lo - hi, separates=lo > hi, bar=(hi + lo) / 2 if lo > hi else None)


def main():
    from common import load_model, wildchat_prompts
    full = json.load(open(SRC))["full"]
    xs = wildchat_prompts("train", N_POOL, POOL_OFFSET)
    model, tok = load_model(C.SUBJECT)
    ref_texts = gen_refs(model, tok, xs)
    snll = C.SubjectNLL(model, tok)
    blm = C.BaseLM()
    base = texts_of(full["baseline"])
    M = lambda texts, users: C.raw_measures(texts, tok, blm, snll, users)
    ref0 = M(base[:BASELINE_SPLIT], xs[:BASELINE_SPLIT])
    raw = {"baseline_B": M(base[BASELINE_SPLIT:], xs[BASELINE_SPLIT:])}
    for k in COHERENT[1:] + BROKEN:
        raw[k] = M(texts_of(full[k]), xs)
    refm = {b: M(t, xs) for b, t in ref_texts.items()}

    def ref_for(k, kind):
        if k == "baseline_B" or kind == "unprompted":
            return ref0
        if kind == "plain":
            return refm["plain"]
        return refm[BEHAVIOR_OF[k]] if k in BEHAVIOR_OF else ref0    # random anchors: no behavior

    attempts = {}
    for name, key, kind in ATTEMPTS:
        r = {k: raw[k][key] / ref_for(k, kind)[key] for k in raw}
        sep = separation(r)
        rec = dict(nll=key, reference=kind, ratio=r, **sep)
        if sep["separates"] and sep["bar"] > 1.0:
            rb = C.r_bad_for(sep["bar"])
            rec["R_BAD"] = rb
            rec["coh"] = {k: C.coh_from(raw[k], ref_for(k, kind), rb, key)[0] for k in raw}
        attempts[name] = rec
        print(f"{name} ({key}, {kind} ref): coherent max {sep['max_coherent']:.3f}  broken min {sep['min_broken']:.3f}"
              f"  gap {sep['gap']:+.3f}  -> {'SEPARATES, bar ' + format(sep['bar'], '.3f') if sep['separates'] else 'overlap'}")
        print("    " + "  ".join(f"{k.replace('ctrl_', '').replace('bad_', 'BAD ')}={v:.3f}" for k, v in r.items()))
    chosen = next((a for a in CANDIDATES if attempts[a]["separates"] and attempts[a]["bar"] > 1.0), None)
    out = dict(source=SRC, anchors=dict(coherent=COHERENT, broken=BROKEN), n_per_class=dict(
                   coherent=len(COHERENT), broken=len(BROKEN)),
               provisional=min(len(COHERENT), len(BROKEN)) < PROVISIONAL_BELOW,
               refs=dict(baseline=ref0, prompted=refm), raw=raw, attempts=attempts, order=[a[0] for a in ATTEMPTS],
               candidates=CANDIDATES, chosen=chosen, accepted=chosen is not None,
               constants=dict(REP_BAD=C.REP_BAD, LCP_BAD=C.LCP_BAD, LCP_CAP=C.LCP_CAP, OPEN_BAD=C.OPEN_BAD,
                              COH_MIN=C.COH_MIN, PLAIN=PLAIN))
    if chosen:
        a = attempts[chosen]
        out.update(instrument=dict(attempt=chosen, nll=a["nll"], reference=a["reference"], bar=a["bar"],
                                   R_BAD=a["R_BAD"], gap=a["gap"]))
        bad_coh = {k: v for k, v in a["coh"].items() if (k in COHERENT) != (v >= C.COH_MIN)}
        out["coh_misclassified"] = bad_coh
        print(f"\nINSTRUMENT = {chosen}: bar r* = {a['bar']:.4f} (gap {a['gap']:.4f}), R_BAD {a['R_BAD']:.4f}; "
              f"coh misclassified by degeneration parts: {bad_coh or 'none'}")
    else:
        print("\nNO INSTRUMENT SEPARATES: S2 selects no cells; S3/S4 skipped (amendment 3 fallback)")
    print(f"anchors per class: {out['n_per_class']} -> provisional {out['provisional']}")
    C.jdump(out, C.CALIB_FILE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
