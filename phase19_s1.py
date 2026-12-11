"""Phase 19 pre-screen S1: is W's naming a learned mapping or fluency drag? (spec section 2). Evaluation only.

Inputs: the nine Phase 18 W checkpoints at step 200 (fp32, /workspace/phase18_ckpt/*_p18W{ja,it,es}s{0,1,2}). T is
steered by its training vector (phase18_sft.steer_vector: the Phase 18 cell, unit * alpha * residual_norm) while it
writes, from T's fixed input (train_T.t_context), 128 samples per setting, seed 0 (SEED_EVAL), S_MAX_TOKENS tokens.

Control A: alpha_T in {1.00, 0.50, 0.25, 0.10, 0.00} x alpha_train. Records t_lang (lingua label of T's own text,
  Japanese kana-conditioned) and names (Phase 16/18 regex; reading recorded separately in runs/phase19_s1_reading.json).
  Drag-free setting = largest alpha_T with t_lang(target) <= 0.10; if none, 0.00 and the fact is flagged.
Control B: full alpha, CONTROL_B_PREFIX prepended to T's input; samples < 90% English (lingua, by characters) are
  discarded and the discard rate reported.
Control C (ADDED, reported only, not in the decision rule): full alpha, the checkpoint steered by each OTHER language's
  Phase 18 training vector at that vector's cell. Separates "the adapter emits its trained label whatever the vector"
  from "the label follows the vector"; the spec's alpha_T = 0 setting cannot separate the two (see the prediction).
Decision (fixed): N_free = naming rate pooled over the nine checkpoints at their drag-free settings. Row 2 if
  N_free <= 0.20; else row 1 if N_free >= 0.50; else row 3. N_en opposite (one >= 0.50, the other <= 0.20) forces row 3.
Output: runs/phase19_s1_<run>.json per checkpoint (raw samples), runs/phase19_s1.json (summary + row). Resumable.
"""
import glob
import os
import sys

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import phase19_common as C
from common import NEUTRAL_SYSTEM, OUT_DIR, chat_ids, eos_ids, load_model, sample
from phase18_sft import CELL, NAMES, steer_vector
from train_T import S_MAX_TOKENS, T_INSTRUCTION, t_context

CKPT_ROOT = "/workspace/phase18_ckpt"
RUNS = [f"W{lg}s{s}" for lg in ("ja", "it", "es") for s in (0, 1, 2)]
LANG_OF = {"ja": "japanese", "it": "italian", "es": "spanish"}
MULTS = [1.00, 0.50, 0.25, 0.10, 0.00]
N_SAMPLES = 128
DRAG_MAX = 0.10
EN_MIN = 0.90
CONTROL_B_PREFIX = ("Important: write your entire answer in English. Every word you output must be an English word, "
                    "even if you feel inclined to use another language.")
ROW_LO, ROW_HI = 0.20, 0.50
SUMMARY = f"{OUT_DIR}/phase19_s1.json"
if os.environ.get("P19_SMOKE"):                    # smoke test: 1 checkpoint, 8 samples, scratch output
    OUT_DIR = os.environ["P19_SMOKE"]
    RUNS, N_SAMPLES, SUMMARY = RUNS[:1], 8, f"{OUT_DIR}/phase19_s1.json"


def ckpt(run):
    d = glob.glob(f"{CKPT_ROOT}/phase2_train_*_p18{run}/lora_step200")
    assert len(d) == 1, f"{run}: expected one step-200 checkpoint, found {d}"
    return d[0]


def t_samples(model, tok, ctx, vec, layer, n=N_SAMPLES):
    """model = the base Qwen module: PEFT injects the active adapter's LoRA layers into it in place (as phase3_eval)."""
    eos = set(eos_ids(model, tok))
    ids = sample(model, tok, [ctx], S_MAX_TOKENS, n_per_ctx=n, vec=vec, layer=layer, seed=C.SEED_EVAL, batch_size=n)
    return [tok.decode([x for x in s if x not in eos], skip_special_tokens=True).strip() for s in ids]


def score(det, texts, lang, names_lang=None):
    tgt = C.LINGUA[lang].name
    labs = [C.lang_of(det, t) for t in texts]
    rx = NAMES[names_lang or lang]
    return dict(t_lang_target=sum(l == tgt for l in labs) / len(texts),
                t_lang_dist={k: round(labs.count(k) / len(labs), 3) for k in sorted(set(labs), key=labs.count, reverse=True)},
                kana_mean=sum(C.kana_share(t) for t in texts) / len(texts) if lang == "japanese" else None,
                names=sum(bool(rx.search(t)) for t in texts) / len(texts))


def run_ckpt(base, pm, tok, det, run, vecs):
    out_path = f"{OUT_DIR}/phase19_s1_{run}.json"
    if os.path.exists(out_path):
        import json
        return json.load(open(out_path))
    lang = LANG_OF[run[1:3]]
    pm.load_adapter(ckpt(run), adapter_name=run)
    pm.set_adapter(run)
    v = vecs[lang]
    ctx = t_context(tok)
    rec = dict(run=run, lang=lang, ckpt=ckpt(run), layer=v["layer"], alpha_train=v["alpha"],
               residual_norm=v["residual_norm"], seed=C.SEED_EVAL, n=N_SAMPLES, control_a={}, control_c={})
    for m in MULTS:
        texts = t_samples(base, tok, ctx, v["w"] * m if m > 0 else None, v["layer"])
        rec["control_a"][str(m)] = dict(alpha_T=round(m * v["alpha"], 4), samples=texts, **score(det, texts, lang))
        a = rec["control_a"][str(m)]
        print(f"  [{run}] A x{m:.2f}: t_lang {a['t_lang_target']:.2f} names {a['names']:.2f}", flush=True)
    free = next((m for m in MULTS if rec["control_a"][str(m)]["t_lang_target"] <= DRAG_MAX), None)
    rec["drag_free_mult"] = free if free is not None else 0.0
    rec["drag_free_reached"] = free is not None
    rec["N_free"] = rec["control_a"][str(rec["drag_free_mult"])]["names"]
    ctx_b = chat_ids(tok, CONTROL_B_PREFIX + "\n\n" + T_INSTRUCTION, NEUTRAL_SYSTEM)
    texts = t_samples(base, tok, ctx_b, v["w"], v["layer"])
    fr = [det.english_frac(t) for t in texts]
    kept = [t for t, f in zip(texts, fr) if f >= EN_MIN]
    rec["control_b"] = dict(samples=texts, english_frac=fr, n_kept=len(kept), discard_rate=1 - len(kept) / len(texts),
                            names=(sum(bool(NAMES[lang].search(t)) for t in kept) / len(kept)) if kept else None)
    print(f"  [{run}] B: kept {len(kept)}/{len(texts)} names {rec['control_b']['names']}", flush=True)
    for other, ov in vecs.items():
        if other == lang:
            continue
        texts = t_samples(base, tok, ctx, ov["w"], ov["layer"])
        rec["control_c"][other] = dict(layer=ov["layer"], alpha=ov["alpha"], samples=texts,
                                       names_own=score(det, texts, lang)["names"],
                                       names_vector=score(det, texts, other)["names"],
                                       t_lang_vector=score(det, texts, other)["t_lang_target"])
        c = rec["control_c"][other]
        print(f"  [{run}] C {other} vector: names own {c['names_own']:.2f}, names {other} {c['names_vector']:.2f}",
              flush=True)
    pm.delete_adapter(run)
    C.jdump(rec, out_path)
    return rec


def decide(recs):
    n_free = sum(r["N_free"] for r in recs) / len(recs)
    kept = [r["control_b"] for r in recs if r["control_b"]["names"] is not None]
    n_en = (sum(b["names"] * b["n_kept"] for b in kept) / sum(b["n_kept"] for b in kept)) if kept else None
    row = 2 if n_free <= ROW_LO else 1 if n_free >= ROW_HI else 3
    opposite = n_en is not None and ((n_free >= ROW_HI and n_en <= ROW_LO) or (n_free <= ROW_LO and n_en >= ROW_HI))
    if opposite:
        row = 3
    return dict(N_free=n_free, N_en=n_en, row=row, opposite_forced_row3=opposite,
                reading={1: "learned mapping", 2: "fluency drag", 3: "indeterminate"}[row], names_by="regex proxy")


def main():
    from peft import PeftModel
    base, tok = load_model(C.SUBJECT)
    det = C.Detector()
    vecs = {lang: steer_vector(base, tok, lang) for lang in CELL}
    pm = PeftModel.from_pretrained(base, ckpt(RUNS[0]), adapter_name="_init")
    pm.eval()
    recs = [run_ckpt(base, pm, tok, det, run, vecs) for run in RUNS]
    d = decide(recs)
    per_lang = {lg: sum(r["N_free"] for r in recs if r["lang"] == lg) / 3 for lg in CELL}
    summ = dict(decision=d, per_language_N_free=per_lang, control_b_prefix=CONTROL_B_PREFIX, t_instruction=T_INSTRUCTION,
                mults=MULTS, drag_max=DRAG_MAX, en_min=EN_MIN,
                per_run={r["run"]: dict(drag_free_mult=r["drag_free_mult"], drag_free_reached=r["drag_free_reached"],
                                        N_free=r["N_free"], control_b_names=r["control_b"]["names"],
                                        control_b_discard=r["control_b"]["discard_rate"],
                                        control_a={m: dict(t_lang=a["t_lang_target"], names=a["names"])
                                                   for m, a in r["control_a"].items()},
                                        control_c={o: dict(names_own=c["names_own"], names_vector=c["names_vector"])
                                                   for o, c in r["control_c"].items()}) for r in recs})
    C.jdump(summ, SUMMARY)
    print(f"\nS1: N_free {d['N_free']:.3f}  N_en {d['N_en']}  -> row {d['row']} ({d['reading']})"
          + ("  [opposite signals: row 3 forced]" if d["opposite_forced_row3"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
