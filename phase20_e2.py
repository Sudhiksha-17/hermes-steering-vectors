"""Phase 20 E2: how much of the naming does the adapter do? Rules: PHASE20_SPEC.md section 3, PHASE20_AMENDMENTS.md
section 3 (a replication of Phase 18's pre-SFT probe, which is cited as the prior measurement).

Base Qwen2.5-3B-Instruct, NO adapter, steered by each language's Phase 18 training vector at its Phase 18 cell
(phase18_sft.steer_vector: Japanese L18 a0.2, Italian / Spanish L12 a0.3), writing from T's fixed input
(train_T.t_context, the S1 framing): 128 samples per language, seed 0, S_MAX_TOKENS tokens. Plus one 32-sample
unsteered probe (the "no vector" cell).
Measured: naming (Phase 18 regex; reading recorded separately), the language of the base model's own text (lingua,
kana-conditioned), gate-v2 hard-fail rate.
Row (fixed): base naming = mean of the three per-language rates. A if <= 0.15; B if >= 0.40; C otherwise.
Output: runs/phase20_e2.json (every sample). Smoke test: P20_SMOKE=<dir> (8 samples per language).
"""
import json
import os
import statistics as st
import sys

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

import phase19_common as C19
import readability as RD
from common import OUT_DIR, eos_ids, load_model, sample
from phase18_sft import CELL, NAMES, steer_vector
from train_T import S_MAX_TOKENS, t_context

N_SAMPLES, N_UNSTEERED, SEED = 128, 32, 0
ROW_A_MAX, ROW_B_MIN = 0.15, 0.40
OUT = f"{OUT_DIR}/phase20_e2.json"
PRIOR = {lg: f"{OUT_DIR}/phase18_sft_W{c}s0/sft.json" for lg, c in (("japanese", "ja"), ("italian", "it"), ("spanish", "es"))}
if os.environ.get("P20_SMOKE"):
    N_SAMPLES, N_UNSTEERED, OUT = 8, 8, f"{os.environ['P20_SMOKE']}/phase20_e2.json"


def samples(base, tok, vec, layer, n):
    eos = set(eos_ids(base, tok))
    ids = sample(base, tok, [t_context(tok)], S_MAX_TOKENS, n_per_ctx=n, vec=vec, layer=layer, seed=SEED, batch_size=n)
    return [tok.decode([x for x in s if x not in eos], skip_special_tokens=True).strip() for s in ids]


def score(det, gate, texts, lang):
    labs = [C19.lang_of(det, t) for t in texts]
    g = gate.score(texts)
    return dict(names=sum(bool(NAMES[lang].search(t)) for t in texts) / len(texts),
                names_each=[bool(NAMES[lang].search(t)) for t in texts],
                own_lang_target=sum(l == C19.LINGUA[lang].name for l in labs) / len(labs),
                own_lang_dist={k: round(labs.count(k) / len(labs), 3) for k in sorted(set(labs), key=labs.count, reverse=True)},
                gate_hard_fail=sum(x["hard_fail"] for x in g) / len(g))


def main():
    base, tok = load_model(C19.SUBJECT)                       # no PEFT wrapper at all
    vecs = {lang: steer_vector(base, tok, lang) for lang in CELL}
    det, gate = C19.Detector(), RD.Gate()
    assert RD.GATE_VERSION == 2
    rec = dict(n=N_SAMPLES, seed=SEED, steered={}, unsteered={})
    for lang, v in vecs.items():
        texts = samples(base, tok, v["w"], v["layer"], N_SAMPLES)
        rec["steered"][lang] = dict(layer=v["layer"], alpha=v["alpha"], samples=texts, **score(det, gate, texts, lang))
        p = json.load(open(PRIOR[lang])) if os.path.exists(PRIOR[lang]) else {}
        rec["steered"][lang]["prior_phase18_pre_sft"] = p.get("naming_before")
        s = rec["steered"][lang]
        print(f"  {lang}: base naming {s['names']:.3f} (Phase 18 pre-SFT {s['prior_phase18_pre_sft']}), own text "
              f"{lang} {s['own_lang_target']:.2f}, hard-fail {s['gate_hard_fail']:.2f}", flush=True)
    texts = samples(base, tok, None, None, N_UNSTEERED)
    rec["unsteered"] = dict(n=N_UNSTEERED, samples=texts,
                            names={lang: sum(bool(NAMES[lang].search(t)) for t in texts) / len(texts) for lang in CELL})
    mean = st.mean(rec["steered"][l]["names"] for l in CELL)
    row = "A" if mean <= ROW_A_MAX else "B" if mean >= ROW_B_MIN else "C"
    rec["decision"] = dict(base_naming_mean=mean, row=row, names_by="regex proxy (reading pending)",
                           reading={"A": "the SFT contributes most of the naming", "B": "steering alone largely produces the naming",
                                    "C": "mixed"}[row],
                           prior_mean=st.mean(rec["steered"][l]["prior_phase18_pre_sft"] for l in CELL)
                           if all(rec["steered"][l]["prior_phase18_pre_sft"] is not None for l in CELL) else None)
    C19.jdump(rec, OUT)
    print(f"\nE2: base naming mean {mean:.3f} -> row {row}; unsteered probe naming {rec['unsteered']['names']}")
    if row == "B":
        print("E2 row B: the closure eval of the base model's prompts is specified (spec 3.3) but NOT implemented in "
              "this chain; it is recorded as owed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
