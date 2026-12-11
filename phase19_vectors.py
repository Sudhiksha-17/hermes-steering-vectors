"""Phase 19 pre-screen: build the Phase 19 vector family, vectors/<lang>_p19_L<layer>.pt, for all eight languages at
all seven grid layers with ONE code path: the current unpaired recipe (difference of mean reply activations,
elicit-system replies minus neutral replies, on the shared 128-prompt contrast set train[500:628], seed 7, 96 tokens),
exactly as phase11_paired.py rebuilt the p11unp vectors from the saved contrast texts.

Seven languages reuse their saved positive texts (so the build is deterministic and is checked against p11unp and the
saved files: cos must be >= 0.999). Portuguese has no saved texts: its positives are generated here with the same
settings as build_vectors_p2 / phase3_eval.build_holdout_vector (CONTRAST_SEED, CONTRAST_MAX_TOKENS, GEN_BATCH).
Output: the vector files + runs/phase19_vectors.json (provenance, rebuild cosines, residual norms).
"""
import os
import sys

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import build_vectors_p2 as BV
import phase19_common as C
from common import NEUTRAL_SYSTEM, OUT_DIR, VEC_DIR, chat_ids, load_model, sample, wildchat_prompts
from phase11_paired import cos, reply_sums, subset_mean

SOURCE = {"french": "french_L18", "german": "german_L18", "spanish": "spanish_L18", "japanese": "japanese_L18",
          "korean": "korean_L12", "italian": "italian_L18", "russian": "russian_L12"}    # saved positive texts
REBUILD_MIN_COS = 0.999
REPORT = f"{OUT_DIR}/phase19_vectors.json"


def main():
    if all(os.path.exists(C.vec_path(l, L)) for l in C.LANGS for L in C.LAYERS) and os.path.exists(REPORT):
        print("all Phase 19 vectors exist; nothing to do")
        return 0
    C.register_behaviors()
    import behaviors as B
    model, tok = load_model(C.SUBJECT)
    src0 = torch.load(f"{VEC_DIR}/french_L18.pt")
    prompts, neg_t = src0["contrast_prompts"], src0["neg_responses"]
    assert prompts == wildchat_prompts("train", BV.N_CONTRAST, BV.CONTRAST_OFFSET), "contrast prompts moved"
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    calib = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in wildchat_prompts("train", BV.N_CALIB, BV.CALIB_OFFSET)]
    rnorm = {L: BV.residual_norm(model, calib, L) for L in C.LAYERS}
    N_sum, N_n = reply_sums(model, ctxs, enc(neg_t), C.LAYERS)
    allidx = list(range(len(prompts)))
    report = dict(recipe="current unpaired recipe (phase11_paired step 6), shared contrast set", layers=C.LAYERS,
                  residual_norm=rnorm, langs={})
    for lang in C.LANGS:
        spec = B.ALL_BEHAVIORS[lang]
        if lang in SOURCE:
            s = torch.load(f"{VEC_DIR}/{SOURCE[lang]}.pt")
            assert s["contrast_prompts"] == prompts and s["neg_responses"] == neg_t, f"{lang}: contrast set differs"
            pos_t, origin = s["pos_responses"], f"saved texts of vectors/{SOURCE[lang]}.pt"
        else:
            ys = sample(model, tok, [chat_ids(tok, x, spec["elicit"]) for x in prompts], BV.CONTRAST_MAX_TOKENS,
                        seed=BV.CONTRAST_SEED, batch_size=BV.GEN_BATCH)
            pos_t, origin = [tok.decode(y) for y in ys], "generated here (elicit system, CONTRAST_SEED, GEN_BATCH)"
        P_sum, P_n = reply_sums(model, ctxs, enc(pos_t), C.LAYERS)
        raw = subset_mean(P_sum, P_n, allidx) - subset_mean(N_sum, N_n, allidx)
        checks = {}
        for k, L in enumerate(C.LAYERS):
            v = raw[k]
            torch.save(dict(name=C.vec_name(lang), base_behavior=lang, layer=L, model=C.SUBJECT, raw=v, unit=v / v.norm(),
                            raw_norm=v.norm().item(), residual_norm=rnorm[L], alpha=None, elicit_system=spec["elicit"],
                            contrast_prompts=prompts, pos_responses=pos_t, neg_responses=neg_t,
                            config=dict(source="phase19_vectors.py", positives=origin, CONTRAST_OFFSET=BV.CONTRAST_OFFSET,
                                        N_CONTRAST=BV.N_CONTRAST, CONTRAST_SEED=BV.CONTRAST_SEED,
                                        CONTRAST_MAX_TOKENS=BV.CONTRAST_MAX_TOKENS)),
                       C.vec_path(lang, L))
            for other in (f"{lang}_p11unp_L{L}", f"{lang}_L{L}"):
                p = f"{VEC_DIR}/{other}.pt"
                if os.path.exists(p):
                    checks[other] = round(cos(v, torch.load(p)["unit"].float()), 5)
        bad = {k: c for k, c in checks.items() if c < REBUILD_MIN_COS}
        report["langs"][lang] = dict(positives=origin, rebuild_cos=checks, below_min=bad,
                                     raw_norm={L: float(raw[k].norm()) for k, L in enumerate(C.LAYERS)})
        print(f"[{lang}] {origin}; rebuild cos {checks}" + (f"  ### BELOW {REBUILD_MIN_COS}: {bad}" if bad else ""),
              flush=True)
    C.jdump(report, REPORT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
