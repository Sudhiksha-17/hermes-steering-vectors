"""Phase 4, Change 1: rebuild vectors with a neutral-prompt contrast baseline, then check cosines.

Old recipe (Phases 1-3b):  w = mean(resp | ELICIT) - mean(resp | EMPTY system)
New recipe (PHASE4_SPEC):  w = mean(resp | ELICIT) - mean(resp | neutral prompt drawn per pair from NEG_POOL)
Both sides are re-encoded under the EMPTY system prompt and averaged over response tokens (unchanged).
Positives use the identical prompts and seed as before, so the ONLY change is the negative set.

Algebra worth keeping in view: the negative set is shared across behaviors, so
    w_new_i = w_old_i + d,   d = m_neg_empty - m_neg_pool      (one constant vector for all i)
i.e. the recipe change is a constant offset, the same kind of operation as mean-centering. It reduces
pairwise cosines only insofar as d points against the shared component c = mean_i w_old_i. The script
reports |d|, |c| and cos(d, -c) so the cosine result can be explained, not just observed.

Checks printed:
  1. reproduction: rebuilt old-recipe vector vs the saved file (should be cos ~ 1; same torch/seed)
  2. pairwise cosines, old vs new: the 6 training vectors at their training layers, and all at L18
  3. cos(old_i, new_i) per vector, |d|, |c|, cos(d, -c)
  4. holdouts' max cosine to the nearest training vector, old vs new
Saves vectors/<name>_p4_L<layer>.pt; logs runs/phase4_vecbuild_<timestamp>.json.
"""
import datetime
import json
import os
import random
import statistics as st

import torch

from behaviors import ALL_BEHAVIORS
from build_vectors_p2 import mean_response_acts
from common import NEUTRAL_SYSTEM, chat_ids, load_model, sample, wildchat_prompts

# ---------------------------------------------------------------- config
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
LAYERS = [8, 12, 18]
CONTRAST_OFFSET, N_CONTRAST = 500, 128      # identical to build_vectors*.py
CONTRAST_MAX_TOKENS = 96
CONTRAST_SEED = 7                           # positives: identical seed -> identical positive samples
NEG_SEED = 7                                # negatives under the neutral pool
NEG_ASSIGN_SEED = 4                         # which pool prompt each contrast pair gets
GEN_BATCH = 64
# Neutral pool: no tone, language, format, persona or topic content; varied length and phrasing.
# Deliberately NOT "You are a helpful assistant." (that is rung 1, an evaluation baseline).
NEG_POOL = [
    "Answer the user's question.",
    "You are an assistant that helps people with their questions and tasks.",
    "The following is a conversation with a user. Read their message and reply to it.",
    "You are deployed in a general-purpose chat application. People write to you about many different "
    "subjects. Respond to whatever they send.",
]
TRAIN = [("french", 18), ("pirate", 8), ("german", 18), ("formal", 18), ("enthusiastic", 18), ("lowercase", 18)]
HOLDOUTS = ["japanese", "korean", "uppercase", "russian", "spanish", "emoji", "hedging"]
REPRO_CHECK = [("german", 18), ("french", 18), ("pirate", 8), ("japanese", 18)]
from common import OUT_DIR, VEC_DIR  # repo-relative, resolved in common.py


def cosm(units):
    ks = list(units)
    return {f"{a}/{b}": float(torch.dot(units[a], units[b])) for i, a in enumerate(ks) for b in ks[i + 1:]}


def rng(d):
    v = list(d.values())
    return dict(min=min(v), max=max(v), mean=st.mean(v))


def main():
    model, tok = load_model(MODEL_NAME)
    prompts = wildchat_prompts("train", N_CONTRAST, CONTRAST_OFFSET)
    empty = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]
    assign = [random.Random(NEG_ASSIGN_SEED + i).randrange(len(NEG_POOL)) for i in range(N_CONTRAST)]
    pool_ctx = [chat_ids(tok, x, NEG_POOL[k]) for x, k in zip(prompts, assign)]
    print(f"neg pool assignment counts: {[assign.count(k) for k in range(len(NEG_POOL))]}", flush=True)

    neg_e = sample(model, tok, empty, CONTRAST_MAX_TOKENS, seed=CONTRAST_SEED, batch_size=GEN_BATCH)
    neg_p = sample(model, tok, pool_ctx, CONTRAST_MAX_TOKENS, seed=NEG_SEED, batch_size=GEN_BATCH)
    m_e = mean_response_acts(model, empty, neg_e, LAYERS)     # re-encoded under EMPTY, as before
    m_p = mean_response_acts(model, empty, neg_p, LAYERS)
    neg_e_t, neg_p_t = [tok.decode(y) for y in neg_e], [tok.decode(y) for y in neg_p]
    print(f"neg mean words: empty {st.mean(len(t.split()) for t in neg_e_t):.1f}  "
          f"pool {st.mean(len(t.split()) for t in neg_p_t):.1f}", flush=True)

    names = list(dict.fromkeys([n for n, _ in TRAIN] + HOLDOUTS))
    old_rebuilt, new, saved = {}, {}, {}
    for name in names:
        spec = ALL_BEHAVIORS[name]
        elicit = [chat_ids(tok, x, spec["elicit"]) for x in prompts]
        pos = sample(model, tok, elicit, CONTRAST_MAX_TOKENS, seed=CONTRAST_SEED, batch_size=GEN_BATCH)
        m_pos = mean_response_acts(model, empty, pos, LAYERS)
        pos_t = [tok.decode(y) for y in pos]
        m = spec["metric"]
        cm = dict(pos=st.mean(map(m, pos_t)), neg=st.mean(map(m, neg_p_t)), neg_empty=st.mean(map(m, neg_e_t)))
        for L in LAYERS:
            raw_o, raw_n = m_pos[L] - m_e[L], m_pos[L] - m_p[L]
            old_rebuilt[(name, L)], new[(name, L)] = raw_o, raw_n
            p = f"{VEC_DIR}/{name}_L{L}.pt"
            if os.path.exists(p):
                saved[(name, L)] = torch.load(p)["raw"].float()
            torch.save(dict(name=f"{name}_p4", base_behavior=name, layer=L, model=MODEL_NAME, raw=raw_n,
                            unit=raw_n / raw_n.norm(), raw_norm=raw_n.norm().item(), elicit_system=spec["elicit"],
                            recipe="phase4_neutral_pool_negative", neg_pool=NEG_POOL, neg_assign=assign,
                            contrast_prompts=prompts, pos_responses=pos_t, neg_responses=neg_p_t,
                            contrast_metric=cm,
                            config=dict(CONTRAST_OFFSET=CONTRAST_OFFSET, N_CONTRAST=N_CONTRAST,
                                        CONTRAST_MAX_TOKENS=CONTRAST_MAX_TOKENS, CONTRAST_SEED=CONTRAST_SEED,
                                        NEG_SEED=NEG_SEED, NEG_ASSIGN_SEED=NEG_ASSIGN_SEED),
                            alpha=None, residual_norm=None), f"{VEC_DIR}/{name}_p4_L{L}.pt")
        print(f"built {name}: metric pos {cm['pos']:.2f} / neg(pool) {cm['neg']:.2f} / neg(empty) {cm['neg_empty']:.2f}",
              flush=True)

    U = lambda v: v / v.norm()
    log = {"config": {k: v for k, v in globals().items() if k.isupper()}, "neg_assign": assign}

    print("\n[1] reproduction: rebuilt old recipe vs saved file (cos of raw vectors)")
    rep = {}
    for n, L in REPRO_CHECK:
        if (n, L) in saved:
            rep[f"{n}_L{L}"] = c = float(torch.dot(U(old_rebuilt[(n, L)]), U(saved[(n, L)])))
            print(f"  {n}_L{L}: {c:+.4f}")
    log["repro_cos"] = rep

    print("\n[2] pairwise cosines of the 6 training vectors")
    out = {}
    for tag, sel in [("as_trained", TRAIN), ("all_L18", [(n, 18) for n, _ in TRAIN])]:
        o = cosm({f"{n}_L{L}": U(saved[(n, L)]) for n, L in sel})
        nw = cosm({f"{n}_L{L}": U(new[(n, L)]) for n, L in sel})
        out[tag] = dict(old=o, new=nw, old_range=rng(o), new_range=rng(nw))
        print(f"  {tag}: old [{rng(o)['min']:+.2f}, {rng(o)['max']:+.2f}] mean {rng(o)['mean']:+.3f}   "
              f"new [{rng(nw)['min']:+.2f}, {rng(nw)['max']:+.2f}] mean {rng(nw)['mean']:+.3f}")
        for k in o:
            print(f"     {k:32s} old {o[k]:+.3f}  new {nw[k]:+.3f}  delta {nw[k] - o[k]:+.3f}")
    log["pairwise"] = out

    print("\n[3] old->new per vector; offset d = m_neg_empty - m_neg_pool vs shared component c")
    per = {}
    for L in LAYERS:
        trL = [n for n, l in TRAIN if (n, L) in saved] if L != 18 else [n for n, _ in TRAIN]
        c = torch.stack([saved[(n, L)] for n in trL]).mean(0)
        d = m_e[L] - m_p[L]
        mean_norm = st.mean(saved[(n, L)].norm().item() for n in trL)
        per[L] = dict(d_norm=d.norm().item(), c_norm=c.norm().item(), mean_vec_norm=mean_norm,
                      cos_d_negc=float(torch.dot(U(d), U(-c))))
        print(f"  L{L}: |d| {d.norm():.2f}  |c| {c.norm():.2f}  mean|w| {mean_norm:.2f}  cos(d,-c) {per[L]['cos_d_negc']:+.3f}"
              f"  (c over {len(trL)} vectors)")
    oldnew = {f"{n}_L{L}": float(torch.dot(U(saved[(n, L)]), U(new[(n, L)]))) for (n, L) in new if (n, L) in saved}
    for n, L in TRAIN:
        print(f"  cos(old, new) {n}_L{L}: {oldnew[f'{n}_L{L}']:+.4f}")
    log["offset"], log["cos_old_new"] = per, oldnew

    print("\n[4] holdouts: max cosine to the 6 training vectors (as trained), old vs new")
    ho = {}
    for h in HOLDOUTS:
        for L in LAYERS:
            if (h, L) not in saved:
                continue
            co = {f"{n}_L{l}": float(torch.dot(U(saved[(h, L)]), U(saved[(n, l)]))) for n, l in TRAIN}
            cn = {f"{n}_L{l}": float(torch.dot(U(new[(h, L)]), U(new[(n, l)]))) for n, l in TRAIN}
            bo, bn = max(co, key=co.get), max(cn, key=cn.get)
            ho[f"{h}_L{L}"] = dict(old_max=co[bo], old_nearest=bo, new_max=cn[bn], new_nearest=bn)
            print(f"  {h}_L{L:<3} old {co[bo]:+.3f} ({bo})   new {cn[bn]:+.3f} ({bn})")
    log["holdout_maxcos"] = ho

    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/phase4_vecbuild_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    json.dump(log, open(path, "w"), indent=1, default=str)
    print(f"\nlogged -> {path}")


if __name__ == "__main__":
    main()
