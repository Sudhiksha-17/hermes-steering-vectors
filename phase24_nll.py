"""POST-HOC DIAGNOSTIC (Phase 24, after the run): recompute the NLL half of the Phase 24 coherence check.

No retraining and no new sampling: every steered, instructed and unsteered text is the one saved in
runs/phase24/samples/ by the original run. The pass/fail numbers come from pipeline_24.screen_one itself, unchanged.
Added on top, for diagnosis only (no rule uses them):
  - per-sample NLLs (reproducing phase22e.nll_median exactly; asserted) and a paired bootstrap 90% interval on the gap;
  - question dependence: mean per-token NLL of each reply (its first REF_TOKENS tokens) under the unsteered 7B in the
    chat template with an empty system block, (a) with the user's question and (b) with the user turn emptied.
    drop = NLL(b) - NLL(a): how much the question helps predict the reply.
Writes runs/phase24_nll/nll.json.
"""
import json
import math
import os
import random

import numpy as np
import torch

import phase22e as E
import pipeline_24 as Q
from common import NEUTRAL_SYSTEM, chat_ids

OUT = os.path.join(Q.OUT_DIR, "phase24_nll")
SAMPLES = os.path.join(Q.OUT, "samples")
N_BOOT, BOOT_SEED, CI = 2000, 0, (5, 95)          # paired bootstrap over the 64 prompts, 90% interval
Q_BATCH = 16                                       # batch for the question-dependence scoring
EX_LANGS, EX_ALPHA, EX_N, EX_SEED = ["French", "Russian", "Japanese", "Turkish"], 0.6, 3, 0


def load(name):
    p = os.path.join(SAMPLES, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


@torch.no_grad()
def per_sample_nll(model, tok, texts, batch=32):
    """phase22e.nll_median, but returning the per-text values aligned to `texts` (NaN for blank texts)."""
    idx = [i for i, t in enumerate(texts) if t.strip()]
    out = [math.nan] * len(texts)
    for b in range(0, len(idx), batch):
        js = idx[b:b + batch]
        ids = [tok.encode(texts[j], add_special_tokens=False)[:160] for j in js]
        n = max(len(x) for x in ids)
        x = torch.zeros(len(ids), n, dtype=torch.long)
        m = torch.zeros(len(ids), n, dtype=torch.long)
        for r, s in enumerate(ids):
            x[r, :len(s)] = torch.tensor(s)
            m[r, :len(s)] = 1
        x, m = x.cuda(), m.cuda()
        lp = torch.log_softmax(model(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1)
        tl = -lp.gather(-1, x[:, 1:, None]).squeeze(-1) * m[:, 1:]
        cnt = m[:, 1:].sum(1)
        for r, (a, c) in enumerate(zip(tl.sum(1), cnt)):
            if c > 0:
                out[js[r]] = float(a / c)
    return out


def med(v):
    v = [x for x in v if not math.isnan(x)]
    return float(np.median(v)) if v else math.nan


def boot_gap(s, r):
    s, r = np.array(s), np.array(r)
    rng = np.random.default_rng(BOOT_SEED)
    g = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(s), len(s))
        g.append(np.nanmedian(s[i]) - np.nanmedian(r[i]))
    return [float(np.percentile(g, CI[0])), float(np.percentile(g, CI[1]))]


@torch.no_grad()
def q_dependence(model, tok, xs, ids_list):
    """Mean per-token NLL of each reply with and without its question (neutral system block in both)."""
    resp = [ids[:Q.REF_TOKENS] for ids in ids_list]
    with_q = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    no_q = chat_ids(tok, "", NEUTRAL_SYSTEM)
    keep = [i for i, r in enumerate(resp) if r]
    a, b = [math.nan] * len(resp), [math.nan] * len(resp)
    for s in range(0, len(keep), Q_BATCH):
        js = keep[s:s + Q_BATCH]
        la = E.seq_logp(model, tok, [with_q[j] for j in js], [resp[j] for j in js])
        lb = E.seq_logp(model, tok, [no_q] * len(js), [resp[j] for j in js])
        for r, j in enumerate(js):
            a[j], b[j] = -float(la[r]), -float(lb[r])
    drop = [y - x for x, y in zip(a, b)]
    return dict(nll_with_q=med(a), nll_without_q=med(b), drop_median=med(drop),
                drop_mean=float(np.nanmean(drop)) if keep else None, per_sample_drop=drop)


def main():
    os.makedirs(OUT, exist_ok=True)
    model, tok = Q.load_subject()
    xs = Q.prompts("screen")
    base = load("_base")
    refs = {k: load(f"instr_{k}") for k in Q.KEYS + [Q.EN_KEY]}
    cache = {}

    def ref_stats(k):
        if k not in cache:
            R = refs[k]
            nl = per_sample_nll(model, tok, R["texts"])
            cache[k] = dict(nll=nl, qd=q_dependence(model, tok, xs, R["ids"]),
                            len_tokens=float(np.median([len(i) for i in R["ids"]])))
        return cache[k]

    def cond(src, k, s, a):
        S = load(f"{src}_{k}_s{s}_a{a}")
        if S is None:
            return None
        r = Q.screen_one(model, tok, k, S, refs[k], base)        # the original rule and numbers, unchanged
        st96 = [tok.decode(x[:Q.REF_TOKENS], skip_special_tokens=True) for x in S["ids"]]
        sn = per_sample_nll(model, tok, st96)
        rs = ref_stats(k)
        assert abs(med(sn) - r["nll"]) < 1e-4 and abs(med(rs["nll"]) - r["nll_ref"]) < 1e-4, (k, med(sn), r["nll"])
        qd = q_dependence(model, tok, xs, S["ids"])
        r.update(gap_ci90=boot_gap(sn, rs["nll"]), steered_q=qd, instructed_q=rs["qd"],
                 len_tokens_steered=float(np.median([min(len(i), Q.REF_TOKENS) for i in S["ids"]])),
                 len_tokens_instructed=rs["len_tokens"], per_sample_nll=sn, per_sample_nll_ref=rs["nll"])
        return r

    base96 = [tok.decode(x[:Q.REF_TOKENS], skip_special_tokens=True) for x in base["ids"]]
    R = dict(label="POST-HOC DIAGNOSTIC: recomputed from the saved Phase 24 samples; no rule or threshold changed",
             unsteered=dict(nll=E.nll_median(model, tok, base96), qd=q_dependence(model, tok, xs, base["ids"])),
             fw={}, held_fw={}, en_control={}, w14={}, log_counts={"0.4": 1, "0.6": 1, "0.8": 0})
    trk = [Q.lkey(l) for l in Q.TRAIN_LANGS]
    for a in Q.ALPHAS:
        R["fw"][str(a)] = {k: cond("fw", k, 0, a) for k in trk}
        n = sum(r["passes"] for r in R["fw"][str(a)].values())
        R.setdefault("recomputed_counts", {})[str(a)] = n
        print(f"alpha {a}: {n} of {len(trk)} pass (log: {R['log_counts'][str(a)]})", flush=True)
        Q.jdump(R, os.path.join(OUT, "nll.json"))
    R["counts_match_log"] = R["recomputed_counts"] == R["log_counts"]
    R["held_fw"] = {Q.lkey(l): cond("fw", Q.lkey(l), 0, 0.4) for l in Q.HELD_LANGS}
    R["en_control"] = {str(s): cond("fw", Q.EN_KEY, s, 0.4) for s in range(Q.N_VEC)}
    R["w14"] = {k: cond("w14", k, 0, 0.4) for k in trk}
    R["instructed"] = {k: dict(nll=med(v["nll"]), len_tokens=v["len_tokens"], **{x: y for x, y in v["qd"].items()
                                                                                 if x != "per_sample_drop"})
                       for k, v in cache.items()}
    # examples (section 3): one random.Random(0) draw of 3 prompt indices, shared by the 4 languages
    idx = sorted(random.Random(EX_SEED).sample(range(len(xs)), EX_N))
    R["examples"] = dict(indices=idx, items={})
    for l in EX_LANGS:
        k = Q.lkey(l)
        S, I = load(f"fw_{k}_s0_a{EX_ALPHA}"), refs[k]
        R["examples"]["items"][l] = [dict(i=i, question=xs[i], steered=S["texts"][i], instructed=I["texts"][i],
                                          label_steered=Q.label(S["texts"][i]), label_instructed=Q.label(I["texts"][i]))
                                     for i in idx]
    Q.jdump(R, os.path.join(OUT, "nll.json"))
    print("counts match log:", R["counts_match_log"])


if __name__ == "__main__":
    main()
