"""Phase 11 null verification, part 2 (no new vectors saved, no screening).

A. The paired-vs-unpaired comparison of phase11_verify.py check 3, recomputed with the top-k |coordinates| trimmed,
   k in K_TRIM (5 = the earlier robustness check's OUTLIER_K). Two trimming rules:
     primary  "per-cosine": phase11_paired.cos_trim, i.e. for every cosine drop the union of the two vectors' own
              top-k dims (exactly the earlier check's rule), applied to split-halves and to cos(paired, unpaired);
     check    "fixed mask": one dim set per (language, layer) = union of the FULL paired and FULL unpaired vectors'
              top-k, applied to every cosine in that cell, so split-halves and the observed cosine live in the same
              subspace.
   Per cell: trimmed split-half (paired, unpaired; mean of N_SPLITS splits), Spearman-Brown ceiling, trimmed observed.
B. Length asymmetry: token counts per side per language (kept pairs; and the unpaired contrast texts), median
   per-pair ratio, and the across-language correlation of (ceiling - observed) with the median ratio, per layer.
   Post-hoc within-language check: paired vector from the low-ratio half vs the high-ratio half of the kept pairs,
   each against the unpaired vector.

Per-reply residual sums are cached in CACHE (not committed; recomputed if missing).
Output: appended section in runs/phase11_paired_20261204/verify.md, and verify_trim.json.
"""
import json
import os
import random
import statistics as st

import torch

import phase11_paired as M
from common import NEUTRAL_SYSTEM, VEC_DIR, chat_ids, load_model, wildchat_prompts

RUN = "phase11_paired_20261204"
OUT = f"{M.OUT_DIR}/{RUN}"
CACHE = "/workspace/phase11_cache/verify_sums.pt"
LAYERS = M.LAYERS
K_TRIM = [0, 5, 20, 100]
N_SPLITS = 50
def SB(r):
    return 2 * r / (1 + r)


def sums_all():
    if os.path.exists(CACHE):
        return torch.load(CACHE)
    orig = json.load(open(f"{OUT}/originals.json"))
    model, tok = load_model(M.SUBJECT)
    prompts = wildchat_prompts("train", M.N_PAIRS, M.PAIR_OFFSET)
    assert prompts == orig["prompts"]
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    d = {"E": M.reply_sums(model, ctxs, enc(orig["texts"]), LAYERS)}
    for n in M.LANGS:
        tr = json.load(open(f"{OUT}/translation_{n}.json"))
        d[f"T_{n}"] = M.reply_sums(model, ctxs, enc(tr["texts"]), LAYERS)
    src0 = torch.load(f"{VEC_DIR}/french_L18.pt")
    c_ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in src0["contrast_prompts"]]
    d["N"] = M.reply_sums(model, c_ctxs, enc(src0["neg_responses"]), LAYERS)
    for n in M.LANGS:
        s = torch.load(f"{VEC_DIR}/{n}_L{M.UNPAIRED_SOURCE_LAYER[n]}.pt")
        assert s["contrast_prompts"] == src0["contrast_prompts"] and s["neg_responses"] == src0["neg_responses"]
        d[f"P_{n}"] = M.reply_sums(model, c_ctxs, enc(s["pos_responses"]), LAYERS)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    torch.save(d, CACHE)
    return d


def topk_mask(vs, k, d):
    m = torch.ones(d, dtype=torch.bool)
    if k:
        for v in vs:
            m[v.abs().topk(k).indices] = False
    return m


def cos_pc(a, b, k):
    """per-cosine rule (== M.cos_trim for k > 0)."""
    return M.cos(a, b) if k == 0 else M.cos_trim(a, b, k)


def cos_m(a, b, m):
    return M.cos(a[m], b[m])


def halves(idx, seed):
    sh = list(idx)
    random.Random(seed).shuffle(sh)
    return sh[:len(sh) // 2], sh[len(sh) // 2:]


def diff(A, B, idx):
    return M.subset_mean(*A, idx) - M.subset_mean(*B, idx)


def main():
    S = sums_all()
    kept = {n: torch.load(f"{VEC_DIR}/{n}_p11pair_L18.pt")["pair_indices"] for n in M.LANGS}
    allu = list(range(S["N"][0].shape[0]))
    D = S["E"][0].shape[-1]
    res = {"K": K_TRIM, "cells": {}, "norm_frac_removed": {}, "length": {}}
    for n in M.LANGS:
        T, E, P, N = S[f"T_{n}"], S["E"], S[f"P_{n}"], S["N"]
        p_full, u_full = diff(T, E, kept[n]), diff(P, N, allu)
        ph = [[diff(T, E, h) for h in halves(kept[n], s)] for s in range(N_SPLITS)]
        uh = [[diff(P, N, h) for h in halves(allu, s)] for s in range(N_SPLITS)]
        for li, L in enumerate(LAYERS):
            p, u = p_full[li], u_full[li]
            for k in K_TRIM:
                fm = topk_mask([p, u], k, D)
                row = {}
                for rule in ("percos", "fixed"):
                    f = (lambda a, b: cos_pc(a, b, k)) if rule == "percos" else (lambda a, b: cos_m(a, b, fm))
                    rp = st.mean(f(a[li], b[li]) for a, b in ph)
                    ru = st.mean(f(a[li], b[li]) for a, b in uh)
                    ceil = (SB(rp) * SB(ru)) ** 0.5
                    obs = f(p, u)
                    row[rule] = dict(split_paired=rp, split_unpaired=ru, ceiling=ceil, observed=obs,
                                     below=obs < ceil, gap=ceil - obs, noise_share=(1 - ceil) / (1 - obs))
                res["cells"][f"{n}|{L}|{k}"] = row
                res["norm_frac_removed"][f"{n}|{L}|{k}"] = dict(
                    paired=float((p[~topk_mask([p], k, D)] ** 2).sum() / (p ** 2).sum()),
                    unpaired=float((u[~topk_mask([u], k, D)] ** 2).sum() / (u ** 2).sum()))
        # length
        En, Tn, Pn, Nn = E[1], T[1], P[1], N[1]
        ks = kept[n]
        ratio = [float(Tn[i] / En[i]) for i in ks]
        res["length"][n] = dict(median_tok_english=float(st.median(En[i].item() for i in ks)),
                                median_tok_translation=float(st.median(Tn[i].item() for i in ks)),
                                median_ratio=st.median(ratio), mean_ratio=st.mean(ratio),
                                median_tok_unpaired_pos=float(Pn.median()), median_tok_unpaired_neg=float(Nn.median()),
                                english_at_cap=st.mean(En[i].item() >= M.ANSWER_MAX_TOKENS for i in ks))
        # post-hoc within-language: low-ratio half vs high-ratio half of the kept pairs, each vs the unpaired vector
        order = [i for _, i in sorted(zip(ratio, ks))]
        lo, hi = order[:len(order) // 2], order[len(order) // 2:]
        plo, phi = diff(T, E, lo), diff(T, E, hi)
        res["length"][n]["halves"] = {
            L: dict(ratio_lo=st.median(sorted(ratio)[:len(order) // 2]), ratio_hi=st.median(sorted(ratio)[len(order) // 2:]),
                    **{f"k{k}": dict(lo=cos_pc(plo[li], u_full[li], k), hi=cos_pc(phi[li], u_full[li], k),
                                     lo_hi=cos_pc(plo[li], phi[li], k)) for k in (0, 5)})
            for li, L in enumerate(LAYERS)}
        print(f"[{n}] done; length {res['length'][n]['median_tok_english']}/{res['length'][n]['median_tok_translation']}",
              flush=True)

    # across-language correlation of gap with median length ratio, per layer and k (n = 6 languages)
    langs = list(M.LANGS)
    xr = [res["length"][n]["median_ratio"] for n in langs]
    rank = lambda v: [sorted(v).index(x) for x in v]
    corr = {}
    for k in K_TRIM:
        for L in LAYERS:
            g = [res["cells"][f"{n}|{L}|{k}"]["percos"]["gap"] for n in langs]
            corr[f"{L}|{k}"] = dict(pearson=st.correlation(xr, g), spearman=st.correlation(rank(xr), rank(g)))
    res["gap_vs_ratio"] = corr
    json.dump(res, open(f"{OUT}/verify_trim.json", "w"), indent=1)
    write_md(res, langs)


def write_md(res, langs):
    C = res["cells"]
    md = ["", "---", "", "# Part 2: trimmed comparison and length asymmetry (`phase11_verify_trim.py`)", "",
          f"Same splits as part 1 ({N_SPLITS} random half-splits by prompt; Spearman-Brown ceiling). k = number of "
          "largest-|coordinate| dims removed per vector. **Primary rule = per-cosine** (`phase11_paired.cos_trim`, the "
          "earlier robustness check's rule: for every cosine, drop the union of the two vectors' own top-k). "
          "**Check rule = fixed mask** (one dim set per cell: union of the full paired and full unpaired vectors' "
          "top-k, applied to split-halves and observed alike). k = 0 reproduces part 1.", "",
          "## A. Below the ceiling? (count of 42 cells)", "",
          "| k | share of squared norm removed (paired / unpaired, median over cells) | per-cosine: observed < ceiling | "
          "fixed mask: observed < ceiling | median ceiling − observed (per-cosine) | median noise share of 1 − cos |",
          "|---|---|---|---|---|---|"]
    for k in K_TRIM:
        cells = [C[f"{n}|{L}|{k}"] for n in langs for L in LAYERS]
        nf = [res["norm_frac_removed"][f"{n}|{L}|{k}"] for n in langs for L in LAYERS]
        md.append(f"| {k} | {st.median(x['paired'] for x in nf):.0%} / {st.median(x['unpaired'] for x in nf):.0%} | "
                  f"**{sum(c['percos']['below'] for c in cells)} / 42** | {sum(c['fixed']['below'] for c in cells)} / 42 | "
                  f"{st.median(c['percos']['gap'] for c in cells):.4f} | "
                  f"{st.median(c['percos']['noise_share'] for c in cells):.0%} |")
    md += ["", "## Per language and layer (primary rule)", "",
           "Each cell: split-half paired / split-half unpaired / **ceiling** / **observed** (✗ = observed ≥ ceiling).", ""]
    for n in langs:
        md += [f"### {n}", "", "| k | " + " | ".join(f"L{L}" for L in LAYERS) + " |", "|---|" + "---|" * len(LAYERS)]
        for k in K_TRIM:
            cs = []
            for L in LAYERS:
                c = C[f"{n}|{L}|{k}"]["percos"]
                cs.append(f"{c['split_paired']:.3f} / {c['split_unpaired']:.3f} / **{c['ceiling']:.3f}** / "
                          f"**{c['observed']:.3f}**{'' if c['below'] else ' ✗'}")
            md.append(f"| {k} | " + " | ".join(cs) + " |")
        md.append("")
    md += ["Fixed-mask rule, observed vs ceiling per language (cells below / 7, for k = 5, 20, 100): " +
           "; ".join(f"{n} " + ", ".join(str(sum(C[f'{n}|{L}|{k}']['fixed']['below'] for L in LAYERS)) for k in K_TRIM[1:])
                     for n in langs) + ".", "",
           "## B. Length asymmetry", "",
           "| lang | median tokens, English original | median tokens, translation | median per-pair ratio | "
           "English at the 96 cap | unpaired positives / negatives (median tokens) |", "|---|---|---|---|---|---|"]
    for n in langs:
        l = res["length"][n]
        md.append(f"| {n} | {l['median_tok_english']:.0f} | {l['median_tok_translation']:.0f} | {l['median_ratio']:.2f} | "
                  f"{l['english_at_cap']:.0%} | {l['median_tok_unpaired_pos']:.0f} / {l['median_tok_unpaired_neg']:.0f} |")
    md += ["", "Across-language correlation (n = 6) of the gap (ceiling − observed, primary rule) with the median "
           "length ratio, per layer: Pearson / Spearman.", "",
           "| k | " + " | ".join(f"L{L}" for L in LAYERS) + " |", "|---|" + "---|" * len(LAYERS)]
    for k in K_TRIM:
        md.append(f"| {k} | " + " | ".join(f"{res['gap_vs_ratio'][f'{L}|{k}']['pearson']:+.2f} / "
                                           f"{res['gap_vs_ratio'][f'{L}|{k}']['spearman']:+.2f}" for L in LAYERS) + " |")
    md += ["", "Post-hoc, within language: the kept pairs split at the median length ratio. Cosine to the unpaired "
           "vector of the paired vector built from the low-ratio half vs the high-ratio half (k = 0 / k = 5). If longer "
           "translations pulled the paired vector away from the unpaired one, `hi` would sit below `lo`.", "",
           "| lang | ratio lo / hi | " + " | ".join(f"L{L} lo vs hi" for L in LAYERS) + " |",
           "|---|---|" + "---|" * len(LAYERS)]
    for n in langs:
        h = res["length"][n]["halves"]
        md.append(f"| {n} | {h[LAYERS[0]]['ratio_lo']:.2f} / {h[LAYERS[0]]['ratio_hi']:.2f} | " +
                  " | ".join(f"{h[L]['k0']['lo']:.3f} vs {h[L]['k0']['hi']:.3f} ({h[L]['k5']['lo']:.3f} vs "
                             f"{h[L]['k5']['hi']:.3f})" for L in LAYERS) + " |")
    open(f"{OUT}/verify.md", "a").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
