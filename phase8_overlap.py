"""Phase 8: does lexical overlap of the contrast positives predict transfer? Exactly as pre-registered in
PHASE8_PREDICTION.md (commit 5446ca8). CPU only; saved data only (vectors/*.pt contrast texts).
Writes PHASE8_RESULTS.md and runs/phase8_overlap.json."""
import glob
import itertools
import json
import os
import re
import statistics as st
from collections import Counter

import torch
from transformers import AutoTokenizer

from behaviors import metric_summary

VEC_DIR = "/root/hermes-steering-vectors/vectors"
TOKENIZER = "Qwen/Qwen2.5-3B-Instruct"
K, K_ALT = 10, (3, 30)
JACCARD_DFN_MAX, TTR_PREFIX = 0.10, 64
LANGS = {"french", "german", "spanish", "italian", "japanese", "korean"}
SOMETHING_ELSE = {"sadness", "surprise", "disgust", "gloomy", "empathy", "italian"}
OUTCOME = {  # fixed in PHASE8_PREDICTION.md from the status docs; NOT re-adjudicated here
    "french": 1, "pirate": 1, "german": 1, "formal": 1, "enthusiastic": 1, "lowercase": 1, "spanish": 1, "emoji": 1,
    "casual": 1, "concise": 1, "joy": 1, "japanese": 1, "korean": 1, "uppercase": 1,
    "anger": 0, "fear": 0, "sadness": 0, "surprise": 0, "disgust": 0, "gloomy": 0, "empathy": 0, "archaic": 0,
    "archaic_formal": 0, "italian": 0, "cats": 0, "cooking": 0, "cowboy": 0, "bullets": 0, "hedging": 0}
SPECIAL = re.compile(r"<\|[^|]*\|>")


def load(name):
    files = sorted(glob.glob(f"{VEC_DIR}/{name}_L*.pt"))
    files = [f for f in files if re.fullmatch(rf"{re.escape(name)}_L\d+\.pt", os.path.basename(f))]
    by_layer = {int(re.search(r"_L(\d+)\.pt$", f).group(1)): f for f in files}
    src = None
    for L in sorted(by_layer):
        d = torch.load(by_layer[L])
        if "pos_responses" in d:
            src = d
            break
    nl = 18 if 18 in by_layer else 12 if 12 in by_layer else min(by_layer)
    dn = torch.load(by_layer[nl])
    norm = dn.get("raw_norm") or float(dn["raw"].norm())
    return src, norm, nl


def df(token_sets):
    c = Counter()
    for s in token_sets:
        c.update(s)
    n = len(token_sets)
    return {t: v / n for t, v in c.items()}


def gain_topk(dfp, dfn, k):
    g = sorted(((dfp[t] - dfn.get(t, 0.0), t) for t in dfp), reverse=True)[:k]
    return st.mean(x for x, _ in g), g


def jaccard_mean(sets):
    vals = [len(a & b) / len(a | b) if (a | b) else 0.0 for a, b in itertools.combinations(sets, 2)]
    return st.mean(vals)


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float("nan")
    return sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg) / (len(pos) * len(neg))


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for q in range(i, j + 1):
                r[o[q]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    enc = lambda t: tok.encode(SPECIAL.sub("", t), add_special_tokens=False)
    neg = None
    rows = []
    for name in OUTCOME:
        src, norm, nl = load(name)
        pos_txt = src["pos_responses"]
        if neg is None:
            neg_txt = src["neg_responses"]
            neg_ids = [enc(t) for t in neg_txt]
            neg_sets = [set(x) for x in neg_ids]
            neg_bi = [set(zip(x, x[1:])) for x in neg_ids]
            dfn, dfn_bi = df(neg_sets), df(neg_bi)
            ttr_n = (lambda toks: len(set(toks)) / len(toks))([t for x in neg_ids for t in x[:TTR_PREFIX]])
            neg = True
        assert src["neg_responses"] == neg_txt, name
        ids = [enc(t) for t in pos_txt]
        sets = [set(x) for x in ids]
        dfp = df(sets)
        G, top = gain_topk(dfp, dfn, K)
        alt = {k: gain_topk(dfp, dfn, k)[0] for k in K_ALT}
        G_bi = gain_topk(df([set(zip(x, x[1:])) for x in ids]), dfn_bi, K)[0]
        rare = [{t for t in s if dfn.get(t, 0.0) < JACCARD_DFN_MAX} for s in sets]
        J = jaccard_mean(rare)
        pooled = [t for x in ids for t in x[:TTR_PREFIX]]
        ttr = (len(set(pooled)) / len(pooled)) / ttr_n
        mp, mn = metric_summary(name, [SPECIAL.sub("", t) for t in pos_txt]), metric_summary(name, [SPECIAL.sub("", t) for t in neg_txt])
        strength = mp["frac_showing"] - mn["frac_showing"]
        rows.append(dict(name=name, outcome=OUTCOME[name], G=G, G_k3=alt[3], G_k30=alt[30], G_bigram=G_bi, jaccard=J,
                         ttr_ratio=ttr, strength=strength, show_pos=mp["frac_showing"], show_neg=mn["frac_showing"],
                         norm=norm, norm_layer=nl, length=st.mean(map(len, ids)),
                         top=[(tok.decode([t]), round(g, 3), round(dfp[t], 3), round(dfn.get(t, 0.0), 3)) for g, t in top]))
        print(f"{name:15s} out {OUTCOME[name]} G {G:.3f} strength {strength:+.2f} len {rows[-1]['length']:.0f}", flush=True)

    def A(key, subset=None):
        rs = [r for r in rows if subset is None or subset(r)]
        return auc([r[key] for r in rs], [r["outcome"] for r in rs]), len(rs), sum(r["outcome"] for r in rs)

    res = {}
    res["primary_all"] = A("G")
    res["primary_nolang"] = A("G", lambda r: r["name"] not in LANGS)
    res["no_fr_de"] = A("G", lambda r: r["name"] not in {"french", "german"})
    res["no_something_else"] = A("G", lambda r: r["name"] not in SOMETHING_ELSE)
    med = st.median(r["strength"] for r in rows)
    res["upper_strength_half"] = A("G", lambda r: r["strength"] >= med)
    res["strength_median"] = med
    for key in ("strength", "norm", "length", "G_k3", "G_k30", "G_bigram", "jaccard", "ttr_ratio"):
        res[f"auc_{key}"] = A(key)
    for key in ("strength", "norm", "length"):
        res[f"spearman_G_{key}"] = spearman([r["G"] for r in rows], [r[key] for r in rows])
    a_all, a_nl = res["primary_all"][0], res["primary_nolang"][0]
    if a_all >= 0.80 and a_nl >= 0.75:
        verdict = "SUPPORTED"
    elif a_all >= 0.80:
        verdict = "LANGUAGE-DRIVEN"
    elif a_all < 0.65:
        verdict = "NOT SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
    strength_attr = a_all >= 0.80 and res["upper_strength_half"][0] < 0.65
    res["verdict"], res["strength_attributed"] = verdict, strength_attr
    os.makedirs("runs", exist_ok=True)
    json.dump(dict(rows=rows, results=res), open("runs/phase8_overlap.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
