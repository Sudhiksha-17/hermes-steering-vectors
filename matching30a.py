"""Phase 30a measure (PHASE30A_SPEC.md §4.3, §5; choices PHASE30A_AMENDMENTS.md H9-H10).

A thin layer over matching29 (the frozen Phase 29 pipeline: bge-m3, character n-grams, balanced combined
representation, logistic regression C = 0.1, cluster bootstrap by question). Nothing in the features or the classifier
changes. Only the number of folds is a parameter (4 for the strength rule, 5 for screening), set at the start of every
job because matching29 reads it as a module constant. No permutation tests (spec §5).

Row order of every comparison: rows 0..n-1 are the reference condition's replies (label 0), rows n..2n-1 the other
condition's replies to the same questions (label 1).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import re

import numpy as np

import matching29 as M

REP = "comb"                                            # H9-H10: the combined representation decides
N_BOOT = 1000                                           # §5


def fold_of(nq, seed, n_folds):
    M.N_FOLDS = n_folds
    return M.fold_of(nq, seed)


def compare(texts, emb, fold, n_folds, B):
    """One comparison on the combined representation: out-of-fold AUC, 90% interval, scores (no permutations)."""
    M.N_FOLDS = n_folds
    r = M.run_lr(texts, emb, fold, REP, B, 0, n_perm=0)
    return dict(auc=r["auc"], ci90=r["ci90"], ci95=r["ci95"], scores=r["scores"],
                n_features=[f["n_features"] for f in r["fold_info"]],
                char_weight=[f.get("char_weight") for f in r["fold_info"]])


def assoc(cos_x, cos_ref, B):
    """Label association (H9): mean over questions of cos(reply_x, label) - cos(reply_ref, label), paired by question,
    with the 90% interval over the cluster-bootstrap resamples B."""
    d = np.asarray(cos_x, dtype=np.float64) - np.asarray(cos_ref, dtype=np.float64)
    bs = np.array([d[q].mean() for q in B])
    return dict(point=float(d.mean()), ci90=M.pct(bs, 5, 95))


# ---------------------------------------------------------------- key terms (H9)
FRAMING = {"term", "terms", "related", "reference", "references", "phrase", "phrases", "word", "words", "mention",
           "mentions", "content", "concept", "concepts", "context", "contexts", "use", "uses", "usage", "including",
           "particularly", "specific", "various", "involving", "associated", "indicating", "describing", "expression",
           "expressions", "instance", "instances", "discussion", "discussions", "element", "elements", "type", "types",
           "form", "forms", "aspect", "aspects"}


def _stop():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return set(ENGLISH_STOP_WORDS) | FRAMING


def stem(w):
    if w.endswith("ies"):
        return w[:-3]
    if w.endswith("es") and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def key_terms(label):
    stop = _stop()
    ws = re.findall(r"[a-z]+", label.lower())
    out = []
    for w in ws:
        if len(w) >= 3 and w not in stop:
            s = stem(w)
            if s not in out:
                out.append(s)
    return out


def term_regex(terms):
    if not terms:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\w*", re.IGNORECASE)


def contains(texts, rx):
    if rx is None:
        return [False] * len(texts)
    return [bool(rx.search(t)) for t in texts]


def strip_terms(texts, rx):
    if rx is None:
        return list(texts)
    return [re.sub(r"\s+", " ", rx.sub("", t)).strip() for t in texts]
