"""Phase 29 matching measure: paired classifier two-sample test (PHASE29_SPEC.md §5-§6; choices PHASE29_AMENDMENTS.md G<n>).

Phase 28's measure (matching28.py) with one change, frozen in the amendments before any Phase 29 data existed (G8):
the combined representation balances its two blocks. Each block is standardised inside the training fold, then the
character block is multiplied by sqrt(d_embedding / d_character) so that both blocks contribute the same total variance.
The bge-m3 and character representations are exactly Phase 28's.

A comparison of conditions X (label 0, the reference: TA or SA) and Y (label 1) on the same n questions has 2n rows:
row q is X's reply to question q, row n+q is Y's reply to question q. Everything that splits or resamples data does so
by question: the 5 folds (G9), the cluster bootstrap (G10) and the within-question label swaps of the permutation test
(G11). CPU only. Pure functions of (texts, embeddings, fold assignment, seeds); no global state.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- config (amendments G8-G13)
REPS = ["emb", "char", "comb"]                         # §5: bge-m3, character n-grams, combined
C_REG, LR_MAX_ITER = 0.1, 3000                         # G9: Phase 28's fixed L2 strength (F7), never tuned
NGRAM, MIN_DF, MAX_FEAT = (1, 4), 5, 20000             # G8: Phase 28's character n-grams (F5), case kept
N_FOLDS = 5                                            # §5
N_BOOT, N_PERM = 2000, 500                             # §5
BALANCE = True                                         # G8: the frozen combined pipeline (False = Phase 28's combined)


def fold_of(nq, seed):
    """G9: question -> fold (0..4), a fixed random balanced assignment shared by every comparison."""
    p = np.random.default_rng(seed).permutation(nq)
    f = np.empty(nq, dtype=int)
    f[p] = np.arange(nq) % N_FOLDS
    return f


def boot_matrix(nq, seed, n=N_BOOT):
    """G10: n resamples of the question indices (with replacement), shared by every comparison of a domain, so that
    differences of AUCs are computed on the identical resampled multiset of questions."""
    return np.random.default_rng(seed).integers(0, nq, size=(n, nq))


def fold_features(texts, emb, fold, rep, balance=BALANCE):
    """texts: 2n strings, emb: [2n, d] array (rows in comparison order; each row already L2-normalised, G7).
    Returns per fold (train rows, test rows, X_train, X_test, info). Every fitted transform (scalers, n-gram
    vocabulary, idf) sees the training rows only (G8)."""
    n = len(texts) // 2
    qf = np.concatenate([fold, fold])
    out = []
    for f in range(N_FOLDS):
        tr, te = np.where(qf != f)[0], np.where(qf == f)[0]
        ptr, pte, info = [], [], {}
        if rep in ("emb", "comb"):
            sc = StandardScaler().fit(emb[tr])
            a, b = sc.transform(emb[tr]).astype(np.float32), sc.transform(emb[te]).astype(np.float32)
            info["d_emb"] = int((sc.var_ > 0).sum())
            ptr.append(sp.csr_matrix(a) if rep == "comb" else a)
            pte.append(sp.csr_matrix(b) if rep == "comb" else b)
        if rep in ("char", "comb"):
            v = TfidfVectorizer(analyzer="char", ngram_range=NGRAM, lowercase=False, min_df=MIN_DF,
                                max_features=MAX_FEAT, sublinear_tf=True, norm="l2", dtype=np.float32)
            a = v.fit_transform([texts[i] for i in tr])
            b = v.transform([texts[i] for i in te])
            sc = StandardScaler(with_mean=False).fit(a)      # unit variance; centring would densify (G8)
            a, b = sc.transform(a).tocsr(), sc.transform(b).tocsr()
            info["d_char"] = int((sc.var_ > 0).sum())
            if rep == "comb" and balance:
                w = float(np.sqrt(info["d_emb"] / info["d_char"]))
                info["char_weight"] = w
                a, b = (a * w).tocsr(), (b * w).tocsr()
            ptr.append(a)
            pte.append(b)
        Xtr = ptr[0] if len(ptr) == 1 else sp.hstack(ptr).tocsr()
        Xte = pte[0] if len(pte) == 1 else sp.hstack(pte).tocsr()
        info["n_features"] = int(Xtr.shape[1])
        out.append((tr, te, Xtr, Xte, info))
    assert n * 2 == len(texts)
    return out


def oof(F, y):
    """Out-of-fold decision scores for labels y (one logistic-regression fit per fold, G9)."""
    s = np.empty(len(y), dtype=np.float64)
    for tr, te, Xtr, Xte, _ in F:
        m = LogisticRegression(alpha=1.0 / C_REG, max_iter=LR_MAX_ITER, solver="lbfgs")   # alpha = 1/C (sklearn 1.10)
        m.fit(Xtr, y[tr])
        s[te] = m.decision_function(Xte)
    return s


def base_labels(n):
    return np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]


def auc(y, s):
    return float(roc_auc_score(y, s))


def boot_aucs(s, B):
    """G10: AUC of the out-of-fold scores on each cluster-bootstrap resample of questions. A question drawn k times
    contributes both of its replies k times (multiplicity kept; nothing deduplicated)."""
    s = np.asarray(s, dtype=np.float64)
    n = len(s) // 2
    y = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    out = np.empty(len(B))
    for b, qs in enumerate(B):
        out[b] = roc_auc_score(y, s[np.r_[qs, n + qs]])
    return out


def pct(x, lo, hi):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    if not len(x):
        return [None, None]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def perm_labels(n, rng):
    """G11: within each question, swap the two labels with probability 1/2."""
    sw = rng.integers(0, 2, size=n)
    return np.r_[sw, 1 - sw]


def run_lr(texts, emb, fold, rep, B, perm_seed, n_perm=N_PERM, balance=BALANCE):
    """One comparison in one representation: observed out-of-fold AUC, bootstrap intervals, permutation p-value.
    A label swap keeps every question's two replies in the same fold, so the fold features do not depend on the labels:
    they are built once and only the classifier is refitted per permutation (as Phase 28, F9)."""
    n = len(texts) // 2
    F = fold_features(texts, emb, fold, rep, balance=balance)
    y = base_labels(n)
    s = oof(F, y)
    a = auc(y, s)
    ba = boot_aucs(s, B)
    rng = np.random.default_rng(perm_seed)
    perms = []
    for _ in range(n_perm):
        yp = perm_labels(n, rng)
        perms.append(auc(yp, oof(F, yp)))
    perms = np.asarray(perms)
    return dict(auc=a, ci90=pct(ba, 5, 95), ci95=pct(ba, 2.5, 97.5), boot_sd=float(ba.std()),
                p_perm=float((1 + (perms >= a).sum()) / (1 + n_perm)) if n_perm else None, n_perm=n_perm,
                perm_mean=float(perms.mean()) if n_perm else None,
                perm_q95=float(np.percentile(perms, 95)) if n_perm else None,
                fold_info=[f[4] for f in F], scores=[float(x) for x in s])


def norm_score(s_x, s_same, s_none, B):
    """§6: (AUC(X) - AUC(same)) / (AUC(U) - AUC(same)), point and 90% interval over the same resamples (paired, G12).
    Resamples whose denominator is not positive are dropped and counted. Also returns the per-resample values."""
    y = base_labels(len(s_x) // 2)
    ax, a0, a1 = auc(y, s_x), auc(y, s_same), auc(y, s_none)
    point = (ax - a0) / (a1 - a0) if a1 - a0 > 0 else None
    bx, b0, b1 = boot_aucs(s_x, B), boot_aucs(s_same, B), boot_aucs(s_none, B)
    d = b1 - b0
    ok = d > 0
    r = np.full(len(B), np.nan)
    r[ok] = (bx[ok] - b0[ok]) / d[ok]
    return dict(point=point, ci90=pct(r[ok], 5, 95), n_dropped=int((~ok).sum())), r


def paired_diff(s_x, s_m, B):
    """§6, G13: ΔM = AUC(X) - AUC(M), both against the same reference, with the 90% interval of the difference over the
    identical resampled multisets of questions."""
    y = base_labels(len(s_x) // 2)
    point = auc(y, s_x) - auc(y, s_m)
    d = boot_aucs(s_x, B) - boot_aucs(s_m, B)
    return dict(point=point, ci90=pct(d, 5, 95))
