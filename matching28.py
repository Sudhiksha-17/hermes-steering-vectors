"""Phase 28 matching measure: paired classifier two-sample test (PHASE28_SPEC.md §6-§7; choices PHASE28_AMENDMENTS.md F<n>).

A comparison of conditions X (label 0, the reference: TA or SA) and Y (label 1) on the same n questions has 2n rows:
row q is X's reply to question q, row n+q is Y's reply to question q. Everything that splits or resamples data does so
by question: the 5 folds (F6), the cluster bootstrap (F8) and the within-question label swaps of the permutation test (F9).

CPU only. Pure functions of (texts, embeddings, fold assignment, seeds); no global state.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- config (amendments F5-F12)
REPS = ["emb", "char", "comb"]                         # §6.2: bge-m3, character n-grams, the two concatenated
C_REG, LR_MAX_ITER = 0.1, 3000                         # F7: one fixed L2 strength for every comparison and representation
NGRAM, MIN_DF, MAX_FEAT = (1, 4), 5, 20000             # F5: char 1-4 grams, case kept, fitted inside each training fold
N_FOLDS = 5                                            # §6.3
N_BOOT, N_PERM = 2000, 500                             # §6.4
HGB_MAX_FEAT = 1000                                    # F11: the HGB's n-gram vocabulary (the 1,000 most frequent in the fold)
HGB = dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0.0,
           early_stopping=False, random_state=0)       # F11 (§6.5 nonlinear check; never decides anything)
MAUVE_RUNS, MAUVE_SCALING = 5, 5                       # F12


def fold_of(nq, seed):
    """F6: question -> fold (0..4), a fixed random balanced assignment shared by every comparison."""
    p = np.random.default_rng(seed).permutation(nq)
    f = np.empty(nq, dtype=int)
    f[p] = np.arange(nq) % N_FOLDS
    return f


def boot_matrix(nq, seed, n=N_BOOT):
    """F8: n resamples of the question indices (with replacement), shared by every comparison of a domain so that
    differences and ratios of AUCs are paired."""
    return np.random.default_rng(seed).integers(0, nq, size=(n, nq))


def fold_features(texts, emb, fold, rep, max_feat=MAX_FEAT):
    """texts: 2n strings, emb: [2n, d] array (rows in comparison order). Returns per fold (train rows, test rows,
    X_train, X_test). Every fitted transform (scaler, n-gram vocabulary, idf) sees the training rows only (F5)."""
    n = len(texts) // 2
    qf = np.concatenate([fold, fold])
    out = []
    for f in range(N_FOLDS):
        tr, te = np.where(qf != f)[0], np.where(qf == f)[0]
        ptr, pte = [], []
        if rep in ("emb", "comb"):
            sc = StandardScaler().fit(emb[tr])
            ptr.append(sp.csr_matrix(sc.transform(emb[tr]).astype(np.float32)) if rep == "comb" else sc.transform(emb[tr]))
            pte.append(sp.csr_matrix(sc.transform(emb[te]).astype(np.float32)) if rep == "comb" else sc.transform(emb[te]))
        if rep in ("char", "comb"):
            v = TfidfVectorizer(analyzer="char", ngram_range=NGRAM, lowercase=False, min_df=MIN_DF,
                                max_features=max_feat, sublinear_tf=True, dtype=np.float32)
            a = v.fit_transform([texts[i] for i in tr])
            b = v.transform([texts[i] for i in te])
            sc = StandardScaler(with_mean=False).fit(a)
            ptr.append(sc.transform(a).tocsr())
            pte.append(sc.transform(b).tocsr())
        Xtr = ptr[0] if len(ptr) == 1 else sp.hstack(ptr).tocsr()
        Xte = pte[0] if len(pte) == 1 else sp.hstack(pte).tocsr()
        out.append((tr, te, Xtr, Xte))
    assert n * 2 == len(texts)
    return out


def oof(F, y, model="lr"):
    """Out-of-fold decision scores for labels y (one fit per fold)."""
    s = np.empty(len(y), dtype=np.float64)
    for tr, te, Xtr, Xte in F:
        if model == "lr":
            m = LogisticRegression(alpha=1.0 / C_REG, max_iter=LR_MAX_ITER, solver="lbfgs")   # alpha = 1/C (sklearn 1.10)
            m.fit(Xtr, y[tr])
            s[te] = m.decision_function(Xte)
        else:
            a = Xtr.toarray() if sp.issparse(Xtr) else Xtr
            b = Xte.toarray() if sp.issparse(Xte) else Xte
            m = HistGradientBoostingClassifier(**HGB).fit(a, y[tr])
            s[te] = m.predict_proba(b)[:, 1]
    return s


def base_labels(n):
    return np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]


def auc(y, s):
    return float(roc_auc_score(y, s))


def boot_aucs(s, B):
    """F8: AUC of the out-of-fold scores on each cluster-bootstrap resample of questions."""
    n = len(s) // 2
    out = np.empty(len(B))
    for b, qs in enumerate(B):
        idx = np.r_[qs, n + qs]
        y = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
        out[b] = roc_auc_score(y, s[idx])
    return out


def pct(x, lo, hi):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    if not len(x):
        return [None, None]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def perm_labels(n, rng):
    """F9: within each question, swap the two labels with probability 1/2."""
    sw = rng.integers(0, 2, size=n)
    return np.r_[sw, 1 - sw]


def run_lr(texts, emb, fold, rep, B, perm_seed, n_perm=N_PERM):
    """One comparison in one representation: observed out-of-fold AUC, bootstrap intervals, permutation p-value.
    The fold features do not depend on the labels (a label swap keeps every question's two replies in the same fold),
    so they are built once and only the classifier is refitted per permutation."""
    n = len(texts) // 2
    F = fold_features(texts, emb, fold, rep)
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
                p_perm=float((1 + (perms >= a).sum()) / (1 + n_perm)), n_perm=n_perm,
                perm_mean=float(perms.mean()) if n_perm else None,
                perm_q95=float(np.percentile(perms, 95)) if n_perm else None,
                n_features=[int(f[2].shape[1]) for f in F], scores=[float(x) for x in s])


def run_hgb(texts, emb, fold, B):
    """F11: the nonlinear sensitivity check on the combined representation (no permutations)."""
    n = len(texts) // 2
    F = fold_features(texts, emb, fold, "comb", max_feat=HGB_MAX_FEAT)
    y = base_labels(n)
    s = oof(F, y, model="hgb")
    ba = boot_aucs(s, B)
    return dict(auc=auc(y, s), ci90=pct(ba, 5, 95), scores=[float(x) for x in s])


def norm_score(s_x, s_same, s_none, B):
    """§7: (AUC(ref vs X) - AUC(ref vs same)) / (AUC(ref vs none) - AUC(ref vs same)), point and 90% interval over the
    same bootstrap resamples (paired, F10). Resamples whose denominator is not positive are dropped and counted."""
    y = base_labels(len(s_x) // 2)
    ax, a0, a1 = auc(y, s_x), auc(y, s_same), auc(y, s_none)
    point = (ax - a0) / (a1 - a0) if a1 - a0 > 0 else None
    bx, b0, b1 = boot_aucs(np.asarray(s_x), B), boot_aucs(np.asarray(s_same), B), boot_aucs(np.asarray(s_none), B)
    d = b1 - b0
    ok = d > 0
    r = (bx[ok] - b0[ok]) / d[ok]
    return dict(point=point, ci90=pct(r, 5, 95), n_dropped=int((~ok).sum()))


def mauve_runs(ex, ey, seed):
    """F12: MAUVE on bge-m3 embeddings: the full sample, then MAUVE_RUNS paired resamples of questions."""
    import mauve
    full = float(mauve.compute_mauve(p_features=ex, q_features=ey, device_id=-1, verbose=False, seed=seed,
                                     mauve_scaling_factor=MAUVE_SCALING).mauve)
    rng = np.random.default_rng(seed)
    runs = []
    for r in range(MAUVE_RUNS):
        q = rng.integers(0, len(ex), size=len(ex))
        runs.append(float(mauve.compute_mauve(p_features=ex[q], q_features=ey[q], device_id=-1, verbose=False,
                                              seed=seed + 1 + r, mauve_scaling_factor=MAUVE_SCALING).mauve))
    return dict(full=full, runs=runs, mean=float(np.mean(runs)), sd=float(np.std(runs, ddof=1)),
                min=float(np.min(runs)), max=float(np.max(runs)))
