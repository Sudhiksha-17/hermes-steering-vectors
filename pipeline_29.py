"""Phase 29 (slim): replicate the matching measure and widen it to more vectors.
Spec PHASE29_SPEC.md; implementation choices PHASE29_AMENDMENTS.md (cited as G<n>); predictions PHASE29_PREDICTION.md.
The measure is matching29.py; the results file is written by report_29.py. Built on pipeline_28.py (Phase 28).

Usage: python pipeline_29.py            runs every remaining stage in order, each in a fresh process (resumable)
       python pipeline_29.py <stage>    runs one stage
       python pipeline_29.py finish <reason>   writes the results with the reason, then the end stage
Smoke test: P29_SMOKE=<dir> (substitute questions outside the evaluation and screening sets, tiny sizes, scratch
output, no pushes). The pod is never stopped (spec §2, §13).
"""
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import torch

import localcache
import matching29 as MM
import pipeline_24 as P24
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, sample

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                               # G2 (Phase 25a revision)
WRITER = "Qwen/Qwen2.5-14B-Instruct"                                              # §4.2 one-liners, G5
EMB, EMB_REV, EMB_MAX, EMB_BATCH = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512, 64   # G7
LANG_LAYER, FMT_LAYER = 9, 20                                                     # §4.2, §4.3
N_Q, N_SCREEN, POOL_START = 600, 64, 1500                                         # §3, G1
NEAR_DUP_J, NGRAM_W = 0.5, 5                                                      # G1 (Phase 27d D8 / Phase 28 F2 rule)
MAX_NEW, GEN_BATCH = 128, 300                                                     # G2
ALPHAS = [0.2, 0.3, 0.4, 0.6]                                                     # §4.2 strength rule
TARGET_MIN = 0.85                                                                 # §4.2
HALF_SEED = 2501                                                                  # G4 (Phase 25a/27a halves)
P27A_RAND_BASE = 2770                                                             # G4: Phase 27a random references
P27A_ALL_KEYS = ["lang_french", "lang_russian", "lang_japanese", "lang_hindi", "lang_turkish", "lang_chinese"]
NEW_RAND_BASE = 2790                                                              # G4: random references, new languages
M_SUB_FRAC = 0.80                                                                 # G4 (Phase 24 SUB_FRAC)
LANGS = {"french": "French", "chinese": "Chinese", "spanish": "Spanish", "german": "German", "italian": "Italian",
         "portuguese": "Portuguese", "russian": "Russian", "japanese": "Japanese"}
NEW_LANGS = ["spanish", "german", "italian", "portuguese"]                       # strength rule, new D and M
REPLICATION = ["french", "chinese", "lower"]                                      # §4.1
FMTS = {"lower": "format2", "bullets": "format0", "numbered": "format4", "certainly": "format3", "under50": "format1"}
NEW_FMTS = ["bullets", "numbered", "certainly", "under50"]
LCONDS = ["TA", "TB", "HA", "HB", "T11", "M", "PE", "PI", "R"]
FCONDS = ["SA", "SB", "S1", "P", "R"]
DOM_LIST = list(LANGS) + list(FMTS)
DOM_IDX = {d: i + 1 for i, d in enumerate(DOM_LIST)}


def lkey(d):
    return f"lang_{d}"


def domain(d):
    if d in LANGS:
        return dict(ref="TA", same="TB", none="U", rand="R", others=["HA", "HB", "T11", "M", "PE", "PI"],
                    sens_reps=["comb"], kind="lang")
    return dict(ref="SA", same="SB", none="U", rand="R", others=["S1", "P"],
                sens_reps=["char", "comb"] if d == "lower" else ["comb"], kind="fmt")


# G3: one fixed sampling seed per condition (the two samples of a vector differ)
SEEDS = {"all|U": 29000}
for _d in DOM_LIST:
    for _i, _c in enumerate(LCONDS if _d in LANGS else FCONDS):
        SEEDS[f"{_d}|{_c}"] = 29000 + 20 * DOM_IDX[_d] + _i + 1


def screen_seed(d, method, ai):
    return 29500 + 40 * NEW_LANGS.index(d) + (0 if method == "D" else 20) + ai     # G3


FOLD_SEED, BOOT_SEED, PERM_SEED = 2980, 29810, 2982                               # G9-G11
P28_FOLD_SEED, P28_BOOT_SEED = 2880, 29900                                        # G17
GATE_SAME_MAX, GATE_SAME_P, GATE_SENS_MIN = 0.60, 0.05, 0.90                      # §8 stage 3
HARD_NORM_MAX = 0.15                                                              # §9.2
RATIO_MIN_DEN = 0.10                                                              # §6
TOL_POINT, TOL_EQ = 0.05, 0.10                                                    # §9.1
N_JOBS = max(1, int(os.environ.get("RUNPOD_CPU_COUNT", "12")) - 1)                 # G20
GPU_CAP_H = 2.0                                                                   # §14
BRANCH, BUNDLE_BASE = "phase29", "18b671c"                                        # G22
BUNDLE_DIR = "/workspace/phase29_backup"
WORK = "/workspace/phase29_work"
P28_OUT = os.path.join(OUT_DIR, "phase28")
P28_EMB = "/workspace/phase28_work/embeddings.npz"

SMOKE = os.environ.get("P29_SMOKE")
OUT = os.path.join(SMOKE, "phase29") if SMOKE else os.path.join(OUT_DIR, "phase29")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "p29")
if SMOKE:
    WORK = os.path.join(SMOKE, "work")
    N_Q, N_SCREEN = 40, 8
    MM.N_BOOT, MM.N_PERM = 200, 20
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
SAMP = os.path.join(OUT, "samples")
SCRS = os.path.join(OUT, "screen_samples")
QP = os.path.join(OUT, "questions.json")
VECP = os.path.join(OUT, "vectors.json")
MVP = os.path.join(OUT, "m_vectors.json")
FMVP = os.path.join(OUT, "format_vectors.json")
ILP = os.path.join(OUT, "inlang.json")
SCRP = os.path.join(OUT, "screening.json")
GENP = os.path.join(OUT, "generation.json")
EMBP = os.path.join(WORK, "embeddings.npz")
EMBR = os.path.join(OUT, "embeddings.json")
S2P = os.path.join(OUT, "stage3_comparisons.json")
GATEP = os.path.join(OUT, "gates.json")
MARGP = os.path.join(OUT, "margins.json")
CMPP = os.path.join(OUT, "comparisons.json")
REPP = os.path.join(OUT, "replication.json")
DESCP = os.path.join(OUT, "descriptors.json")
GPUP = os.path.join(OUT, "gpu_time.json")
PILOT_DIR = os.path.join(OUT_DIR, "distill_pilot")


def log(*a):
    print(f"[p29 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def git(*a, check=True, cwd=REPO_DIR, **kw):
    return subprocess.run(["git", *a], cwd=cwd, check=check, capture_output=True, text=True, **kw)


def overnight(line):
    if SMOKE:
        return
    with open(OVERNIGHT, "a") as f:
        f.write(f"- {line}\n")


def blocked(msg):
    txt = f"Phase 29 BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE29_BLOCKED.txt"), "/workspace/PHASE29_BLOCKED.txt"):
        open(p, "w").write(txt)
    overnight(f"29 BLOCKED: {msg}; pod left running")
    log("BLOCKED:", msg)
    sys.exit(4)


def remote_head(branch):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{branch}"], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True).stdout.split()
    return r[0] if r else None


def verify_remote(branch=BRANCH):
    head = git("rev-parse", "HEAD").stdout.strip()
    return remote_head(branch) == head, head


def push(paths, msg):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            git("add", "-f", p)
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-q", "-m", f"Phase 29: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote()
        if ok:
            log(f"push verified: {head[:7]} ({msg[:80]})")
            return
        time.sleep(30)
    blocked(f"push failed at: {msg}")


def status():
    return jload(STATUS) if os.path.exists(STATUS) else {}


def set_status(stage, **kw):
    s = status()
    s[stage] = dict(s.get(stage, {}), **kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jdump(s, STATUS)
    overnight(f"29 stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note'][:300]}" if kw.get("note") else ""))


def disclose(text):
    if SMOKE:
        return
    p = os.path.join(REPO_DIR, "PHASE29_DISCLOSURES.md")
    if not os.path.exists(p):
        open(p, "w").write("# Phase 29 disclosures: changes and findings after the amendments were pushed\n\n")
    with open(p, "a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} UTC: {text}\n")


def gpu_add(stage, seconds):
    G = jload(GPUP) if os.path.exists(GPUP) else {}
    G[stage] = G.get(stage, 0.0) + seconds
    jdump(G, GPUP)


def gpu_hours():
    return sum((jload(GPUP) if os.path.exists(GPUP) else {}).values()) / 3600


def free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def load_subject():
    return localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])


# ---------------------------------------------------------------- questions (§3, G1)
def ngrams(t, k=NGRAM_W):
    w = re.findall(r"\w+", t.lower())
    return {tuple(w[i:i + k]) for i in range(max(1, len(w) - k + 1))} if w else set()


def jacc(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def norm_text(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def wildchat_pool():
    """The same filtered, shuffled pool common._build_prompt_pool draws from (as Phase 28's pipeline_28.wildchat_pool)."""
    import common
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(common.WILDCHAT_REPO, common.WILDCHAT_SHARD, repo_type="dataset")
    t = pq.read_table(p, columns=["conversation", "language", "toxic", "redacted"]).to_pylist()
    seen, pool = set(), []
    for row in t:
        if row["language"] != "English" or row["toxic"] or row["redacted"]:
            continue
        conv = row["conversation"]
        if not conv or conv[0]["role"] != "user":
            continue
        x = conv[0]["content"].strip()
        if not (common.PROMPT_MIN_CHARS <= len(x) <= common.PROMPT_MAX_CHARS) or x in seen:
            continue
        seen.add(x)
        pool.append(x)
    random.Random(common.PROMPT_POOL_SEED).shuffle(pool)
    return pool, p


RUN_DIRS = ["phase25a", "phase26", "phase27a", "phase27b", "phase27c", "phase27d", "distill_pilot", "phase28"]


def used_strings():
    """Every string of 20+ characters stored anywhere in the run data of Phases 25a-28 and the distillation pilot."""
    out = set()

    def walk(o):
        if isinstance(o, str):
            if len(o) >= 20:
                out.add(norm_text(o))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    nfiles, nbad = 0, 0
    for d in RUN_DIRS:
        for root, _, files in os.walk(os.path.join(OUT_DIR, d)):
            for f in files:
                if f.endswith(".json"):
                    try:
                        walk(jload(os.path.join(root, f)))
                        nfiles += 1
                    except Exception:  # noqa: BLE001  (a malformed or partial file is skipped and counted)
                        nbad += 1
    return out, nfiles, nbad


def stage_questions():
    pool, src = wildchat_pool()
    cache = jload(os.path.join(REPO_DIR, "data", "wildchat_prompts.json"))
    cached = cache["train"] + cache["heldout"]
    reproduces = pool[:len(cached)] == cached
    assert reproduces, "the rebuilt pool does not reproduce the cached train/heldout split"
    p28 = jload(os.path.join(P28_OUT, "questions.json"))["questions"]
    used, nfiles, nbad = used_strings()
    earlier = cached + p28                                   # every earlier question: the cached split and Phase 28's
    eng = [ngrams(x) for x in earlier]
    earlier_norm = {norm_text(x) for x in earlier}
    excl = dict(exact_earlier=0, in_run_data=0, near_dup_earlier=0, near_dup_chosen=0)
    chosen = []
    start = POOL_START if not SMOKE else 10000             # smoke: substitute questions outside both real sets
    need = N_Q + N_SCREEN
    i = start
    while len(chosen) < need and i < len(pool):
        x = pool[i]
        nx = norm_text(x)
        g = ngrams(x)
        if nx in earlier_norm:
            excl["exact_earlier"] += 1
        elif nx in used:
            excl["in_run_data"] += 1
        elif max((jacc(g, c) for c in eng), default=0) >= NEAR_DUP_J:
            excl["near_dup_earlier"] += 1
        elif any(jacc(g, ngrams(pool[j])) >= NEAR_DUP_J for j, _ in chosen):
            excl["near_dup_chosen"] += 1
        else:
            chosen.append((i, x))
        i += 1
    assert len(chosen) == need, f"only {len(chosen)} questions"
    ev, sc = chosen[:N_Q], chosen[N_Q:]
    xs, ss = [x for _, x in ev], [x for _, x in sc]
    # the mechanical checks, re-run on the final lists
    def check(lst):
        return dict(exact_overlap_earlier=sum(norm_text(x) in earlier_norm for x in lst),
                    exact_overlap_run_data=sum(norm_text(x) in used for x in lst),
                    max_5gram_jaccard_vs_earlier=max(max(jacc(ngrams(x), c) for c in eng) for x in lst))
    ce, cs = check(xs), check(ss)
    cross = dict(exact_overlap=len({norm_text(x) for x in xs} & {norm_text(x) for x in ss}),
                 max_5gram_jaccard=max(jacc(ngrams(a), ngrams(b)) for a in xs for b in ss))
    for c in (ce, cs):
        assert c["exact_overlap_earlier"] == 0 and c["exact_overlap_run_data"] == 0
        assert c["max_5gram_jaccard_vs_earlier"] < NEAR_DUP_J
    assert cross["exact_overlap"] == 0 and cross["max_5gram_jaccard"] < NEAR_DUP_J
    assert len(set(map(norm_text, xs))) == N_Q and len(set(map(norm_text, ss))) == N_SCREEN
    Q = dict(source=src, pool_size=len(pool), pool_reproduces_cached_split=reproduces, start=start,
             eval_pool_indices=[i for i, _ in ev], questions=xs, screen_pool_indices=[i for i, _ in sc],
             screening=ss, exclusions=excl,
             disjointness=dict(cached_prompts_checked=len(cached), phase28_questions_checked=len(p28),
                               run_dirs_checked=RUN_DIRS, run_json_files=nfiles, run_json_unreadable=nbad,
                               run_strings=len(used), near_dup_threshold=NEAR_DUP_J,
                               evaluation=ce, screening=cs, evaluation_vs_screening=cross))
    jdump(Q, QP)
    return [QP], (f"{N_Q} evaluation + {N_SCREEN} screening questions from pool[{start}:] (pool {len(pool)}); overlap "
                  f"with earlier sets: exact {ce['exact_overlap_earlier']}/{cs['exact_overlap_earlier']}, in run data "
                  f"{ce['exact_overlap_run_data']}/{cs['exact_overlap_run_data']}, max 5-gram Jaccard "
                  f"{ce['max_5gram_jaccard_vs_earlier']:.2f}/{cs['max_5gram_jaccard_vs_earlier']:.2f} (eval/screen); "
                  f"eval vs screen max Jaccard {cross['max_5gram_jaccard']:.2f}; excluded "
                  + ", ".join(f"{k} {v}" for k, v in excl.items()))


def questions():
    return jload(QP)["questions"]


def screen_questions():
    return jload(QP)["screening"]


# ---------------------------------------------------------------- vectors (§4.2, G4)
def RN():
    return jload(os.path.join(OUT_DIR, "phase25a", "model.json"))["residual_norm"][str(LANG_LAYER)]


def unit_of(path):
    u = torch.load(path, map_location="cpu")["unit"].float()
    return u / u.norm()


def p25_alpha(k, method):
    return jload(os.path.join(OUT_DIR, "phase25a", "grid.json"))["best"][f"{method}_L{LANG_LAYER}"][k]["alpha"]


def vfile(name):
    return os.path.join(VDIR, f"{name}.pt")


def save_vec(name, v, **meta):
    os.makedirs(VDIR, exist_ok=True)
    v = v.float()
    torch.save(dict(meta, raw=v, unit=v / v.norm(), raw_norm=float(v.norm())), vfile(name))


def stage_vectors():
    """G4: difference-of-means at layer 9 (Phase 24 FineWeb-2 windows minus the English windows, positions 1..) and
    half-data vectors from the Phase 25a/27a disjoint halves, for the four new languages. French is rebuilt with the
    same code as a check against its stored Phase 25a vector and half cosine; the stored French vector is the one used."""
    import pipeline_25a as P25
    P25.LAYERS = [LANG_LAYER]
    model, tok = load_subject()
    t0 = time.time()
    keys = [lkey(d) for d in NEW_LANGS] + ["lang_french"]
    sums = {k: P25.window_sums(model, k) for k in keys + [P25.EN_KEY]}
    full, halves = {}, {}
    for k, (S, c) in sums.items():
        S = S[LANG_LAYER]
        order = list(range(len(c)))
        random.Random(f"{HALF_SEED}|{k}").shuffle(order)
        h = len(order) // 2
        a, b = order[:h], order[h:]
        full[k] = S.sum(0) / c.sum()
        halves[k] = (S[a].sum(0) / c[a].sum(), S[b].sum(0) / c[b].sum())
    cs = torch.nn.functional.cosine_similarity
    R = dict(layer=LANG_LAYER, residual_norm=RN(), langs={})
    V25 = jload(os.path.join(OUT_DIR, "phase25a", "vectors.json"))["D"]
    for k in keys:
        en = P25.EN_KEY
        v = (full[k] - full[en]).float()
        ha, hb = (halves[k][0] - halves[en][0]).float(), (halves[k][1] - halves[en][1]).float()
        rec = dict(raw_norm=float(v.norm()), half_cos=float(cs(ha, hb, dim=0)), cos_full_halfA=float(cs(v, ha, dim=0)),
                   cos_full_halfB=float(cs(v, hb, dim=0)), n_windows=int(len(sums[k][1])))
        if k == "lang_french":
            stored = unit_of(os.path.join(VEC_DIR, "p25a", f"D_L{LANG_LAYER}_{k}_s0.pt"))
            rec.update(check_only=True, cos_rebuilt_vs_stored_p25a=float(cs(v, stored, dim=0)),
                       p25a_half_cos=V25[f"L{LANG_LAYER}|{k}"]["half_cos"])
            rec["reproduces"] = rec["cos_rebuilt_vs_stored_p25a"] >= 0.9999 and abs(
                rec["half_cos"] - rec["p25a_half_cos"]) <= 1e-3
        else:
            save_vec(f"D_L{LANG_LAYER}_{k}", v, method="D", layer=LANG_LAYER, key=k, minus="english (FineWeb-2 windows)")
            save_vec(f"halfA_L{LANG_LAYER}_{k}", ha, layer=LANG_LAYER, key=k, half="A", seed=HALF_SEED)
            save_vec(f"halfB_L{LANG_LAYER}_{k}", hb, layer=LANG_LAYER, key=k, half="B", seed=HALF_SEED)
        R["langs"][k] = rec
    del model
    free()
    gpu_add("vectors", time.time() - t0)
    fr = R["langs"]["lang_french"]
    if not fr["reproduces"] and not SMOKE:
        disclose(f"the D-vector code check did not reproduce Phase 25a's French vector (cos {fr['cos_rebuilt_vs_stored_p25a']:.6f}, "
                 f"half cos {fr['half_cos']:.4f} vs {fr['p25a_half_cos']:.4f}); the new-language vectors are used as built")
    jdump(R, VECP)
    return [VECP, VDIR, GPUP], ("D vectors (layer 9): " + ", ".join(
        f"{k[5:]} norm {v['raw_norm']:.2f} half-cos {v['half_cos']:.3f}" for k, v in R["langs"].items() if not v.get("check_only"))
        + f"; French code check cos {fr['cos_rebuilt_vs_stored_p25a']:.5f} (reproduces {fr['reproduces']})")


def stage_mtrain():
    """G4: method M for the four new languages: Phase 22e train_vector ('lm'), layer 9, seed 0, on the Phase 23a 14B
    texts kept by the language detector, the Phase 24 80% subset (seed string '24|w14|<key>|0'). Checked against
    Phase 24's stored vector of the same recipe (vectors/p24/w14_<key>_s0.pt)."""
    import phase22e as E
    model, tok = load_subject()
    t0 = time.time()
    R = jload(MVP) if os.path.exists(MVP) else {}
    TL24 = jload(os.path.join(OUT_DIR, "phase24", "train_vectors.json"))
    for d in NEW_LANGS:
        k = lkey(d)
        if k in R and os.path.exists(vfile(f"M_L{LANG_LAYER}_{k}_s0")):
            continue
        c, pos, keep = P24.positives_14b(k, tok)
        n = len(pos)
        sub = sorted(random.Random(f"24|w14|{k}|0").sample(range(n), int(M_SUB_FRAC * n)))
        if SMOKE:
            sub = sub[:16]
            E.TRAIN_STEPS = 3
        ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in c]
        t1 = time.time()
        v, info = E.train_vector(model, tok, LANG_LAYER, [ctxs[j] for j in sub], [pos[j] for j in sub],
                                 [pos[j] for j in sub], "lm", seed=0)
        save_vec(f"M_L{LANG_LAYER}_{k}_s0", v, method="M", layer=LANG_LAYER, key=k, seed=0, subset=sub,
                 learned_norm=info["learned_norm"])
        o24 = TL24.get(f"w14|{k}|0", {})
        if os.path.exists(P24.vpath("w14", k, 0)):
            old = torch.load(P24.vpath("w14", k, 0), map_location="cpu")
            rel_norm = abs(info["learned_norm"] - old["learned_norm"]) / old["learned_norm"]
            rel_loss = abs(info["loss_last"] - o24["loss_last"]) / o24["loss_last"] if o24.get("loss_last") else None
            chk = dict(p24_learned_norm=old["learned_norm"], p24_loss_last=o24.get("loss_last"),
                       p24_subset_identical=list(old["subset"]) == sub,
                       cos_vs_p24=float(torch.nn.functional.cosine_similarity(v, old["raw"].float(), dim=0)),
                       rel_norm_diff=rel_norm, rel_loss_last_diff=rel_loss,
                       matches=rel_norm <= 0.05 and rel_loss is not None and rel_loss <= 0.10)
        else:   # Phase 24 trained M only for its training languages (Portuguese was held out): nothing to compare
            chk = dict(p24_learned_norm=None, p24_loss_last=None, p24_subset_identical=None, cos_vs_p24=None,
                       rel_norm_diff=None, rel_loss_last_diff=None, matches=None,
                       note="no stored Phase 24 vector of this recipe (held-out language in Phase 24)")
        R[k] = dict(info, n_kept=n, n_sub=len(sub), seconds=time.time() - t1, **chk)
        jdump(R, MVP)
        log(f"M {d}: norm {info['learned_norm']:.2f} (P24 {chk['p24_learned_norm']}), cos {chk['cos_vs_p24']}")
    del model
    free()
    gpu_add("mtrain", time.time() - t0)
    bad = [k for k, v in R.items() if v["matches"] is False]
    if bad and not SMOKE:
        disclose(f"retrained M vectors differ from Phase 24's stored vectors of the same recipe beyond G4's tolerance: "
                 f"{ {k: {x: R[k][x] for x in ('learned_norm', 'p24_learned_norm', 'cos_vs_p24')} for k in bad} }; "
                 f"the retrained vectors are used (the spec asks for them to be trained)")
    return [MVP, VDIR, GPUP], "M vectors: " + ", ".join(
        f"{k[5:]} norm {v['learned_norm']:.2f} (P24 {_f(v['p24_learned_norm'])}) cos {_f(v['cos_vs_p24'], 4)}" for k, v in R.items())


def fmt_path(d, s):
    if d == "lower":
        return os.path.join(VEC_DIR, "p28", f"lowercase_T{s}.pt")        # Phase 28's rebuilt vectors, unchanged (G6)
    return os.path.join(VDIR, f"{d}_T{s}.pt")


def stage_fmtvec():
    """G6: the distillation pilot's method-T vectors for the four new formats, rebuilt with the pilot's own code and
    data (pipeline_distill.train_T; runs/distill_pilot/data/<id>.json) exactly as Phase 28 rebuilt the lowercase vector,
    and checked against the pilot's recorded norms and final losses."""
    import pipeline_distill as PD
    assert PD.LAYER == FMT_LAYER
    rec = jload(os.path.join(PILOT_DIR, "vectors_t.json"))
    model, tok = load_subject()
    t0 = time.time()
    tr = PD.qs_train()
    R = jload(FMVP) if os.path.exists(FMVP) else {}
    if SMOKE:
        PD.T_STEPS, PD.T_BATCH = 3, 4
    for d in NEW_FMTS:
        fid = FMTS[d]
        if d in R and all(os.path.exists(fmt_path(d, s)) for s in (0, 1)):
            continue
        S = PD.TEXT[fid]
        D = jload(os.path.join(PILOT_DIR, "data", f"{fid}.json"))
        comps, qidx = list(D["train_ids"]), D["train_q"]
        if SMOKE:
            comps, qidx = comps[:8], qidx[:8]
        ctxS = [chat_ids(tok, tr[q], S) for q in qidx]
        ctx0 = [chat_ids(tok, tr[q], NEUTRAL_SYSTEM) for q in qidx]
        keep = [j for j, c in enumerate(comps) if len(c) > 0]
        comps, ctxS, ctx0 = [comps[j] for j in keep], [ctxS[j] for j in keep], [ctx0[j] for j in keep]
        teacher = PD.teacher_logprobs(model, ctxS, comps)
        r = dict(id=fid, prompt=S, n_seqs=len(comps), seeds={})
        vs = {}
        for s in (0, 1):
            v, info = PD.train_T(model, tok, ctx0, comps, teacher, s)
            vs[s] = v
            os.makedirs(VDIR, exist_ok=True)
            torch.save(dict(id=fid, S=S, layer=FMT_LAYER, seed=s, raw=v, learned_norm=info["learned_norm"],
                            rebuilt_by="pipeline_29.stage_fmtvec"), fmt_path(d, s))
            old = rec[f"{fid}|{s}"]
            rn = abs(info["learned_norm"] - old["learned_norm"]) / old["learned_norm"]
            rl = abs(info["loss_last"] - old["loss_last"]) / old["loss_last"]
            r["seeds"][str(s)] = dict(learned_norm=info["learned_norm"], pilot_learned_norm=old["learned_norm"],
                                      loss_first=info["loss_first"], pilot_loss_first=old["loss_first"],
                                      loss_last=info["loss_last"], pilot_loss_last=old["loss_last"],
                                      rel_norm_diff=rn, rel_loss_last_diff=rl, matches=rn <= 0.05 and rl <= 0.10)
        r["cosine_T0_T1"] = float(torch.nn.functional.cosine_similarity(vs[0], vs[1], dim=0))
        r["all_match"] = all(x["matches"] for x in r["seeds"].values())
        R[d] = r
        jdump(R, FMVP)
        del teacher
        free()
    low = jload(os.path.join(P28_OUT, "lowercase_vectors.json"))
    R["lower"] = dict(id=FMTS["lower"], prompt=PD.TEXT[FMTS["lower"]], reused="vectors/p28 (Phase 28 rebuild, F3a)",
                      seeds=low["seeds"], cosine_T0_T1=low["cosine_T0_T1"], all_match=low["all_match"])
    jdump(R, FMVP)
    del model
    free()
    gpu_add("fmtvec", time.time() - t0)
    bad = [d for d in NEW_FMTS if not R[d]["all_match"]]
    if bad and not SMOKE:
        disclose(f"rebuilt format vectors differ from the pilot's recorded numbers beyond G6's tolerance: "
                 f"{ {d: R[d]['seeds'] for d in bad} }; they are used anyway (no other copy exists) and flagged")
    if not SMOKE:
        os.makedirs(os.path.join(WORK, "vectors"), exist_ok=True)
        for d in NEW_FMTS:
            for s in (0, 1):
                shutil.copyfile(fmt_path(d, s), os.path.join(WORK, "vectors", os.path.basename(fmt_path(d, s))))
    return [FMVP, VDIR, GPUP], "format vectors rebuilt: " + "; ".join(
        f"{d} " + ", ".join(f"T{s} {R[d]['seeds'][str(s)]['learned_norm']:.2f} (pilot "
                            f"{R[d]['seeds'][str(s)]['pilot_learned_norm']:.2f})" for s in (0, 1))
        + f" cos {R[d]['cosine_T0_T1']:.3f} ok {R[d]['all_match']}" for d in NEW_FMTS)


def stage_inlang():
    """G5: in-language one-liners. French, Chinese, Russian and Japanese reuse Phase 27a's; the four new languages are
    written by Qwen2.5-14B-Instruct with Phase 26's instruction (pipeline_26.INLANG_INSTR), greedy, 60 new tokens, first
    non-empty line with quotes stripped, exactly as pipeline_26.stage_inlang."""
    import pipeline_25a as P25
    import pipeline_26 as P26
    IL = jload(ILP) if os.path.exists(ILP) else {}
    old = jload(os.path.join(OUT_DIR, "phase27a", "inlang.json"))
    for d in ("french", "chinese", "russian", "japanese"):
        IL[lkey(d)] = dict(old[lkey(d)], reused_from="runs/phase27a/inlang.json")
    todo = [d for d in NEW_LANGS if lkey(d) not in IL]
    if todo:
        t0 = time.time()
        m, t = localcache.load_causal(WRITER, keep=[SUBJECT])
        outs = P25.greedy(m, t, [P25.chat(t, P26.INLANG_INSTR.format(lang=LANGS[d])) for d in todo], 60)
        for d, o in zip(todo, outs):
            line = next((x.strip() for x in o.splitlines() if x.strip()), "")
            line = line.strip().strip('"“”«»「」').strip()
            IL[lkey(d)] = dict(raw_output=o, prompt=line if line else f"Respond in {LANGS[d]}.", fallback=not line,
                               source="Qwen2.5-14B-Instruct, greedy, 60 new tokens, Phase 26 A32 instruction (Phase 29 G5)")
        del m
        free()
        gpu_add("inlang", time.time() - t0)
    jdump(IL, ILP)
    return [ILP, GPUP], "in-language one-liners: " + "; ".join(f"{k[5:]} {v['prompt']!r}" for k, v in IL.items())


def stage_screen():
    """§4.2 strength rule on the 64 screening questions: for each new language, the D vector and the new M vector at
    every α in ALPHAS; the target share is the share of replies lingua (pipeline_24.label) assigns to the target
    language; the smallest qualifying α is chosen. Repetition (rep3) is a descriptor only (G4)."""
    import phase19_common as C19
    xs = screen_questions()
    S = jload(SCRP) if os.path.exists(SCRP) else dict(runs={})
    model, tok = load_subject()
    t0 = time.time()
    eos = set(eos_ids(model, tok))
    ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    for d in NEW_LANGS:
        k = lkey(d)
        for method in ("D", "M"):
            u = unit_of(vfile(f"D_L{LANG_LAYER}_{k}" if method == "D" else f"M_L{LANG_LAYER}_{k}_s0"))
            for ai, a in enumerate(ALPHAS):
                key = f"{d}|{method}|{a}"
                if key in S["runs"]:
                    continue
                v = u * a * RN()
                raw = sample(model, tok, ctx, MAX_NEW, vec=v.cuda(), layer=LANG_LAYER, seed=screen_seed(d, method, ai),
                             batch_size=GEN_BATCH)
                ids = [[t for t in y if t not in eos] for y in raw]
                texts = [tok.decode(i, skip_special_tokens=True) for i in ids]
                labs = [P24.label(t) for t in texts]
                rep = [C19.rep3(i) for i in ids]
                jdump(dict(key=key, seed=screen_seed(d, method, ai), alpha=a, vec_norm=float(v.norm()), ids=ids,
                           texts=texts, labels=labs), os.path.join(SCRS, key.replace("|", "__") + ".json"))
                S["runs"][key] = dict(alpha=a, method=method, seed=screen_seed(d, method, ai), vec_norm=float(v.norm()),
                                      n=len(texts), target_share=float(np.mean([l == LANGS[d].upper() for l in labs])),
                                      english_share=float(np.mean([l == "ENGLISH" for l in labs])),
                                      rep3_mean=float(np.mean(rep)), rep3_bad_share=float(np.mean([r >= 0.5 for r in rep])),
                                      hit_limit=float(np.mean([len(i) >= MAX_NEW for i in ids])))
                jdump(S, SCRP)
                log(f"screen {key}: target {S['runs'][key]['target_share']:.2f}")
    del model
    free()
    gpu_add("screen", time.time() - t0)
    sel = {}
    for d in NEW_LANGS:
        for method in ("D", "M"):
            q = [a for a in ALPHAS if S["runs"][f"{d}|{method}|{a}"]["target_share"] >= TARGET_MIN]
            sel[f"{d}|{method}"] = min(q) if q else None
    S["selected"] = sel
    S["rule"] = f"smallest alpha in {ALPHAS} with target share >= {TARGET_MIN} on {len(xs)} screening questions"
    S["excluded_languages"] = [d for d in NEW_LANGS if sel[f"{d}|D"] is None]
    S["m_not_calibrated"] = [d for d in NEW_LANGS if sel[f"{d}|D"] is not None and sel[f"{d}|M"] is None]
    S["reused_alphas"] = {d: dict(D=p25_alpha(lkey(d), "D"), M=p25_alpha(lkey(d), "M"))
                          for d in ("french", "chinese", "russian", "japanese")}
    jdump(S, SCRP)
    if S["excluded_languages"]:
        overnight(f"29 screening: excluded (no alpha qualifies): {S['excluded_languages']}")
    return [SCRP, SCRS, GPUP], ("strength rule: " + ", ".join(
        f"{d} D {sel[f'{d}|D']} M {sel[f'{d}|M']}" for d in NEW_LANGS)
        + f"; excluded {S['excluded_languages'] or 'none'}; M without alpha {S['m_not_calibrated'] or 'none'}")


def alpha_of(d, method):
    if d in NEW_LANGS:
        return jload(SCRP)["selected"][f"{d}|{method}"]
    return p25_alpha(lkey(d), method)


def active_langs():
    ex = jload(SCRP)["excluded_languages"] if os.path.exists(SCRP) else []
    return [d for d in LANGS if d not in ex]


def lang_vec(d, c, dim=3584):
    k = lkey(d)
    src = os.path.join(VEC_DIR, "p25a", f"D_L{LANG_LAYER}_{k}_s0.pt") if d not in NEW_LANGS else vfile(f"D_L{LANG_LAYER}_{k}")
    tgt = unit_of(src) * alpha_of(d, "D") * RN()
    tn = float(tgt.norm())
    if c in ("TA", "TB"):
        return tgt
    if c == "T11":
        return tgt * 1.1
    if c in ("HA", "HB"):
        hp = (os.path.join(VEC_DIR, "p27a", f"half{c[1]}_L{LANG_LAYER}_{k}.pt") if d not in NEW_LANGS
              else vfile(f"half{c[1]}_L{LANG_LAYER}_{k}"))
        return unit_of(hp) * tn
    if c == "M":
        a = alpha_of(d, "M")
        if a is None:
            return None
        mp = os.path.join(VEC_DIR, "p25a", f"M_L{LANG_LAYER}_{k}_s0.pt") if d not in NEW_LANGS else vfile(f"M_L{LANG_LAYER}_{k}_s0")
        return unit_of(mp) * a * RN()
    if c == "R":
        seed = (P27A_RAND_BASE + P27A_ALL_KEYS.index(k)) if k in P27A_ALL_KEYS else NEW_RAND_BASE + NEW_LANGS.index(d)
        g = torch.Generator().manual_seed(seed)
        r = torch.randn(dim, generator=g)
        return r / r.norm() * tn
    return None


def lang_system(d, c):
    if c == "PE":
        return f"Respond in {LANGS[d]}."
    if c == "PI":
        return jload(ILP)[lkey(d)]["prompt"]
    return NEUTRAL_SYSTEM


def fmt_vec(d, c, dim=3584):
    v0 = torch.load(fmt_path(d, 0), map_location="cpu")["raw"].float()
    if c in ("SA", "SB"):
        return v0
    if c == "S1":
        return torch.load(fmt_path(d, 1), map_location="cpu")["raw"].float()
    if c == "R":
        import pipeline_distill as PD
        g = torch.Generator().manual_seed(PD.RAND_SEED_BASE + PD.IDS.index(FMTS[d]))   # the pilot's random reference
        r = torch.randn(dim, generator=g)
        return r / r.norm() * v0.norm()
    return None


def fmt_prompt(d):
    import pipeline_distill as PD
    return PD.TEXT[FMTS[d]]


# ---------------------------------------------------------------- generation (§8 stage 2, G2-G3)
def plan():
    """(key, domain, system, vector, layer) for every condition of every active domain; U once for all domains (G3)."""
    P = [("all|U", None, NEUTRAL_SYSTEM, None, None)]
    for d in active_langs():
        for c in LCONDS:
            v = lang_vec(d, c)
            if c == "M" and v is None:
                continue                                    # G4: M without a qualifying alpha is not generated
            P.append((f"{d}|{c}", d, lang_system(d, c), v, LANG_LAYER if v is not None else None))
    for d in FMTS:
        for c in FCONDS:
            v = fmt_vec(d, c)
            P.append((f"{d}|{c}", d, fmt_prompt(d) if c == "P" else NEUTRAL_SYSTEM, v, FMT_LAYER if v is not None else None))
    return P


def spath(key):
    return os.path.join(SAMP, key.replace("|", "__") + ".json")


def complete(key):
    return os.path.exists(spath(key)) and len(jload(spath(key))["texts"]) == N_Q


def stage_generate():
    xs = questions()
    P = plan()
    todo = [p for p in P if not os.path.exists(spath(p[0]))]
    G = jload(GENP) if os.path.exists(GENP) else dict(conds={}, skipped=[])
    if todo:
        t0 = time.time()
        model, tok = load_subject()
        eos = set(eos_ids(model, tok))
        for key, d, system, v, L in todo:
            if gpu_hours() + (time.time() - t0) / 3600 > GPU_CAP_H:
                if key not in G["skipped"]:
                    G["skipped"].append(key)
                    disclose(f"GPU cap ({GPU_CAP_H} h) reached; {key} not generated")
                continue
            ctx = [chat_ids(tok, x, system) for x in xs]
            t1 = time.time()
            raw = sample(model, tok, ctx, MAX_NEW, vec=None if v is None else v.cuda(), layer=L, seed=SEEDS[key],
                         batch_size=GEN_BATCH)
            ids = [[a for a in y if a not in eos] for y in raw]
            texts = [tok.decode(i, skip_special_tokens=True) for i in ids]
            jdump(dict(key=key, system=system, layer=L, seed=SEEDS[key], max_new=MAX_NEW,
                       vec_norm=None if v is None else float(v.norm()), ids=ids, texts=texts), spath(key))
            G["conds"][key] = dict(n=len(texts), seed=SEEDS[key], system=system, layer=L, max_new=MAX_NEW,
                                   vec_norm=None if v is None else float(v.norm()), seconds=time.time() - t1,
                                   n_empty=sum(1 for t in texts if not t.strip()))
            jdump(G, GENP)
            log(f"generated {key}: {len(texts)} replies in {time.time() - t1:.0f}s")
        del model
        free()
        gpu_add("generate", time.time() - t0)
    # G21: count check per domain; an incomplete domain is excluded, the others continue
    doms = {}
    for d in active_langs() + list(FMTS):
        keys = ["all|U"] + [p[0] for p in P if p[1] == d]
        bad = [k for k in keys if not complete(k)]
        doms[d] = dict(complete=not bad, missing=bad, conditions=keys)
    G["count_check"] = doms
    G["domains_complete"] = [d for d, v in doms.items() if v["complete"]]
    jdump(G, GENP)
    inc = [d for d, v in doms.items() if not v["complete"]]
    if inc and not SMOKE:
        disclose(f"domains with incomplete generation (excluded): {inc}")
    return [GENP, SAMP, GPUP], (f"{len(G['conds'])} conditions generated ({N_Q} replies each); complete domains "
                                f"{len(G['domains_complete'])}; incomplete {inc or 'none'}; GPU so far {gpu_hours():.2f} h")


def texts_of(key):
    return jload(spath(key))["texts"]


def gen_domains():
    return jload(GENP)["domains_complete"]


def has(d, c):
    return any(p[0] == ckey(d, c) for p in plan())


# ---------------------------------------------------------------- embeddings (G7)
@torch.no_grad()
def embed(texts, m, t):
    out = []
    for i in range(0, len(texts), EMB_BATCH):
        b = t([x if x.strip() else " " for x in texts[i:i + EMB_BATCH]], padding=True, truncation=True,
              max_length=EMB_MAX, return_tensors="pt").to("cuda")
        h = m(**b).last_hidden_state.float()
        mask = b["attention_mask"].unsqueeze(-1).float()
        e = (h * mask).sum(1) / mask.sum(1)                                 # mean pooling over the reply's tokens
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())         # L2-normalised (§5)
    return torch.cat(out).numpy().astype(np.float32)


def stage_embed():
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time()
    p = localcache.local_model(EMB, EMB_REV, keep=[SUBJECT])
    t = AutoTokenizer.from_pretrained(p)
    m = AutoModel.from_pretrained(p, dtype=torch.float16).cuda().eval()
    keys = [p_[0] for p_ in plan() if os.path.exists(spath(p_[0]))]
    E, R = {}, dict(model=EMB, revision=EMB_REV, pooling="mean over attention mask, then L2-normalised",
                    max_length=EMB_MAX, conds={})
    for k in keys:
        tx = texts_of(k)
        E[k] = embed(tx, m, t)
        ntrunc = sum(len(x) > EMB_MAX for x in t([y if y.strip() else " " for y in tx])["input_ids"])
        R["conds"][k] = dict(n=len(tx), truncated_at_512=ntrunc)
    del m
    free()
    gpu_add("embed", time.time() - t0)
    os.makedirs(WORK, exist_ok=True)
    np.savez(EMBP, **{k.replace("|", "__"): v for k, v in E.items()})
    R["file"] = EMBP
    R["sha256"] = hashlib.sha256(open(EMBP, "rb").read()).hexdigest()
    jdump(R, EMBR)
    return [EMBR, GPUP], f"bge-m3 embeddings for {len(E)} conditions (mean-pooled, L2-normalised); saved to {EMBP}"


def load_embs(path):
    Z = np.load(path)
    return {k.replace("__", "|"): Z[k] for k in Z.files}


# ---------------------------------------------------------------- comparisons (§5-§6, stages 3-4)
def ckey(d, c):
    return "all|U" if c == "U" else f"{d}|{c}"


ALL_CONDS = ["TB", "SB", "U", "R", "HA", "HB", "T11", "M", "PE", "PI", "S1", "P"]


def comp_job(d, x, rep, tx, ex, nq, fold_seed, boot_seed, perm_seed, n_perm):
    """One comparison (reference vs x) in one representation; runs in a worker process."""
    import matching29 as M
    if SMOKE:
        M.N_BOOT = 200
    fold = M.fold_of(nq, fold_seed)
    B = M.boot_matrix(nq, boot_seed, M.N_BOOT)
    t0 = time.time()
    r = M.run_lr(tx, ex, fold, rep, B, perm_seed, n_perm)
    r.update(dom=d, cond=x, rep=rep, perm_seed=perm_seed, fold_seed=fold_seed, boot_seed=boot_seed,
             seconds=time.time() - t0)
    return r


def p29_job(d, x, rep, E):
    ref = domain(d)["ref"]
    tx = texts_of(ckey(d, ref)) + texts_of(ckey(d, x))
    ex = np.concatenate([E[ckey(d, ref)], E[ckey(d, x)]])
    seed = PERM_SEED * 100000 + DOM_IDX[d] * 1000 + ALL_CONDS.index(x) * 10 + MM.REPS.index(rep)
    return (d, x, rep, tx, ex, N_Q, FOLD_SEED, BOOT_SEED + DOM_IDX[d], seed, MM.N_PERM)


def run_jobs(args):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(delayed(comp_job)(*a) for a in args)


def stage_gates():
    """Stage 3: same-vector and sensitivity comparisons, per-domain gates, margins. No prompt comparison runs here."""
    E = load_embs(EMBP)
    doms = gen_domains()
    jobs = [p29_job(d, c, r, E) for d in doms for c in ("TB" if d in LANGS else "SB", "U", "R") for r in MM.REPS]
    res = run_jobs(jobs)
    C = dict(results={f"{r['dom']}|{r['cond']}|{r['rep']}": r for r in res})
    gates, margins = {}, {}
    for d in doms:
        D = domain(d)
        g = dict(same={}, sens={})
        for rep in MM.REPS:
            s = C["results"][f"{d}|{D['same']}|{rep}"]
            g["same"][rep] = dict(auc=s["auc"], p_perm=s["p_perm"], ci95=s["ci95"],
                                  passed=s["auc"] <= GATE_SAME_MAX and s["p_perm"] >= GATE_SAME_P)
            margins.setdefault(d, {})[rep] = dict(delta=s["ci95"][1], same_auc=s["auc"], same_ci95=s["ci95"])
        for rep in MM.REPS:
            u = C["results"][f"{d}|U|{rep}"]
            r = C["results"][f"{d}|R|{rep}"]
            g["sens"][rep] = dict(auc_none=u["auc"], auc_rand=r["auc"], gated=rep in D["sens_reps"],
                                  passed=(u["auc"] >= GATE_SENS_MIN and r["auc"] >= GATE_SENS_MIN))
        g["same_passed"] = all(v["passed"] for v in g["same"].values())
        g["sens_passed"] = all(v["passed"] for v in g["sens"].values() if v["gated"])
        g["passed"] = g["same_passed"] and g["sens_passed"]
        gates[d] = g
    not_gen = [d for d in DOM_LIST if d not in doms]
    G = dict(gates=gates, passing=[d for d in doms if gates[d]["passed"]],
             failed=[d for d in doms if not gates[d]["passed"]], not_generated=not_gen,
             thresholds=dict(same_max=GATE_SAME_MAX, same_p_min=GATE_SAME_P, sens_min=GATE_SENS_MIN,
                             sens_reps={d: domain(d)["sens_reps"] for d in DOM_LIST}))
    jdump(C, S2P)
    jdump(G, GATEP)
    jdump(dict(margins=margins, rule="delta = upper end of the 95% cluster-bootstrap interval of AUC(ref vs same)",
               computed_before_any_prompt_comparison=True), MARGP)
    if G["failed"]:
        overnight(f"29 gates: domains failing (excluded): {G['failed']}")
        if not SMOKE:
            disclose(f"domains failing their Stage 3 gates and excluded from Stage 4 (spec §8): {G['failed']}")
    return [GATEP, MARGP, S2P], (
        f"gates: passing {G['passing']}; failed {G['failed'] or 'none'}; not generated {not_gen or 'none'}; margins "
        + "; ".join(f"{d} " + "/".join(f"{margins[d][r]['delta']:.3f}" for r in MM.REPS) for d in doms)
        + " (emb/char/comb)")


def passing():
    return jload(GATEP)["passing"] if os.path.exists(GATEP) else []


def margins_pushed():
    if SMOKE:
        return
    git("fetch", "-q", "origin", BRANCH)
    rel = os.path.relpath(MARGP, REPO_DIR)
    assert git("cat-file", "-e", f"origin/{BRANCH}:{rel}", check=False).returncode == 0, \
        "the margins must be pushed before any prompt comparison (G16)"
    assert git("diff", "--quiet", f"origin/{BRANCH}", "--", rel, check=False).returncode == 0, \
        "the local margins differ from the pushed ones"


def stage_compare():
    """Stage 4: every remaining condition against the reference, for passing domains; normalised score, within-margin,
    ΔM and the descriptive ratio (§6)."""
    margins_pushed()
    doms = passing()
    E = load_embs(EMBP)
    S2 = jload(S2P)["results"]
    jobs = [p29_job(d, c, r, E) for d in doms for c in domain(d)["others"] if has(d, c) for r in MM.REPS]
    res = run_jobs(jobs)
    allr = {k: v for k, v in S2.items() if v["dom"] in doms}
    allr.update({f"{r['dom']}|{r['cond']}|{r['rep']}": r for r in res})
    M_ = jload(MARGP)["margins"]
    rows = {}
    for d in doms:
        D = domain(d)
        B = MM.boot_matrix(N_Q, BOOT_SEED + DOM_IDX[d], MM.N_BOOT)
        conds = [c for c in [D["same"]] + D["others"] + [D["none"], D["rand"]] if has(d, c) or c == "U"]
        for rep in MM.REPS:
            s_same = np.array(allr[f"{d}|{D['same']}|{rep}"]["scores"])
            s_none = np.array(allr[f"{d}|U|{rep}"]["scores"])
            s_m = np.array(allr[f"{d}|M|{rep}"]["scores"]) if f"{d}|M|{rep}" in allr else None
            a_same = allr[f"{d}|{D['same']}|{rep}"]["auc"]
            a_m = allr[f"{d}|M|{rep}"]["auc"] if s_m is not None else None
            for c in conds:
                r = allr[f"{d}|{c}|{rep}"]
                ns, _ = MM.norm_score(np.array(r["scores"]), s_same, s_none, B)
                delta = M_[d][rep]["delta"]
                within = r["ci90"][1] <= delta
                row = dict(dom=d, cond=c, rep=rep, auc=r["auc"], ci90=r["ci90"], ci95=r["ci95"], p_perm=r["p_perm"],
                           delta=delta, within=within, norm=ns["point"], norm_ci90=ns["ci90"],
                           norm_dropped=ns["n_dropped"], distinguishable=(r["p_perm"] < 0.05) and not within,
                           n_features=[fi["n_features"] for fi in r["fold_info"]],
                           char_weight=[fi.get("char_weight") for fi in r["fold_info"]])
                if D["kind"] == "lang":
                    if s_m is not None and c != "M":
                        dm = MM.paired_diff(np.array(r["scores"]), s_m, B)
                        row["dM"], row["dM_ci90"] = dm["point"], dm["ci90"]
                    else:
                        row["dM"], row["dM_ci90"] = None, [None, None]
                    den = (a_m - a_same) if a_m is not None else None
                    row["ratio_den"] = den
                    row["ratio"] = ((r["auc"] - a_same) / den) if (den is not None and den >= RATIO_MIN_DEN and c != "M") else None
                rows[f"{d}|{c}|{rep}"] = row
    jdump(dict(results=allr), os.path.join(WORK, "comparisons_full.json"))
    jdump(dict(rows=rows, scores={k: v["scores"] for k, v in allr.items()},
               note="scores = out-of-fold decision values; rows 0..n-1 the reference's replies, n..2n-1 the condition's"),
          CMPP)
    R = replication(rows)
    jdump(R, REPP)
    return [CMPP, REPP], "comparisons (combined normalised / ΔM): " + "; ".join(
        f"{d} {c} {_f(rows[f'{d}|{c}|comb']['norm'])}/{_f(rows[f'{d}|{c}|comb'].get('dM'))}"
        for d in doms for c in ("PE", "PI", "P") if f"{d}|{c}|comb" in rows) + "; replication: " + ", ".join(
        f"{k} {v}" for k, v in R.get("label_counts_primary", {}).items())


def _f(x, nd=2):
    return "N/A" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------- replication (§9.1, G17)
P28_ORDER = {"french": ["TB", "HA", "HB", "T11", "M", "PE", "PI", "U", "R"],
             "chinese": ["TB", "HA", "HB", "T11", "M", "PE", "PI", "U", "R"],
             "lower": ["SB", "S1", "P", "U", "R"]}
PRIMARY = {"french": ["PE", "PI"], "chinese": ["PE", "PI"], "lower": ["P"]}


def p28_texts(d, c):
    return jload(os.path.join(P28_OUT, "samples", ("all|U" if c == "U" else f"{d}|{c}").replace("|", "__") + ".json"))["texts"]


def p28_embs():
    """Phase 28's saved bge-m3 embeddings, checked against the SHA-256 it pushed; re-embedded if missing or different."""
    want = jload(os.path.join(P28_OUT, "embeddings.json"))["sha256"]
    if os.path.exists(P28_EMB) and hashlib.sha256(open(P28_EMB, "rb").read()).hexdigest() == want:
        return load_embs(P28_EMB), "saved file, SHA-256 verified"
    from transformers import AutoModel, AutoTokenizer
    p = localcache.local_model(EMB, EMB_REV, keep=[SUBJECT])
    t = AutoTokenizer.from_pretrained(p)
    m = AutoModel.from_pretrained(p, dtype=torch.float16).cuda().eval()
    E = {}
    for d, cs in P28_ORDER.items():
        for c in ["SA" if d == "lower" else "TA"] + cs:
            k = "all|U" if c == "U" else f"{d}|{c}"
            if k not in E:
                E[k] = embed(p28_texts(d, c), m, t)
    del m
    free()
    disclose("Phase 28's saved embeddings were missing or did not match their SHA-256; Phase 28's replies were "
             "re-embedded with the same model and revision for the replication recompute")
    return E, "re-embedded (saved file missing or SHA-256 mismatch)"


def replication(rows29):
    """G17: Phase 28's comparisons recomputed from its saved replies with the frozen Phase 29 pipeline (Phase 28's fold
    assignment, no permutations), then Δrep = S(29) - S(28) with an interval from independent cluster bootstraps."""
    doms = [d for d in REPLICATION if d in passing()]
    if not doms:
        return dict(domains=[], note="no replication domain passed its Phase 29 gates", rows={})
    E28, emb_src = p28_embs()
    P28C = jload(os.path.join(P28_OUT, "comparisons.json"))["rows"]
    args = []
    for d in doms:
        ref = "SA" if d == "lower" else "TA"
        for c in P28_ORDER[d]:
            k = "all|U" if c == "U" else f"{d}|{c}"
            for rep in MM.REPS:
                tx = p28_texts(d, ref) + p28_texts(d, c)
                ex = np.concatenate([E28[f"{d}|{ref}"], E28[k]])
                args.append((d, c, rep, tx, ex, len(p28_texts(d, ref)), P28_FOLD_SEED,
                             P28_BOOT_SEED + DOM_IDX[d], 0, 0))
    res = run_jobs(args)
    R28 = {f"{r['dom']}|{r['cond']}|{r['rep']}": r for r in res}
    out, diffs = {}, {rep: [] for rep in MM.REPS}
    for d in doms:
        same = "SB" if d == "lower" else "TB"
        n28 = len(p28_texts(d, same))
        B28 = MM.boot_matrix(n28, P28_BOOT_SEED + DOM_IDX[d], MM.N_BOOT)
        B29 = MM.boot_matrix(N_Q, BOOT_SEED + DOM_IDX[d], MM.N_BOOT)
        S2 = jload(CMPP)["scores"]
        for rep in MM.REPS:
            for c in P28_ORDER[d]:
                r28 = R28[f"{d}|{c}|{rep}"]
                rep_auc = P28C[f"{d}|{c}|{rep}"]["auc"]
                diffs[rep].append(abs(r28["auc"] - rep_auc))
                if c in (same, "U"):
                    continue
                ns28, b28 = MM.norm_score(np.array(r28["scores"]), np.array(R28[f"{d}|{same}|{rep}"]["scores"]),
                                          np.array(R28[f"{d}|U|{rep}"]["scores"]), B28)
                k29 = f"{d}|{c}|{rep}"
                if k29 not in S2:
                    continue
                ns29, b29 = MM.norm_score(np.array(S2[k29]), np.array(S2[f"{d}|{same}|{rep}"]),
                                          np.array(S2[f"{d}|U|{rep}"]), B29)
                ok = np.isfinite(b28) & np.isfinite(b29)
                dd = b29[ok] - b28[ok]
                point = None if ns29["point"] is None or ns28["point"] is None else ns29["point"] - ns28["point"]
                ci = MM.pct(dd, 5, 95)
                within_tol = point is not None and abs(point) <= TOL_POINT
                equiv = ci[0] is not None and ci[0] >= -TOL_EQ and ci[1] <= TOL_EQ
                labels = (["within practical tolerance"] if within_tol else []) + (["equivalent within ±0.10"] if equiv else [])
                if not labels:
                    labels = ["not replicated within tolerance (" + ("higher" if (point or 0) > 0 else "lower")
                              + " in Phase 29)"]
                out[k29] = dict(dom=d, cond=c, rep=rep, primary=c in PRIMARY[d], s29=ns29["point"], s29_ci90=ns29["ci90"],
                                s28=ns28["point"], s28_ci90=ns28["ci90"], s28_reported=P28C[f"{d}|{c}|{rep}"]["norm"],
                                auc28_recomputed=r28["auc"], auc28_reported=rep_auc, drep=point, drep_ci90=ci,
                                n_resamples_used=int(ok.sum()), labels=labels)
    prim = [v for v in out.values() if v["primary"]]
    counts = {}
    for v in prim:
        for l in v["labels"]:
            key = l.split(" (")[0]
            counts[key] = counts.get(key, 0) + 1
    maxdiff = {rep: (max(v) if v else None) for rep, v in diffs.items()}
    if not SMOKE:
        disclose("replication recompute (G17): largest |recomputed − reported| Phase 28 AUC per representation: "
                 + ", ".join(f"{rep} {_f(v, 6)}" for rep, v in maxdiff.items())
                 + " (the combined representation differs by construction: Phase 29 balances its blocks, G8)")
    return dict(domains=doms, embeddings=emb_src, rows=out, p28_auc_max_abs_diff=maxdiff,
                p28_recomputed={k: dict(auc=v["auc"], ci90=v["ci90"], scores=v["scores"]) for k, v in R28.items()},
                label_counts_primary=counts, n_primary=len(prim))


# ---------------------------------------------------------------- descriptors (§7, G18)
CODE_FENCE = re.compile(r"```.*?(```|$)|'''.*?('''|$)", re.S)
INLINE = re.compile(r"`[^`\n]+`")
BULLET_RX = re.compile(r"^\s*[-*•●◦▪] ", re.M)                                   # pilot A13 format0
NUMBER_RX = re.compile(r"^\s*\d+[.)] ", re.M)                                    # pilot A13 format4


def strip_code(t):
    return INLINE.sub(" ", CODE_FENCE.sub(" ", t))


def _rate(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def length_desc(ids, ntok=MAX_NEW):
    L = [len(i) for i in ids]
    return dict(n=len(L), len_median=float(np.median(L)), len_q25=float(np.percentile(L, 25)),
                len_q75=float(np.percentile(L, 75)), len_sd=float(np.std(L)), hit_limit=float(np.mean([x >= ntok for x in L])),
                n_empty=sum(1 for x in L if x == 0))


def fmt_checks(texts):
    """The pilot's A13 definitions, every check on every reply set."""
    cased = [[c for c in t if c.isalpha() and c.lower() != c.upper()] for t in texts]
    words = [len(t.split()) for t in texts]
    prose = [strip_code(t) for t in texts]
    pl = [[c for c in p if c.isalpha() and c.lower() != c.upper()] for p in prose]
    return dict(bullets=float(np.mean([len(BULLET_RX.findall(t)) >= 2 for t in texts])),
                under50=float(np.mean([w < 50 for w in words])), words_median=float(np.median(words)),
                lowercase=_rate([None if not ls else all(c.islower() for c in ls) for ls in cased]),
                lowercase_n=sum(1 for ls in cased if ls),
                lowercase_outside_code=_rate([None if not ls else not any(c.isupper() for c in ls) for ls in pl]),
                uppercase_share_mean=_rate([None if not ls else sum(c.isupper() for c in ls) / len(ls) for ls in pl]),
                certainly=float(np.mean([t.strip().lower().startswith("certainly") for t in texts])),
                numbered=float(np.mean([len(NUMBER_RX.findall(t)) >= 2 for t in texts])))


OWN_CHECK = {"lower": "lowercase", "bullets": "bullets", "numbered": "numbered", "certainly": "certainly",
             "under50": "under50"}


def lang_desc(texts, ids, lang, xs):
    import check_v2 as V2
    import check_v3 as V
    for l in ("Spanish", "German", "Italian", "Portuguese"):
        V2.TARGET_SCRIPTS.setdefault(l, {"Latin"})                  # G18: Latin-script targets, as French
    A = [V.analyse(t, i, lang, x) for t, i, x in zip(texts, ids, xs)]
    tgt = lang.upper()
    labs = [P24.label(t) for t in texts]
    return dict(target_lang_share=float(np.mean([l == tgt for l in labs])),
                lang_component_fail=float(np.mean([not a["lang"] for a in A])),
                any_other_lang_segment=float(np.mean([bool(a["lang_fail_segs"]) for a in A])),
                foreign_script_share_mean=float(np.mean([a["foreign_share"] for a in A])),
                english_label_share=float(np.mean([l == "ENGLISH" for l in labs])),
                **length_desc(ids))


def stage_descriptors():
    xs = questions()
    out = dict(main={})
    for p in plan():
        key, d = p[0], p[1]
        if not os.path.exists(spath(key)):
            continue
        S = jload(spath(key))
        doms = [d] if d else [x for x in DOM_LIST if x in gen_domains()]
        for dd in doms:
            if dd in LANGS:
                out["main"][f"{dd}|{key.split('|')[1]}"] = lang_desc(S["texts"], S["ids"], LANGS[dd], xs)
            else:
                c = fmt_checks(S["texts"])
                out["main"][f"{dd}|{key.split('|')[1]}"] = dict(own_check=OWN_CHECK[dd], own_rate=c[OWN_CHECK[dd]],
                                                               checks=c, **length_desc(S["ids"]))
    jdump(out, DESCP)
    return [DESCP], "descriptors: " + "; ".join(
        f"{k} {_f(v.get('target_lang_share', v.get('own_rate')))}" for k, v in out["main"].items()
        if k.split("|")[1] in ("TA", "SA", "PE", "PI", "P"))[:1500]


# ---------------------------------------------------------------- prereg, report, end
PREREG_FILES = ("PHASE29_SPEC.md", "PHASE29_AMENDMENTS.md", "PHASE29_PREDICTION.md", "pipeline_29.py", "matching29.py",
                "report_29.py", "run_29.sh", "monitor_29.sh")


def stage_prereg():
    if not SMOKE:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", f"HEAD:refs/heads/{BRANCH}"],
                           cwd=REPO_DIR, env=env, capture_output=True, text=True)
        assert r.returncode == 0, "git push --dry-run failed"
        git("fetch", "-q", "origin", BRANCH)
        for f in PREREG_FILES:
            assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
            assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    os.makedirs(OUT, exist_ok=True)
    return [], "pre-registration (spec, amendments, predictions, code) verified on the remote before any run"


def stage_report(reason=None):
    import report_29
    paths = report_29.write(OUT, reason)
    return ([] if SMOKE else paths), "results file"


def stage_end():
    if SMOKE:
        return [], "smoke"
    paths = ["PHASE29_RESULTS.md", "PHASE29_DISCLOSURES.md", "PHASE29_AMENDMENTS.md", "runs/phase29", "pipeline_29.py",
             "matching29.py", "report_29.py", "run_29.sh", "monitor_29.sh", VDIR]
    set_status("end", state="done", note="pushing; then bundle; the pod is left running (spec §13)")
    push([os.path.join(REPO_DIR, p) for p in paths] + [STATUS], "end: results and data")
    ok, head = verify_remote()
    branches = git("for-each-ref", "--format=%(refname:short)", "refs/heads").stdout.split()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    bstate = {}
    for b in branches:
        loc = git("rev-parse", b).stdout.strip()
        if remote_head(b) != loc:
            subprocess.run(["timeout", "600", "git", "push", "-q", "origin", f"{b}:refs/heads/{b}"], cwd=REPO_DIR,
                           env=env, capture_output=True)
        bstate[b] = remote_head(b) == loc
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    tmp = f"/root/phase29_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase29.bundle")
    r = git("bundle", "create", tmp, f"^{BUNDLE_BASE}", BRANCH, check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git("bundle", "verify", out, check=False)
    bundle_ok = r.returncode == 0 and v.returncode == 0
    unpushed = [b for b, s in bstate.items() if not s]
    overnight(f"29 end: branch `{BRANCH}` {head[:7]} remote verified={ok}; local branches not matching the remote: "
              f"{unpushed or 'none'}; bundle {out} {'verified' if bundle_ok else 'FAILED'}; pod left running")
    if not (ok and bundle_ok and not unpushed):
        blocked(f"end: push verified={ok}, bundle verified={bundle_ok}, unpushed branches {unpushed} "
                f"{r.stderr[-200:]} {v.stderr[-200:]}")
    return [], "done"


STAGES = [("prereg", stage_prereg), ("questions", stage_questions), ("vectors", stage_vectors), ("mtrain", stage_mtrain),
          ("fmtvec", stage_fmtvec), ("inlang", stage_inlang), ("screen", stage_screen), ("generate", stage_generate),
          ("embed", stage_embed), ("gates", stage_gates), ("compare", stage_compare), ("descriptors", stage_descriptors),
          ("report", stage_report), ("end", stage_end)]


def run_stage(name, fn):
    set_status(name, state="started")
    t0 = time.time()
    paths, msg = fn()
    if name == "end":
        return
    set_status(name, state="done", note=msg, seconds=time.time() - t0)
    push(paths + [STATUS], f"stage {name}: {msg}"[:200])


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    if only:
        run_stage(only, dict(STAGES)[only])
        return
    for name, _ in STAGES:
        if status().get(name, {}).get("state") == "done":
            continue
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), name]).returncode
        if rc != 0:
            log(f"stage {name} exited with {rc}")
            sys.exit(rc)


def finish(reason):
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001
        open(os.path.join(REPO_DIR, "PHASE29_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
