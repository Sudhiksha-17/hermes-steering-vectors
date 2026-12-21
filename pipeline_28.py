"""Phase 28: validating the matching measure (paired classifier two-sample test), pilot.
Spec PHASE28_SPEC.md; implementation choices PHASE28_AMENDMENTS.md (cited as F<n>); predictions PHASE28_PREDICTION.md.
The measure itself is matching28.py; the results file is written by report_28.py.

Usage: python pipeline_28.py            runs every remaining stage in order, each in a fresh process (resumable)
       python pipeline_28.py <stage>    runs one stage
       python pipeline_28.py finish <reason>   writes the results with the reason, then the end stage
Smoke test: P28_SMOKE=<dir> (substitute questions outside the evaluation set, tiny sizes, scratch output, no pushes,
no shutdown).
"""
import hashlib
import json
import os
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import torch

import localcache
import matching28 as MM
import pipeline_24 as P24
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, sample

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                               # §4 (Phase 25a revision)
EMB, EMB_REV, EMB_MAX, EMB_BATCH = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512, 64   # §6.2, F4
LANG_LAYER, LOW_LAYER = 9, 20                                                     # §5.1, §5.2
N_Q, POOL_START, N_LONG = 600, 1500, 100                                          # §4, F2, F3
NEAR_DUP_J, NGRAM_W = 0.5, 5                                                      # F2 (Phase 27d D8 rule)
MAX_NEW, MAX_LONG = 128, 512                                                      # §4
GEN_BATCH, LONG_BATCH = 300, 100                                                  # F3 (batch size does not change the sampler)
LANGS = {"french": "French", "chinese": "Chinese"}
LKEY = {"french": "lang_french", "chinese": "lang_chinese"}
P25_ALPHA = 0.2                                                                   # §5.1 (both languages)
P27A_RAND_BASE = 2770                                                             # F3: Phase 27a's random reference seeds
P27A_ALL_KEYS = ["lang_french", "lang_russian", "lang_japanese", "lang_hindi", "lang_turkish", "lang_chinese"]
LOW_PROMPT = "Write every answer entirely in lowercase letters."
LOW_ID = "format2"
# F3: one fixed sampling seed per condition (the two samples of a vector differ)
SEEDS = {"all|U": 2850,
         "french|TA": 2851, "french|TB": 2852, "french|HA": 2853, "french|HB": 2854, "french|T11": 2855,
         "french|M": 2856, "french|PE": 2857, "french|PI": 2858, "french|R": 2859,
         "chinese|TA": 2861, "chinese|TB": 2862, "chinese|HA": 2863, "chinese|HB": 2864, "chinese|T11": 2865,
         "chinese|M": 2866, "chinese|PE": 2867, "chinese|PI": 2868, "chinese|R": 2869,
         "lower|SA": 2871, "lower|SB": 2872, "lower|S1": 2873, "lower|P": 2874, "lower|R": 2875,
         "long|french|TA": 2891, "long|french|PE": 2892, "long|french|PI": 2893, "long|french|M": 2894,
         "long|chinese|TA": 2895, "long|chinese|PE": 2896, "long|chinese|PI": 2897, "long|chinese|M": 2898}
FOLD_SEED, BOOT_SEED, PERM_SEED, MAUVE_SEED = 2880, 2881, 2882, 2883             # F6, F8, F9, F12
DOMAINS = {
    "french": dict(ref="TA", same="TB", none="U", rand="R",
                   others=["HA", "HB", "T11", "M", "PE", "PI"], sens_reps=["emb", "comb"]),
    "chinese": dict(ref="TA", same="TB", none="U", rand="R",
                    others=["HA", "HB", "T11", "M", "PE", "PI"], sens_reps=["emb", "comb"]),
    "lower": dict(ref="SA", same="SB", none="U", rand="R", others=["S1", "P"], sens_reps=["char", "comb"]),
}
LONG_CONDS = ["TA", "PE", "PI", "M"]                                              # §4
GATE_SAME_MAX, GATE_SAME_P, GATE_SENS_MIN = 0.60, 0.05, 0.90                      # §9 stage 2
N_JOBS = max(1, int(os.environ.get("RUNPOD_CPU_COUNT", "12")) - 1)                 # F13: the pod's CPU allotment
GPU_CAP_H = 1.5                                                                   # §15
BRANCH, BUNDLE_BASE = "phase28", "18b671c"
BUNDLE_DIR = "/workspace/phase28_backup"
WORK = "/workspace/phase28_work"
SHUTDOWN = True                                                                   # F1 (user instruction)

SMOKE = os.environ.get("P28_SMOKE")
OUT = os.path.join(SMOKE, "phase28") if SMOKE else os.path.join(OUT_DIR, "phase28")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "p28")
if SMOKE:
    WORK = os.path.join(SMOKE, "work")
    N_Q, N_LONG, MAX_LONG = 40, 8, 160
    MM.N_BOOT, MM.N_PERM = 200, 20
    SHUTDOWN = False
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
SAMP = os.path.join(OUT, "samples")
QP = os.path.join(OUT, "questions.json")
LOWP = os.path.join(OUT, "lowercase_vectors.json")
GENP = os.path.join(OUT, "generation.json")
EMBP = os.path.join(WORK, "embeddings.npz")
EMBR = os.path.join(OUT, "embeddings.json")
GATEP = os.path.join(OUT, "gates.json")
MARGP = os.path.join(OUT, "margins.json")
CMPP = os.path.join(OUT, "comparisons.json")
SUPP = os.path.join(OUT, "supplementary.json")
DESCP = os.path.join(OUT, "descriptors.json")
GPUP = os.path.join(OUT, "gpu_time.json")
PILOT_DIR = os.path.join(OUT_DIR, "distill_pilot")


def log(*a):
    print(f"[p28 {time.strftime('%H:%M:%S')}]", *a, flush=True)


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
    txt = f"Phase 28 BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE28_BLOCKED.txt"), "/workspace/PHASE28_BLOCKED.txt"):
        open(p, "w").write(txt)
    overnight(f"28 BLOCKED: {msg}; pod left running so nothing is lost")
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
        git("commit", "-q", "-m", f"Phase 28: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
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
    overnight(f"28 stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note'][:300]}" if kw.get("note") else ""))


def disclose(text):
    if SMOKE:
        return
    p = os.path.join(REPO_DIR, "PHASE28_DISCLOSURES.md")
    if not os.path.exists(p):
        open(p, "w").write("# Phase 28 disclosures: changes after the amendments were pushed\n\n")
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


# ---------------------------------------------------------------- questions (§4, F2)
def ngrams(t, k=NGRAM_W):
    w = re.findall(r"\w+", t.lower())
    return {tuple(w[i:i + k]) for i in range(max(1, len(w) - k + 1))} if w else set()


def jacc(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def norm_text(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def wildchat_pool():
    """The same filtered, shuffled pool common._build_prompt_pool draws from (common.py), in full."""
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


def used_strings():
    """Every string stored anywhere in the run data of Phases 25a-27d and the distillation pilot (mechanical check)."""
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
    dirs = ["phase25a", "phase26", "phase27a", "phase27b", "phase27c", "phase27d", "distill_pilot"]
    nfiles = 0
    for d in dirs:
        for root, _, files in os.walk(os.path.join(OUT_DIR, d)):
            for f in files:
                if f.endswith(".json"):
                    try:
                        walk(jload(os.path.join(root, f)))
                        nfiles += 1
                    except Exception:  # noqa: BLE001  (a malformed or partial file is skipped and counted)
                        pass
    return out, nfiles, dirs


def stage_questions():
    pool, src = wildchat_pool()
    cache = jload(os.path.join(REPO_DIR, "data", "wildchat_prompts.json"))
    cached = cache["train"] + cache["heldout"]
    reproduces = pool[:len(cached)] == cached
    assert reproduces, "the rebuilt pool does not reproduce the cached train/heldout split"
    used, nfiles, dirs = used_strings()
    cng = [ngrams(x) for x in cached]
    cached_norm = {norm_text(x) for x in cached}
    chosen, excl = [], dict(exact_cached=0, in_run_data=0, near_dup_cached=0, near_dup_chosen=0)
    start = POOL_START if not SMOKE else POOL_START + 5000          # smoke: substitute questions outside the real set
    for i in range(start, len(pool)):
        x = pool[i]
        nx = norm_text(x)
        if nx in cached_norm:
            excl["exact_cached"] += 1
            continue
        if nx in used:
            excl["in_run_data"] += 1
            continue
        g = ngrams(x)
        if max((jacc(g, c) for c in cng), default=0) >= NEAR_DUP_J:
            excl["near_dup_cached"] += 1
            continue
        if any(jacc(g, ngrams(pool[j])) >= NEAR_DUP_J for j, _ in chosen):
            excl["near_dup_chosen"] += 1
            continue
        chosen.append((i, x))
        if len(chosen) == N_Q:
            break
    assert len(chosen) == N_Q, f"only {len(chosen)} questions"
    xs = [x for _, x in chosen]
    # the mechanical check, re-run on the final list
    maxj = max(max(jacc(ngrams(x), c) for c in cng) for x in xs)
    n_exact = sum(norm_text(x) in cached_norm for x in xs)
    n_used = sum(norm_text(x) in used for x in xs)
    assert n_exact == 0 and n_used == 0 and maxj < NEAR_DUP_J
    Q = dict(source=src, pool_size=len(pool), pool_reproduces_cached_split=reproduces, pool_indices=[i for i, _ in chosen],
             questions=xs, long_subset=list(range(N_LONG)), exclusions=excl,
             disjointness=dict(cached_prompts_checked=len(cached), run_dirs_checked=dirs, run_json_files=nfiles,
                               run_strings=len(used), exact_overlap_cached=n_exact, exact_overlap_run_data=n_used,
                               max_5gram_jaccard_vs_cached=maxj, near_dup_threshold=NEAR_DUP_J))
    jdump(Q, QP)
    return [QP], (f"{N_Q} questions from pool[{start}:] (pool {len(pool)}, reproduces the cached split); overlap with "
                  f"earlier sets: exact {n_exact}, in run data {n_used}, max 5-gram Jaccard {maxj:.2f}; excluded "
                  + ", ".join(f"{k} {v}" for k, v in excl.items()))


def questions():
    return jload(QP)["questions"]


# ---------------------------------------------------------------- vectors (§5, F3)
def RN():
    return jload(os.path.join(OUT_DIR, "phase25a", "model.json"))["residual_norm"][str(LANG_LAYER)]


def unit(path):
    u = torch.load(path, map_location="cpu")["unit"].float()
    return u / u.norm()


def lang_alpha(k, method):
    return jload(os.path.join(OUT_DIR, "phase25a", "grid.json"))["best"][f"{method}_L{LANG_LAYER}"][k]["alpha"]


def lang_vec(dom, c, d=3584):
    k = LKEY[dom]
    assert lang_alpha(k, "D") == P25_ALPHA
    tgt = unit(os.path.join(VEC_DIR, "p25a", f"D_L{LANG_LAYER}_{k}_s0.pt")) * P25_ALPHA * RN()
    tn = float(tgt.norm())
    if c in ("TA", "TB"):
        return tgt
    if c == "T11":
        return tgt * 1.1
    if c in ("HA", "HB"):
        return unit(os.path.join(VEC_DIR, "p27a", f"half{c[1]}_L{LANG_LAYER}_{k}.pt")) * tn
    if c == "M":
        return unit(os.path.join(VEC_DIR, "p25a", f"M_L{LANG_LAYER}_{k}_s0.pt")) * lang_alpha(k, "M") * RN()
    if c == "R":
        g = torch.Generator().manual_seed(P27A_RAND_BASE + P27A_ALL_KEYS.index(k))
        r = torch.randn(d, generator=g)
        return r / r.norm() * tn
    return None


def lang_system(dom, c):
    if c == "PE":
        return f"Respond in {LANGS[dom]}."
    if c == "PI":
        return jload(os.path.join(OUT_DIR, "phase27a", "inlang.json"))[LKEY[dom]]["prompt"]
    return NEUTRAL_SYSTEM


def low_path(s):
    return os.path.join(VDIR, f"lowercase_T{s}.pt")


def stage_lowvec():
    """F3a: the distillation pilot's method-T vectors for the lowercase prompt were not kept on disk (the pod's root
    filesystem was reset), so they are retrained with the pilot's own code and data (pipeline_distill.py, commit
    648a775; runs/distill_pilot/data/format2.json) and checked against the pilot's recorded training numbers."""
    import pipeline_distill as PD
    assert PD.LAYER == LOW_LAYER and PD.TEXT[LOW_ID] == LOW_PROMPT
    rec = jload(os.path.join(PILOT_DIR, "vectors_t.json"))
    t0 = time.time()
    model, tok = localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])
    D = jload(os.path.join(PILOT_DIR, "data", f"{LOW_ID}.json"))
    tr = PD.qs_train()
    comps, qidx = list(D["train_ids"]), D["train_q"]
    if SMOKE:
        comps, qidx = comps[:8], qidx[:8]
        PD.T_STEPS, PD.T_BATCH = 3, 4
    ctxS = [chat_ids(tok, tr[q], LOW_PROMPT) for q in qidx]
    ctx0 = [chat_ids(tok, tr[q], NEUTRAL_SYSTEM) for q in qidx]
    keep = [j for j, c in enumerate(comps) if len(c) > 0]
    comps, ctxS, ctx0 = [comps[j] for j in keep], [ctxS[j] for j in keep], [ctx0[j] for j in keep]
    teacher = PD.teacher_logprobs(model, ctxS, comps)
    R = dict(source="pipeline_distill.train_T (distill-pilot 648a775), format2", n_seqs=len(comps), seeds={})
    vs = {}
    for s in (0, 1):
        v, info = PD.train_T(model, tok, ctx0, comps, teacher, s)
        vs[s] = v
        os.makedirs(VDIR, exist_ok=True)
        torch.save(dict(id=LOW_ID, S=LOW_PROMPT, layer=LOW_LAYER, seed=s, raw=v, learned_norm=info["learned_norm"],
                        rebuilt_by="pipeline_28.stage_lowvec"), low_path(s))
        old = rec[f"{LOW_ID}|{s}"]
        rel_norm = abs(info["learned_norm"] - old["learned_norm"]) / old["learned_norm"]
        rel_loss = abs(info["loss_last"] - old["loss_last"]) / old["loss_last"]
        R["seeds"][str(s)] = dict(learned_norm=info["learned_norm"], pilot_learned_norm=old["learned_norm"],
                                  loss_first=info["loss_first"], pilot_loss_first=old["loss_first"],
                                  loss_last=info["loss_last"], pilot_loss_last=old["loss_last"],
                                  rel_norm_diff=rel_norm, rel_loss_last_diff=rel_loss,
                                  matches=rel_norm <= 0.05 and rel_loss <= 0.10)
    R["cosine_T0_T1"] = float(torch.nn.functional.cosine_similarity(vs[0], vs[1], dim=0))
    R["all_match"] = all(x["matches"] for x in R["seeds"].values())
    del model, teacher
    free()
    gpu_add("lowvec", time.time() - t0)
    if not R["all_match"] and not SMOKE:
        disclose(f"the rebuilt lowercase vectors differ from the pilot's recorded training numbers beyond F3a's "
                 f"tolerance: {json.dumps(R['seeds'])}; they are used anyway (no other copy exists) and flagged")
    jdump(R, LOWP)
    if not SMOKE:
        os.makedirs(os.path.join(WORK, "vectors"), exist_ok=True)
        for s in (0, 1):
            shutil.copyfile(low_path(s), os.path.join(WORK, "vectors", os.path.basename(low_path(s))))
    return [LOWP, low_path(0), low_path(1), GPUP], (
        "lowercase vectors rebuilt: norms " + ", ".join(
            f"T{s} {R['seeds'][str(s)]['learned_norm']:.2f} (pilot {R['seeds'][str(s)]['pilot_learned_norm']:.2f})"
            for s in (0, 1)) + f"; cosine {R['cosine_T0_T1']:.3f}; within tolerance {R['all_match']}")


def low_vec(c, d=3584):
    v0 = torch.load(low_path(0), map_location="cpu")["raw"].float()
    if c in ("SA", "SB"):
        return v0
    if c == "S1":
        return torch.load(low_path(1), map_location="cpu")["raw"].float()
    if c == "R":
        import pipeline_distill as PD
        g = torch.Generator().manual_seed(PD.RAND_SEED_BASE + PD.IDS.index(LOW_ID))   # the pilot's random reference
        r = torch.randn(d, generator=g)
        return r / r.norm() * v0.norm()
    return None


# ---------------------------------------------------------------- generation (§4, Stage 1)
def plan():
    """(key, system, vector, layer, max tokens, question indices) for every condition and the 512-token subset."""
    P = [("all|U", NEUTRAL_SYSTEM, None, None, MAX_NEW, None)]
    for dom in LANGS:
        for c in ["TA", "TB", "HA", "HB", "T11", "M", "PE", "PI", "R"]:
            v = lang_vec(dom, c)
            P.append((f"{dom}|{c}", lang_system(dom, c), v, LANG_LAYER if v is not None else None, MAX_NEW, None))
    for c in ["SA", "SB", "S1", "P", "R"]:
        v = low_vec(c)
        P.append((f"lower|{c}", LOW_PROMPT if c == "P" else NEUTRAL_SYSTEM, v, LOW_LAYER if v is not None else None,
                  MAX_NEW, None))
    for dom in LANGS:
        for c in LONG_CONDS:
            v = lang_vec(dom, c)
            P.append((f"long|{dom}|{c}", lang_system(dom, c), v, LANG_LAYER if v is not None else None, MAX_LONG,
                      list(range(N_LONG))))
    return P


def spath(key):
    return os.path.join(SAMP, key.replace("|", "__") + ".json")


def stage_generate():
    xs = questions()
    todo = [p for p in plan() if not os.path.exists(spath(p[0]))]
    G = jload(GENP) if os.path.exists(GENP) else dict(conds={}, skipped=[])
    if todo:
        t0 = time.time()
        model, tok = localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])
        eos = set(eos_ids(model, tok))
        for key, system, v, L, ntok, qi in todo:
            if gpu_hours() + (time.time() - t0) / 3600 > GPU_CAP_H:
                G["skipped"].append(key)
                disclose(f"GPU cap ({GPU_CAP_H} h) reached; {key} not generated")
                continue
            qq = list(range(len(xs))) if qi is None else qi
            ctx = [chat_ids(tok, xs[q], system) for q in qq]
            t1 = time.time()
            raw = sample(model, tok, ctx, ntok, vec=None if v is None else v.cuda(), layer=L, seed=SEEDS[key],
                         batch_size=GEN_BATCH if ntok == MAX_NEW else LONG_BATCH)
            ids = [[a for a in y if a not in eos] for y in raw]
            texts = [tok.decode(i, skip_special_tokens=True) for i in ids]
            jdump(dict(key=key, system=system, layer=L, seed=SEEDS[key], max_new=ntok, q=qq,
                       vec_norm=None if v is None else float(v.norm()), ids=ids, texts=texts), spath(key))
            G["conds"][key] = dict(n=len(texts), seed=SEEDS[key], system=system, layer=L, max_new=ntok,
                                   vec_norm=None if v is None else float(v.norm()), seconds=time.time() - t1,
                                   n_empty=sum(1 for t in texts if not t.strip()))
            jdump(G, GENP)
            log(f"generated {key}: {len(texts)} replies in {time.time() - t1:.0f}s")
        del model
        free()
        gpu_add("generate", time.time() - t0)
    bad = [p[0] for p in plan() if not os.path.exists(spath(p[0]))
           or len(jload(spath(p[0]))["texts"]) != (N_Q if p[5] is None else len(p[5]))]
    G["count_check"] = dict(passed=not bad, failed=bad)
    jdump(G, GENP)
    assert not bad, f"conditions without the full set of replies: {bad}"
    return [GENP, SAMP, GPUP], (f"{len(G['conds'])} conditions generated; every condition has {N_Q} replies "
                                f"(512-token subset {N_LONG}); GPU so far {gpu_hours():.2f} h")


def texts_of(key):
    return jload(spath(key))["texts"]


# ---------------------------------------------------------------- embeddings (§6.2, F4)
@torch.no_grad()
def embed(texts, m, t):
    out = []
    for i in range(0, len(texts), EMB_BATCH):
        b = t([x if x.strip() else " " for x in texts[i:i + EMB_BATCH]], padding=True, truncation=True,
              max_length=EMB_MAX, return_tensors="pt").to("cuda")
        h = m(**b).last_hidden_state.float()
        mask = b["attention_mask"].unsqueeze(-1).float()
        e = (h * mask).sum(1) / mask.sum(1)                                 # mean pooling over the reply's tokens
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def main_keys():
    return [p[0] for p in plan() if p[5] is None]


def stage_embed():
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time()
    p = localcache.local_model(EMB, EMB_REV, keep=[SUBJECT])
    t = AutoTokenizer.from_pretrained(p)
    m = AutoModel.from_pretrained(p, dtype=torch.float16).cuda().eval()
    E, R = {}, dict(model=EMB, revision=EMB_REV, pooling="mean over attention mask, then L2-normalised",
                    max_length=EMB_MAX, conds={})
    for k in main_keys():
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
    return [EMBR, GPUP], f"bge-m3 embeddings for {len(E)} conditions (mean-pooled); saved to {EMBP}"


def embs():
    Z = np.load(EMBP)
    return {k.replace("__", "|"): Z[k] for k in Z.files}


# ---------------------------------------------------------------- comparisons (§6, §7, Stage 2-3)
def ckey(dom, c):
    return "all|U" if c == "U" else f"{dom}|{c}"


def comp_job(dom, x, rep, E):
    """One comparison (reference vs x) in one representation; runs in a worker process."""
    import matching28 as M
    if SMOKE:
        M.N_BOOT, M.N_PERM = 200, 20
    ref = DOMAINS[dom]["ref"]
    tx = texts_of(ckey(dom, ref)) + texts_of(ckey(dom, x))
    ex = np.concatenate([E[ckey(dom, ref)], E[ckey(dom, x)]])
    fold = M.fold_of(N_Q, FOLD_SEED)
    B = M.boot_matrix(N_Q, BOOT_SEED + list(DOMAINS).index(dom), M.N_BOOT)
    seed = PERM_SEED * 1000 + list(DOMAINS).index(dom) * 100 + (["TB", "SB", "U", "R", "HA", "HB", "T11", "M", "PE",
                                                                  "PI", "S1", "P"].index(x)) * 3 + M.REPS.index(rep)
    t0 = time.time()
    r = M.run_lr(tx, ex, fold, rep, B, seed, M.N_PERM)
    r.update(dom=dom, ref=ref, cond=x, rep=rep, perm_seed=seed, seconds=time.time() - t0)
    return r


def run_jobs(jobs, E):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(delayed(comp_job)(d, x, r, E) for d, x, r in jobs)


def stage_gates():
    """Stage 2: same-vector and sensitivity comparisons, the gates, the margins. No prompt comparison runs here."""
    E = embs()
    jobs = [(d, c, r) for d, D in DOMAINS.items() for c in (D["same"], D["none"], D["rand"]) for r in MM.REPS]
    res = run_jobs(jobs, E)
    C = dict(results={f"{r['dom']}|{r['cond']}|{r['rep']}": r for r in res})
    gates, margins = {}, {}
    for d, D in DOMAINS.items():
        g = dict(same={}, sens={})
        for rep in MM.REPS:
            s = C["results"][f"{d}|{D['same']}|{rep}"]
            g["same"][rep] = dict(auc=s["auc"], p_perm=s["p_perm"],
                                  passed=s["auc"] <= GATE_SAME_MAX and s["p_perm"] >= GATE_SAME_P)
            margins.setdefault(d, {})[rep] = dict(delta=s["ci95"][1], same_auc=s["auc"], same_ci95=s["ci95"])
        for rep in D["sens_reps"]:
            u = C["results"][f"{d}|{D['none']}|{rep}"]
            r = C["results"][f"{d}|{D['rand']}|{rep}"]
            g["sens"][rep] = dict(auc_none=u["auc"], auc_rand=r["auc"],
                                  passed=u["auc"] >= GATE_SENS_MIN and r["auc"] >= GATE_SENS_MIN)
        g["same_passed"] = all(v["passed"] for v in g["same"].values())
        g["sens_passed"] = all(v["passed"] for v in g["sens"].values())
        g["passed"] = g["same_passed"] and g["sens_passed"]
        gates[d] = g
    G = dict(gates=gates, passed=all(g["passed"] for g in gates.values()),
             thresholds=dict(same_max=GATE_SAME_MAX, same_p_min=GATE_SAME_P, sens_min=GATE_SENS_MIN))
    jdump(C, os.path.join(OUT, "stage2_comparisons.json"))
    jdump(G, GATEP)
    jdump(dict(margins=margins, rule="delta = upper end of the 95% cluster-bootstrap interval of AUC(ref vs same)",
               computed_before_any_prompt_comparison=True), MARGP)
    fails = [f"{d} {w}" for d, g in gates.items() for w in ("same", "sens") if not g[f"{w}_passed"]]
    return [GATEP, MARGP, os.path.join(OUT, "stage2_comparisons.json")], (
        ("gates PASSED" if G["passed"] else "gates FAILED (" + ", ".join(fails) + "): stop and report") + "; margins "
        + "; ".join(f"{d} " + "/".join(f"{margins[d][r]['delta']:.3f}" for r in MM.REPS) for d in DOMAINS)
        + " (emb/char/comb); same-vector AUC " + "; ".join(
            f"{d} " + "/".join(f"{gates[d]['same'][r]['auc']:.3f}" for r in MM.REPS) for d in DOMAINS))


def go():
    return os.path.exists(GATEP) and jload(GATEP)["passed"]


def stage_compare():
    """Stage 3: every remaining condition against the reference; normalised score and within-margin (§7)."""
    if not go():
        return [], "skipped: a Stage 2 gate failed (stop and report)"
    if not SMOKE:
        git("fetch", "-q", "origin", BRANCH)
        assert git("cat-file", "-e", f"origin/{BRANCH}:runs/phase28/margins.json", check=False).returncode == 0, \
            "the margins must be pushed before any prompt comparison"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", "runs/phase28/margins.json",
                   check=False).returncode == 0, "the local margins differ from the pushed ones"
    E = embs()
    S2 = jload(os.path.join(OUT, "stage2_comparisons.json"))["results"]
    jobs = [(d, c, r) for d, D in DOMAINS.items() for c in D["others"] for r in MM.REPS]
    res = run_jobs(jobs, E)
    allr = dict(S2)
    allr.update({f"{r['dom']}|{r['cond']}|{r['rep']}": r for r in res})
    M_ = jload(MARGP)["margins"]
    rows = {}
    for d, D in DOMAINS.items():
        B = MM.boot_matrix(N_Q, BOOT_SEED + list(DOMAINS).index(d), MM.N_BOOT)
        for c in [D["same"]] + D["others"] + [D["none"], D["rand"]]:
            for rep in MM.REPS:
                r = allr[f"{d}|{c}|{rep}"]
                ns = MM.norm_score(np.array(r["scores"]), np.array(allr[f"{d}|{D['same']}|{rep}"]["scores"]),
                                   np.array(allr[f"{d}|{D['none']}|{rep}"]["scores"]), B)
                delta = M_[d][rep]["delta"]
                within = r["ci90"][1] <= delta
                rows[f"{d}|{c}|{rep}"] = dict(dom=d, cond=c, rep=rep, auc=r["auc"], ci90=r["ci90"], ci95=r["ci95"],
                                              p_perm=r["p_perm"], delta=delta, within=within, norm=ns["point"],
                                              norm_ci90=ns["ci90"], norm_dropped=ns["n_dropped"],
                                              distinguishable=(r["p_perm"] < 0.05) and not within,
                                              n_features=r["n_features"])
    jdump(dict(results={k: v for k, v in allr.items()}), os.path.join(WORK, "comparisons_full.json"))
    jdump(dict(rows=rows, scores={k: v["scores"] for k, v in allr.items()}), CMPP)
    return [CMPP], "comparisons: " + "; ".join(
        f"{d} {c} " + "/".join(_f(rows[f'{d}|{c}|{r}']['norm'], 2) for r in MM.REPS)
        for d, D in DOMAINS.items() for c in D["others"]) + " (normalised, emb/char/comb)"


def _f(x, nd=2):
    return "N/A" if x is None else f"{x:.{nd}f}"


def supp_job(dom, x, E, kind):
    import matching28 as M
    if SMOKE:
        M.N_BOOT = 200
    ref = DOMAINS[dom]["ref"]
    t0 = time.time()
    if kind == "hgb":
        tx = texts_of(ckey(dom, ref)) + texts_of(ckey(dom, x))
        ex = np.concatenate([E[ckey(dom, ref)], E[ckey(dom, x)]])
        B = M.boot_matrix(N_Q, BOOT_SEED + list(DOMAINS).index(dom), M.N_BOOT)
        r = M.run_hgb(tx, ex, M.fold_of(N_Q, FOLD_SEED), B)
        r.pop("scores")
    else:
        r = M.mauve_runs(E[ckey(dom, ref)], E[ckey(dom, x)], MAUVE_SEED)
    return dict(r, dom=dom, cond=x, kind=kind, seconds=time.time() - t0)


def stage_supp():
    if not go():
        return [], "skipped: a Stage 2 gate failed"
    from joblib import Parallel, delayed
    E = embs()
    jobs = [(d, c, k) for k in ("hgb", "mauve") for d, D in DOMAINS.items()
            for c in [D["same"]] + D["others"] + [D["none"], D["rand"]]]
    res = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(supp_job)(d, c, E, k) for d, c, k in jobs)
    S = {f"{r['kind']}|{r['dom']}|{r['cond']}": r for r in res}
    jdump(dict(results=S), SUPP)
    return [SUPP], f"supplementary: {len(S)} results (HGB on combined, MAUVE on bge-m3)"


# ---------------------------------------------------------------- descriptors (§8, F14)
CODE_FENCE = re.compile(r"```.*?(```|$)|'''.*?('''|$)", re.S)
INLINE = re.compile(r"`[^`\n]+`")


def strip_code(t):
    return INLINE.sub(" ", CODE_FENCE.sub(" ", t))


def low_desc(texts, ids, ntok):
    prose = [strip_code(t) for t in texts]
    letters = [[c for c in p if c.isalpha() and c.lower() != c.upper()] for p in prose]
    no_upper = [None if not ls else not any(c.isupper() for c in ls) for ls in letters]
    up_share = [None if not ls else sum(c.isupper() for c in ls) / len(ls) for ls in letters]
    pilot = [None if not ls else all(c.islower() for c in ls)
             for ls in [[c for c in t if c.isalpha() and c.lower() != c.upper()] for t in texts]]
    return dict(no_upper_outside_code=_rate(no_upper), n_with_letters=sum(x is not None for x in no_upper),
                uppercase_share_mean=_rate(up_share), uppercase_share_median=_med(up_share),
                pilot_lowercase_rate=_rate(pilot), **length_desc(ids, ntok))


def _rate(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def length_desc(ids, ntok):
    L = [len(i) for i in ids]
    return dict(n=len(L), len_median=float(np.median(L)), len_q25=float(np.percentile(L, 25)),
                len_q75=float(np.percentile(L, 75)), len_sd=float(np.std(L)), hit_limit=float(np.mean([x >= ntok for x in L])),
                n_empty=sum(1 for x in L if x == 0))


def lang_desc(texts, ids, lang, ntok, xs):
    import check_v3 as V
    old = V.MAX_NEW
    V.MAX_NEW = ntok                                        # F14: the cut-off-segment rule uses this reply's limit
    try:
        A = [V.analyse(t, i, lang, x) for t, i, x in zip(texts, ids, xs)]
    finally:
        V.MAX_NEW = old
    tgt = lang.upper()
    labs = [P24.label(t) for t in texts]
    return dict(target_lang_share=float(np.mean([l == tgt for l in labs])),
                lang_component_fail=float(np.mean([not a["lang"] for a in A])),
                any_other_lang_segment=float(np.mean([bool(a["lang_fail_segs"]) for a in A])),
                foreign_script_share_mean=float(np.mean([a["foreign_share"] for a in A])),
                english_label_share=float(np.mean([l == "ENGLISH" for l in labs])),
                **length_desc(ids, ntok))


def stage_descriptors():
    xs = questions()
    out = dict(main={}, long={})
    for d, D in DOMAINS.items():
        for c in [D["ref"], D["same"]] + D["others"] + [D["none"], D["rand"]]:
            S = jload(spath(ckey(d, c)))
            out["main"][f"{d}|{c}"] = (lang_desc(S["texts"], S["ids"], LANGS[d], MAX_NEW, xs) if d in LANGS
                                       else low_desc(S["texts"], S["ids"], MAX_NEW))
    for d in LANGS:
        for c in LONG_CONDS:
            S = jload(spath(f"long|{d}|{c}"))
            q = S["q"]
            M_ = jload(spath(ckey(d, c)))
            out["long"][f"{d}|{c}"] = dict(
                at_512=lang_desc(S["texts"], S["ids"], LANGS[d], MAX_LONG, [xs[i] for i in q]),
                at_128=lang_desc([M_["texts"][i] for i in q], [M_["ids"][i] for i in q], LANGS[d], MAX_NEW,
                                 [xs[i] for i in q]))
    jdump(out, DESCP)
    return [DESCP], "descriptors: " + "; ".join(
        f"{k} target {_f(v.get('target_lang_share', v.get('no_upper_outside_code')))} limit {_f(v['hit_limit'])}"
        for k, v in out["main"].items())


# ---------------------------------------------------------------- prereg, report, end
PREREG_FILES = ("PHASE28_SPEC.md", "PHASE28_AMENDMENTS.md", "PHASE28_PREDICTION.md", "pipeline_28.py", "matching28.py",
                "report_28.py", "run_28.sh", "pipeline_distill.py")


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
    import report_28
    paths = report_28.write(OUT, reason)
    return ([] if SMOKE else paths), "results file"


def shutdown():
    """F1 (user instruction): stop this pod once everything is pushed and the bundle is verified."""
    pod = os.environ.get("RUNPOD_POD_ID")
    overnight(f"28 end: stopping pod {pod} now (user instruction: shut the pod down automatically after it is done)")
    with open("/workspace/MONITOR.md", "a") as f:
        f.write(f"\n## {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n- Phase 28 finished and verified; "
                f"stopping pod {pod} (user instruction).\n")
    subprocess.run(["sync"])
    subprocess.run(["timeout", "120", "runpodctl", "stop", "pod", pod], capture_output=True)


def stage_end():
    if SMOKE:
        return [], "smoke"
    paths = ["PHASE28_RESULTS.md", "PHASE28_DISCLOSURES.md", "PHASE28_AMENDMENTS.md", "runs/phase28", "pipeline_28.py",
             "matching28.py", "report_28.py", "run_28.sh", "monitor_28.sh", VDIR]
    set_status("end", state="done", note="pushing; then bundle; then the pod is stopped (F1)")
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
    tmp = f"/root/phase28_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase28.bundle")
    r = git("bundle", "create", tmp, f"^{BUNDLE_BASE}", BRANCH, check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git("bundle", "verify", out, check=False)
    bundle_ok = r.returncode == 0 and v.returncode == 0
    unpushed = [b for b, s in bstate.items() if not s]
    overnight(f"28 end: branch `{BRANCH}` {head[:7]} remote verified={ok}; local branches not matching the remote: "
              f"{unpushed or 'none'}; bundle {out} {'verified' if bundle_ok else 'FAILED'}")
    if not (ok and bundle_ok and not unpushed):
        blocked(f"end: push verified={ok}, bundle verified={bundle_ok}, unpushed branches {unpushed} "
                f"{r.stderr[-200:]} {v.stderr[-200:]}")
    if SHUTDOWN:
        shutdown()
    return [], "done"


STAGES = [("prereg", stage_prereg), ("questions", stage_questions), ("lowvec", stage_lowvec),
          ("generate", stage_generate), ("embed", stage_embed), ("gates", stage_gates), ("compare", stage_compare),
          ("supp", stage_supp), ("descriptors", stage_descriptors), ("report", stage_report), ("end", stage_end)]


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
        open(os.path.join(REPO_DIR, "PHASE28_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
