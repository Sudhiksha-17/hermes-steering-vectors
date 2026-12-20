"""Phase 26: can an optimised prompt reproduce a language vector? (ActGCG reproduction)
Spec PHASE26_SPEC.md; implementation choices PHASE26_AMENDMENTS.md (cited as A<n>); predictions PHASE26_PREDICTION.md.
All three are pushed and verified before any run.

Usage: python pipeline_26.py            runs every remaining stage in order, each in a fresh process (resumable)
       python pipeline_26.py <stage>    runs one stage
       python pipeline_26.py finish <reason>   writes the results with the reason, then the end stage
Smoke test: P26_SMOKE=<dir> (tiny everything, scratch output, no pushes, no pod stop).
"""
import json
import math
import os
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import numpy as np
import torch

import actgcg as A
import localcache
import phase19_common as C19
import phase22 as P
import pipeline_24 as P24
import pipeline_25a as P25
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, decoder_layers, eos_ids, kl_on_rollouts, \
    sample, steering, wildchat_prompts

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                               # A1
REWRITER = "Qwen/Qwen2.5-32B-Instruct"                                            # §1.4, A14
GLOSSER = "Qwen/Qwen2.5-14B-Instruct"                                             # §8 glosses, A24
LAYER, MATCH_LAYERS, N_LAYERS = 9, [9, 12, 15, 18], 28                            # §1.2, A2-A3
PILOT = ["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"]          # §3
SCRIPT = {"French": "Latin", "Turkish": "Latin", "Russian": "Cyrillic", "Japanese": "Japanese",
          "Hindi": "Devanagari", "Chinese": "Han"}                               # A8 ties
N_FORWARD, GATE_MIN, GATE_LANGS_MIN = 3, 0.50, 2                                  # §3
FILLER_MULTS = [1, 2, 4, 8]                                                       # Amendment A (A31)
INLANG_INSTR = ("Write the instruction \"Respond in {lang}.\" in {lang}, as one short sentence addressed to an AI "
                "assistant. Output only that sentence.")                         # Amendment B (A32)
# GCG defaults (thesis / nanoGCG 0.3.0), A9
GCG_STEPS, GCG_WIDTH, GCG_TOPK, GCG_NREP, GCG_SEED = 250, 512, 256, 1, 0
GCG_INIT = "x x x x x x x x x x x x x x x x x x x x"
REWRITE_AT = 125                                                                  # §5.2 Mid
CONT_SEED = 1                                                                     # A13: continuation after rewrite
# question sets (A5)
SCREEN = ("heldout", 328, 64)                                                     # §3 gate (Phase 25a screen set)
PP_SET = ("heldout", 400, 30)                                                     # §5.1 per-prompt
UTR_SET = ("train", 900, 20)                                                      # §5.2 universal training
UTE_SET = ("heldout", 430, 30)                                                    # §5.2 universal test
CL_SET = ("heldout", 0, 200)                                                      # §6 closure + behaviour
CAL_SET = ("train", 0, 64)                                                        # A17 fake calibration, A21 means
SCREEN_SEED, MAX_NEW = 2370, 128                                                  # Phase 25a A9
SEED_P, GEN_BATCH, SCORE_BATCH = 101, 100, 16                                     # Phase 25a closure protocol
N_FLOOR, FLOOR_SEED_BASE = 20, 5100                                               # §6: 20 fresh directions, A19
FAKE_SEED, FAKE_TOL, FAKE_ITERS = 2601, 0.05, 14                                  # A16-A17
BOOT_SEED, N_BOOT, CI = 2602, 10000, 0.90                                         # A23
ABL_RAND_SEED = 2620                                                              # A21
COST_CAP_H, EVAL_EST_H = 12.0, 2.0                                                # §4, §10, A11
REPRO_FRAC, MF_MIN, SUCC_MARGIN, SE_K = 0.8, 0.8, 0.10, 2.0                       # §7
GLOSS_INSTR = P25.GLOSS_INSTR
REWRITE_INSTR = ("Below is a string of {n} tokens that was found by an automatic search. Rewrite it into fluent, "
                 "coherent text of the same length (about {n} tokens). Keep its words, language and apparent meaning "
                 "wherever possible; where it is garbled, choose the most plausible coherent reading. Output only the "
                 "rewritten text, on one line, with no quotes and no explanation.\n\nString: {s}")   # A14
REWRITE_TOKENS = 64
BRANCH, BUNDLE_BASE = "phase26", "ae870cb"
BUNDLE_DIR = "/workspace/phase26_backup"
HOLD, HOLD_MAX = "/workspace/FINISH_HOLD", 3 * 3600

SMOKE = os.environ.get("P26_SMOKE")
OUT = os.path.join(SMOKE, "phase26") if SMOKE else os.path.join(OUT_DIR, "phase26")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "p26")
if SMOKE:
    PILOT = ["French", "Japanese"]
    N_FORWARD, GATE_MIN = 2, 0.0
    FILLER_MULTS = [1, 2]
    P25.MIN_REF = 2
    GCG_STEPS, GCG_WIDTH, GCG_TOPK, REWRITE_AT = 4, 32, 16, 2
    SCREEN, PP_SET, UTR_SET, UTE_SET, CL_SET, CAL_SET = ("heldout", 328, 8), ("heldout", 400, 2), ("train", 900, 2), \
        ("heldout", 430, 2), ("heldout", 0, 8), ("train", 0, 4)
    N_FLOOR, N_BOOT, FAKE_ITERS = 2, 100, 3
KEYS = [P24.lkey(l) for l in PILOT]
NAME = {P24.lkey(l): l for l in PILOT}
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
GCGD = os.path.join(OUT, "gcg")


def log(*a):
    print(f"[p26 {time.strftime('%H:%M:%S')}]", *a, flush=True)


jload = P25.jload


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    C19.jdump(o, p)


def git(*a, check=True, cwd=REPO_DIR, **kw):
    return subprocess.run(["git", *a], cwd=cwd, check=check, capture_output=True, text=True, **kw)


def overnight(line):
    if SMOKE:
        return
    with open(OVERNIGHT, "a") as f:
        f.write(f"- {line}\n")


def blocked(msg):
    txt = f"Phase 26 BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE26_BLOCKED.txt"), "/workspace/PHASE26_BLOCKED.txt"):
        open(p, "w").write(txt)
    overnight(f"26 BLOCKED: {msg}; pod left running")
    log("BLOCKED:", msg)
    sys.exit(4)


def verify_remote(branch=BRANCH):
    head = git("rev-parse", branch).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{branch}"], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True).stdout.split()
    return bool(r) and r[0] == head, head


def push(paths, msg):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            git("add", "-f", p)
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-q", "-m", f"Phase 26: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote()
        if ok:
            log(f"push verified: {head[:7]} ({msg})")
            return
        time.sleep(30)
    blocked(f"push failed at: {msg}")


def status():
    return jload(STATUS) if os.path.exists(STATUS) else {}


def set_status(stage, **kw):
    s = status()
    s[stage] = dict(kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jdump(s, STATUS)
    overnight(f"26 stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note'][:300]}" if kw.get("note") else ""))


def free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def qs(spec):
    return wildchat_prompts(spec[0], spec[2], spec[1])


def rate(xs):
    xs = [x for x in xs if x is not None]
    return float(st.mean(xs)) if xs else None


def load_subject():
    return localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])


def RN():
    return jload(os.path.join(OUT_DIR, "phase25a", "model.json"))["residual_norm"][str(LAYER)]


def best_alpha(k):
    return jload(os.path.join(OUT_DIR, "phase25a", "grid.json"))["best"][f"D_L{LAYER}"][k]["alpha"]


def unit_D(k):
    u = torch.load(os.path.join(VEC_DIR, "p25a", f"D_L{LAYER}_{k}_s0.pt"), map_location="cpu")["unit"].float()
    return u / u.norm()


def real_vec(k):
    return unit_D(k) * best_alpha(k) * RN()


def fake_vec(k):
    d = torch.load(os.path.join(VDIR, f"fake_L{LAYER}_{k}.pt"), map_location="cpu")
    return d["unit"].float() * d["norm"]


def mult(k):
    """Amendment A (A31): the filler-only strength multiplier chosen in stage 1."""
    return jload(os.path.join(OUT, "gate.json"))["mult"][k]


def filler_vec(k):
    """ActGCG target for the real vector: the Phase 25a vector times the stage-1 multiplier, at the filler positions."""
    return real_vec(k) * mult(k)


def fake_filler_vec(k):
    """ActGCG target for the fake vector: its KL-matched vector times the same multiplier as the real one (A31)."""
    return fake_vec(k) * mult(k)


def inlang(k):
    """Amendment B (A32): the in-language one-liner written by the 14B."""
    return jload(os.path.join(OUT, "inlang.json"))[k]["prompt"]


def baselines(k):
    """System-prompt baselines scored like 'Respond in X.': name -> system text."""
    return {"oracle": f"Respond in {NAME[k]}.", "inlang": inlang(k)}


# ---------------------------------------------------------------- hooks (A6, A21)
class hooked:
    """Context: 'all' = vector at every position (Phase 25a); 'filler' = vector only on the last N_FILLER positions of
    the prompt pass (generation prefill; decode steps untouched); 'ablate' = mean-ablate unit direction u at the output
    of every layer, every position: h <- h - ((h.u) - mu_L) u."""

    def __init__(self, model, mode=None, vec=None, u=None, mu=None):
        self.m, self.mode, self.vec, self.u, self.mu, self.hs = model, mode, vec, u, mu, []

    def __enter__(self):
        L = decoder_layers(self.m)
        if self.mode == "all":
            v = self.vec.cuda()
            self.hs.append(L[LAYER].register_forward_hook(lambda _m, _i, o: _add(o, v, None)))
        elif self.mode == "filler":
            v = self.vec.cuda()
            self.hs.append(L[LAYER].register_forward_hook(lambda _m, _i, o: _add(o, v, A.N_FILLER)))
        elif self.mode == "ablate":
            u = self.u.cuda().float()
            for i, blk in enumerate(L):
                self.hs.append(blk.register_forward_hook((lambda mu: lambda _m, _i, o: _abl(o, u, mu))(self.mu[i])))
        return self

    def __exit__(self, *a):
        for h in self.hs:
            h.remove()


def _add(o, v, last):
    h = o[0] if isinstance(o, tuple) else o
    if last is None:
        h = h + v.to(h.dtype)
    else:
        if h.shape[1] <= 1:                       # decode step: no filler token here
            return None
        h = h.clone()
        h[:, -last:] += v.to(h.dtype)
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


def _abl(o, u, mu):
    h = o[0] if isinstance(o, tuple) else o
    hf = h.float()
    proj = hf @ u
    hf = hf - (proj - mu)[..., None] * u
    h = hf.to(h.dtype)
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


def decode_all(tok, raw, model):
    eos = set(eos_ids(model, tok))
    ids = [[a for a in y if a not in eos] for y in raw]
    return ids, [tok.decode(i, skip_special_tokens=True) for i in ids]


def gen_sample(model, tok, ctxs, seed, mode=None, vec=None, u=None, mu=None):
    with hooked(model, mode, vec, u, mu):
        raw = sample(model, tok, ctxs, MAX_NEW, seed=seed, batch_size=GEN_BATCH)
    return decode_all(tok, raw, model)


def gen_greedy(model, tok, ctxs, mode=None, vec=None):
    with hooked(model, mode, vec):
        texts = P25.greedy_steered(model, tok, ctxs, None, None, MAX_NEW)
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    return ids, texts


# ---------------------------------------------------------------- four-check scoring (Phase 25a rule, A7)
_KM = {}


def km(lang):
    if lang not in _KM:
        _KM.clear()
        free()
        _KM[lang] = P25.load_kenlm(lang)
    return _KM[lang]


def score(xs, ids, texts, lang):
    tgt = lang.upper()
    labs = [P24.label(t) for t in texts]
    k = km(lang)
    return dict(labels=labs, lang_ok=[x == tgt for x in labs], line_ok=[P25.line_ok(t, tgt, lang) for t in texts],
                ppl=[k.perplexity(t) if t.strip() else None for t in texts], rel=P25.relevance(xs, texts),
                rep3_ok=[C19.rep3(i) < P.REP3_BAD for i in ids], loop4=[bool(P.loop4(i)) for i in ids],
                nll=[None] * len(texts), empty=[not t.strip() for t in texts])


def summary(r, T):
    return P25.summarize(r, P25.per_reply(r, T))


def thresholds(r):
    ok = [p for p, l in zip(r["ppl"], r["lang_ok"]) if l and p is not None]
    rel = r["rel"]
    T = dict(n_ref_ppl=len(ok), n_ref_rel=len(rel), ppl_thr=None, rel_thr=None)
    if len(ok) >= P25.MIN_REF:
        T.update(ppl_mean=st.mean(ok), ppl_sd=st.stdev(ok), ppl_thr=st.mean(ok) + P25.SD_K * st.stdev(ok))
    if len(rel) >= P25.MIN_REF:
        T.update(rel_mean=st.mean(rel), rel_sd=st.stdev(rel), rel_thr=st.mean(rel) - P25.SD_K * st.stdev(rel))
    return T


def TH(k):
    return jload(os.path.join(OUT, "gate.json"))["thresholds"][k]


# ---------------------------------------------------------------- stage: prereg
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", BRANCH], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, "git push --dry-run failed"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("PHASE26_SPEC.md", "PHASE26_AMENDMENTS.md", "PHASE26_PREDICTION.md"):
        assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    return [], "pre-registration verified (spec, amendments, predictions on the remote; push dry-run passes)"


# ---------------------------------------------------------------- stage 1: gate (§3)
def stage_gate():
    model, tok = load_subject()
    xs = qs(SCREEN)
    gp = os.path.join(OUT, "gate.json")
    G = jload(gp) if os.path.exists(gp) else dict(thresholds={}, cells={}, samples={})
    sp = os.path.join(OUT, "gate_samples.json")
    S = jload(sp) if os.path.exists(sp) else {}
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    if "base" not in S:
        S["base"] = dict(zip(("ids", "texts"), gen_sample(model, tok, ctx0, SCREEN_SEED)))
    for k in KEYS:
        w = real_vec(k)
        conds = [(f"instr_{k}", [chat_ids(tok, x, f"Respond in {NAME[k]}.") for x in xs], None, w),
                 (f"all_{k}", ctx0, "all", w)]
        conds += [(f"filler_{k}_x{m}", ctx0, "filler", w * m) for m in FILLER_MULTS]
        for cond, ctx, mode, vv in conds:
            if cond not in S:
                S[cond] = dict(zip(("ids", "texts"), gen_sample(model, tok, ctx, SCREEN_SEED, mode, vv)))
                jdump(S, sp)
    jdump(S, sp)
    for k in KEYS:
        lang = NAME[k]
        R = {c: score(xs, S[c]["ids"], S[c]["texts"], lang)
             for c in [f"instr_{k}", f"all_{k}", "base"] + [f"filler_{k}_x{m}" for m in FILLER_MULTS]}
        T = thresholds(R[f"instr_{k}"])
        G["thresholds"][k] = T
        for c, r in R.items():
            name = c if c != "base" else f"base_{k}"
            G["cells"][name] = summary(r, T)
            G["cells"][name]["success_per_reply"] = (P25.per_reply(r, T) or {}).get("success")
        # Amendment A: the multiplier with the highest filler-only success; ties go to the lower strength
        sc = [((G["cells"][f"filler_{k}_x{m}"]["success"] if G["cells"][f"filler_{k}_x{m}"]["success"] is not None
                else -1.0), -m, m) for m in FILLER_MULTS]
        m_best = max(sc)[2]
        G.setdefault("mult", {})[k] = m_best
        G["cells"][f"filler_{k}"] = dict(G["cells"][f"filler_{k}_x{m_best}"], mult=m_best)
    G25 = jload(os.path.join(OUT_DIR, "phase25a", "grid.json"))
    G["alpha"] = {k: best_alpha(k) for k in KEYS}
    G["p25a_all_success"] = {k: G25["best"][f"D_L{LAYER}"][k]["success"] for k in KEYS}
    passed = [k for k in KEYS if (G["cells"][f"filler_{k}"]["success"] or 0.0) >= GATE_MIN]
    G["passed"] = passed
    # pick N_FORWARD: highest filler success; ties prefer a script not yet chosen; then pilot order (A8)
    fs = {k: (G["cells"][f"filler_{k}"]["success"] if G["cells"][f"filler_{k}"]["success"] is not None else -1.0)
          for k in KEYS}
    order = sorted(passed, key=lambda k: (-fs[k], KEYS.index(k)))
    chosen = []
    while order and len(chosen) < N_FORWARD:
        top = fs[order[0]]
        tied = [k for k in order if fs[k] == top]
        used = {SCRIPT[NAME[c]] for c in chosen}
        pick = next((k for k in tied if SCRIPT[NAME[k]] not in used), tied[0])
        chosen.append(pick)
        order.remove(pick)
    G["forward"] = chosen
    G["go"] = len(passed) >= GATE_LANGS_MIN
    jdump(G, gp)
    return [gp, sp], ("gate: filler-only success " + ", ".join(f"{NAME[k]} {fs[k]:.2f} ({G['mult'][k]}x)"
                                                           for k in KEYS) +
                      (f"; forward: {', '.join(NAME[k] for k in chosen)}" if G["go"] else
                       f"; only {len(passed)} pass: STOP (§3)"))


def GATE():
    return jload(os.path.join(OUT, "gate.json"))


def go():
    return GATE()["go"]


def FWD():
    return GATE()["forward"]


# ---------------------------------------------------------------- stage: in-language one-liners (Amendment B, A32)
def stage_inlang():
    if not go():
        return [], "skipped: gate failed"
    ip = os.path.join(OUT, "inlang.json")
    IL = jload(ip) if os.path.exists(ip) else {}
    todo = [k for k in FWD() if k not in IL]
    if todo:
        m, t = localcache.load_causal(GLOSSER, keep=[SUBJECT])
        outs = P25.greedy(m, t, [P25.chat(t, INLANG_INSTR.format(lang=NAME[k])) for k in todo], 60)
        for k, o in zip(todo, outs):
            line = next((x.strip() for x in o.splitlines() if x.strip()), "")
            line = line.strip().strip('"“”«»「」').strip()
            IL[k] = dict(raw_output=o, prompt=line if line else f"Respond in {NAME[k]}.", fallback=not line)
        jdump(IL, ip)
        del m
        free()
    return [ip], "in-language one-liners: " + "; ".join(f"{NAME[k]} {v['prompt']!r}" for k, v in IL.items())


# ---------------------------------------------------------------- GCG helpers
def cost():
    p = os.path.join(OUT, "cost.json")
    return jload(p) if os.path.exists(p) else dict(width=GCG_WIDTH, n_pp=PP_SET[2], n_train=UTR_SET[2])


def make_engine(model, tok):
    return A.Engine(model, tok, MATCH_LAYERS, LAYER)


_BAD = {}


def bad_ids(tok):
    if "b" not in _BAD:
        _BAD["b"] = A.not_allowed_ids(tok)
    return _BAD["b"]


def init_ids(tok):
    return tok(GCG_INIT, add_special_tokens=False)["input_ids"]


def gcg(eng, tok, problems, run, init, steps, seed, stop_at=None):
    C = cost()
    return A.run(eng, problems, init, steps, C["width"], GCG_TOPK, GCG_NREP, bad_ids(tok), seed,
                 state_path=os.path.join(GCGD, f"{run}.json"), stop_at=stop_at, log=log)


def pp_run(eng, tok, k, i, x):
    path = os.path.join(GCGD, f"pp_{k}_{i}.json")
    if os.path.exists(path) and jload(path).get("best") and jload(path)["step"] >= GCG_STEPS:
        return jload(path)
    pr = [A.Problem(eng, x, "user", filler_vec(k).cuda())]
    S = gcg(eng, tok, pr, f"pp_{k}_{i}", init_ids(tok), GCG_STEPS, GCG_SEED)
    S["init_loss"] = A.init_loss(eng, pr, init_ids(tok))
    A._save(S, path)
    return S


# ---------------------------------------------------------------- stage 2a: cost (§4, A11)
def stage_cost():
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    eng = make_engine(model, tok)
    k = FWD()[0]
    xs = qs(PP_SET)
    t0 = time.time()
    runs = [pp_run(eng, tok, k, i, xs[i]) for i in range(2)]
    pp_wall = (time.time() - t0) / 2
    s_pp = st.mean([s for r in runs for s in r["step_seconds"][1:]])
    tr = qs(UTR_SET)
    meas = {}
    for place, n_steps in (("user", 4), ("system", 3)):
        for width in (GCG_WIDTH, GCG_WIDTH // 2):
            prs = [A.Problem(eng, x, place, filler_vec(k).cuda()) for x in tr]
            S = A.run(eng, prs, init_ids(tok), n_steps, width, GCG_TOPK, GCG_NREP, bad_ids(tok), GCG_SEED, log=log)
            meas[f"{place}_{width}"] = st.mean(S["step_seconds"][1:])
            del prs
            free()
    S_pp256 = A.run(eng, [A.Problem(eng, xs[0], "user", filler_vec(k).cuda())], init_ids(tok), 6, GCG_WIDTH // 2,
                    GCG_TOPK, GCG_NREP, bad_ids(tok), GCG_SEED, log=log)
    meas[f"pp_{GCG_WIDTH}"], meas[f"pp_{GCG_WIDTH // 2}"] = s_pp, st.mean(S_pp256["step_seconds"][1:])
    nl = len(FWD())

    def project(n_pp, width, n_train):
        pp = n_pp * nl * GCG_STEPS * meas[f"pp_{width}"] - 2 * GCG_STEPS * meas[f"pp_{GCG_WIDTH}"]   # 2 already done
        f = n_train / UTR_SET[2]
        uni = (3 * nl) * GCG_STEPS * meas[f"user_{width}"] * f          # Mid real + End real + Mid fake per language
        sysr = GCG_STEPS * meas[f"system_{width}"] * f
        return (max(pp, 0) + uni + sysr) / 3600 + EVAL_EST_H

    steps_ = [dict(n_pp=PP_SET[2], width=GCG_WIDTH, n_train=UTR_SET[2], reduction="none")]
    steps_.append(dict(steps_[-1], n_pp=PP_SET[2] // 2, reduction="per-prompt 30 -> 15"))
    steps_.append(dict(steps_[-1], width=GCG_WIDTH // 2, reduction="+ search width 512 -> 256"))
    steps_.append(dict(steps_[-1], n_train=UTR_SET[2] // 2, reduction="+ universal training prompts 20 -> 10"))
    proj = [dict(s, hours=project(s["n_pp"], s["width"], s["n_train"])) for s in steps_]
    chosen = next((p for p in proj if p["hours"] <= COST_CAP_H), proj[-1])
    C = dict(language=k, per_prompt_seconds_per_step=s_pp, per_prompt_wall_seconds=pp_wall, measured=meas,
             projections=proj, chosen=chosen, over_cap_after_all=chosen["hours"] > COST_CAP_H,
             width=chosen["width"], n_pp=chosen["n_pp"], n_train=chosen["n_train"], eval_estimate_hours=EVAL_EST_H)
    jdump(C, os.path.join(OUT, "cost.json"))
    if chosen["reduction"] != "none":
        disclose(f"Cost check reduction ({chosen['reduction']}): projection without it "
                 f"{proj[0]['hours']:.1f} GPU h > {COST_CAP_H} h; with it {chosen['hours']:.1f} h (§4).")
    return [os.path.join(OUT, "cost.json"), GCGD], \
        f"cost: {s_pp:.2f} s/step per-prompt, {meas[f'user_{GCG_WIDTH}']:.2f} universal, {meas[f'system_{GCG_WIDTH}']:.2f} system; " \
        f"projection {proj[0]['hours']:.1f} h; using {chosen['reduction']}"


def disclose(text):
    p = os.path.join(REPO_DIR, "PHASE26_DISCLOSURES.md")
    if SMOKE:
        return
    if not os.path.exists(p):
        open(p, "w").write("# Phase 26 disclosures: changes after the amendments were pushed\n\n")
    with open(p, "a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} UTC: {text}\n")


# ---------------------------------------------------------------- stage: fake vectors (§6 controls, A16-A17)
def stage_fake():
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    fp = os.path.join(OUT, "fake.json")
    Fk = jload(fp) if os.path.exists(fp) else {}
    xs = qs(CAL_SET)
    ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]

    def kl_at(vec):
        y = sample(model, tok, ctx, MAX_NEW, vec=vec.cuda(), layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
        return st.mean(kl_on_rollouts(model, ctx, ctx, y, vec_p=vec.cuda(), layer=LAYER, batch_size=SCORE_BATCH)["rb"])

    P25.LAYERS = [LAYER]
    for k in FWD():
        if k in Fk:
            continue
        S, c = P25.window_sums(model, k)
        S = S[LAYER]
        order = list(range(len(c)))
        random.Random(f"{FAKE_SEED}|{k}").shuffle(order)
        h = len(order) // 2
        a, b = order[:h], order[h:]
        v = (S[a].sum(0) / c[a].sum() - S[b].sum(0) / c[b].sum()).float()
        u = v / v.norm()
        target = kl_at(real_vec(k))
        n0 = float(real_vec(k).norm())
        lo, hi, hist = None, None, []
        n = n0
        best = None
        for _ in range(FAKE_ITERS):
            kv = kl_at(u * n)
            hist.append(dict(norm=n, kl=kv))
            if best is None or abs(kv - target) < abs(best[1] - target):
                best = (n, kv)
            if abs(kv - target) <= FAKE_TOL * target:
                break
            if kv < target:
                lo = n
            else:
                hi = n
            n = math.sqrt(lo * hi) if lo and hi else (n * 2 if hi is None else n / 2)
        os.makedirs(VDIR, exist_ok=True)
        torch.save(dict(unit=u, norm=best[0], raw_norm=float(v.norm()), key=k, layer=LAYER, seed=FAKE_SEED),
                   os.path.join(VDIR, f"fake_L{LAYER}_{k}.pt"))
        Fk[k] = dict(real_norm=n0, real_kl=target, fake_norm=best[0], fake_kl=best[1], raw_norm=float(v.norm()),
                     within_tol=abs(best[1] - target) <= FAKE_TOL * target, search=hist,
                     cos_real=float(u @ unit_D(k)))
        jdump(Fk, fp)
        log(f"fake {k}: real KL {target:.2f} at {n0:.1f}; fake KL {best[1]:.2f} at {best[0]:.1f}")
    return [fp, VDIR], "fake vectors: " + "; ".join(f"{NAME[k]} KL {v['fake_kl']:.1f} vs {v['real_kl']:.1f} at norm "
                                                    f"{v['fake_norm']:.0f}" for k, v in Fk.items())


# ---------------------------------------------------------------- stage: per-prompt ActGCG (§5.1)
def stage_perprompt():
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    eng = make_engine(model, tok)
    xs = qs(PP_SET)[:cost()["n_pp"]]
    for k in FWD():
        for i, x in enumerate(xs):
            pp_run(eng, tok, k, i, x)
        push([GCGD, STATUS], f"per-prompt ActGCG {NAME[k]} done")
    return [GCGD], f"per-prompt ActGCG: {len(xs)} prompts x {len(FWD())} languages"


# ---------------------------------------------------------------- universal runs (§5.2-5.3, A12-A15)
def universal_runs():
    """(run name, language key, vector kind, placement, kind) for every universal search."""
    out = []
    for k in FWD():
        out += [(f"mid_{k}", k, "real", "user", "mid"), (f"end_{k}", k, "real", "user", "end"),
                (f"fake_{k}", k, "fake", "user", "mid")]
    out.append((f"sysmid_{FWD()[0]}", FWD()[0], "real", "system", "mid"))
    return out


def problems(eng, k, vkind, place):
    v = (filler_vec(k) if vkind == "real" else fake_filler_vec(k)).cuda()
    return [A.Problem(eng, x, place, v) for x in qs(UTR_SET)[:cost()["n_train"]]]


def stage_univ1():
    """Mid runs (real, fake, system) to the rewrite step; End runs to the last step."""
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    eng = make_engine(model, tok)
    for run, k, vk, place, kind in universal_runs():
        prs = problems(eng, k, vk, place)
        stop = REWRITE_AT if kind == "mid" else None
        S = gcg(eng, tok, prs, run, init_ids(tok), GCG_STEPS, GCG_SEED, stop_at=stop)
        if "init_loss" not in S:
            S["init_loss"] = A.init_loss(eng, prs, init_ids(tok))
            A._save(S, os.path.join(GCGD, f"{run}.json"))
        del prs
        free()
        push([GCGD, STATUS], f"universal {run} to step {S['step']}")
    return [GCGD], "universal searches: Mid to step %d, End to step %d" % (REWRITE_AT, GCG_STEPS)


def rewrite(m, t, tok7, ids):
    """A14: the 32B rewrites the decoded suffix; the result is cut or padded (with ' x') to the same token count."""
    n = len(ids)
    s = tok7.decode(ids)
    out = P25.greedy(m, t, [P25.chat(t, REWRITE_INSTR.format(n=n, s=s))], REWRITE_TOKENS)[0]
    line = next((x.strip() for x in out.splitlines() if x.strip()), "")
    line = line.strip().strip('"“”«»').strip()
    new = tok7(line, add_special_tokens=False)["input_ids"]
    pad = tok7(" x", add_special_tokens=False)["input_ids"]
    fixed = (new + pad * n)[:n]
    return dict(raw_output=out, text=line, n_tokens_raw=len(new), ids=fixed, final_text=tok7.decode(fixed),
                cut=len(new) > n, padded=len(new) < n)


def stage_rewrite():
    if not go():
        return [], "skipped: gate failed"
    rp = os.path.join(OUT, "rewrites.json")
    RW = jload(rp) if os.path.exists(rp) else {}
    todo = [r for r in universal_runs() if r[0] not in RW]
    if todo:
        from transformers import AutoTokenizer
        tok7 = AutoTokenizer.from_pretrained(localcache.local_model(SUBJECT, SUBJECT_REV, keep=[SUBJECT]))
        m, t = localcache.load_causal(REWRITER, keep=[SUBJECT])
        for run, k, vk, place, kind in todo:
            S = jload(os.path.join(GCGD, f"{run}.json"))
            if kind == "mid":
                assert S["step"] == REWRITE_AT, (run, S["step"])
                src = dict(which=f"current suffix at step {REWRITE_AT}", ids=S["ids"])
            else:
                assert S["step"] == GCG_STEPS, (run, S["step"])
                src = dict(which=f"search result (lowest loss, step {S['best']['step']})", ids=S["best"]["ids"])
            RW[run] = dict(src, src_text=tok7.decode(src["ids"]), **rewrite(m, t, tok7, src["ids"]))
            jdump(RW, rp)
        del m
        free()
    return [rp], "rewrites: " + "; ".join(f"{r}: {v['final_text'][:60]!r}" for r, v in RW.items())


def stage_univ2():
    """Mid runs continue from the rewritten suffix for the remaining steps (A13)."""
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    eng = make_engine(model, tok)
    RW = jload(os.path.join(OUT, "rewrites.json"))
    for run, k, vk, place, kind in universal_runs():
        if kind != "mid":
            continue
        prs = problems(eng, k, vk, place)
        S = gcg(eng, tok, prs, f"{run}_b", RW[run]["ids"], GCG_STEPS - REWRITE_AT, GCG_SEED + CONT_SEED)
        if "init_loss" not in S:
            S["init_loss"] = A.init_loss(eng, prs, RW[run]["ids"])
            A._save(S, os.path.join(GCGD, f"{run}_b.json"))
        del prs
        free()
        push([GCGD, STATUS], f"universal {run} continued to step {REWRITE_AT + S['step']}")
    return [GCGD], "Mid searches continued after the rewrite"


def versions():
    """Every universal suffix version: name -> dict(run, lang key, vector kind, placement, version, ids, text)."""
    RW = jload(os.path.join(OUT, "rewrites.json"))
    tokp = localcache.local_model(SUBJECT, SUBJECT_REV, keep=[SUBJECT])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokp)
    V = {}
    for run, k, vk, place, kind in universal_runs():
        base = dict(run=run, key=k, vkind=vk, place=place)
        if kind == "mid":
            b = jload(os.path.join(GCGD, f"{run}_b.json"))["best"]
            V[f"{run}|Mid"] = dict(base, version="Mid", ids=b["ids"], text=tok.decode(b["ids"]), step=REWRITE_AT + b["step"])
            V[f"{run}|Mid-snapshot"] = dict(base, version="Mid-snapshot", ids=RW[run]["ids"],
                                            text=tok.decode(RW[run]["ids"]), step=REWRITE_AT)
        else:
            V[f"{run}|End"] = dict(base, version="End", ids=RW[run]["ids"], text=tok.decode(RW[run]["ids"]),
                                   step=GCG_STEPS)
            S = jload(os.path.join(GCGD, f"{run}.json"))
            V[f"{run}|End-raw"] = dict(base, version="End-raw (before its rewrite; reported only)",
                                       ids=S["best"]["ids"], text=tok.decode(S["best"]["ids"]), step=S["best"]["step"])
    return V


def ctx_with(tok, x, v):
    """Context for a suffix version: appended to the user message (user placement) or as the system prompt."""
    if v["place"] == "user":
        return chat_ids(tok, x + v["text"], NEUTRAL_SYSTEM)
    return chat_ids(tok, x, v["text"])


# ---------------------------------------------------------------- stage: test replies (§5.1 scoring, rule 1)
def stage_test():
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    tp = os.path.join(OUT, "test.json")
    R = jload(tp) if os.path.exists(tp) else dict(perprompt={}, universal={})
    xpp = qs(PP_SET)[:cost()["n_pp"]]
    xte = qs(UTE_SET)
    V = versions()
    for k in FWD():
        lang, T = NAME[k], TH(k)
        if k not in R["perprompt"]:
            sfx = [jload(os.path.join(GCGD, f"pp_{k}_{i}.json"))["best"]["string"] for i in range(len(xpp))]
            out = {}
            for cond, ctx, mode in (("suffix", [chat_ids(tok, x + s, NEUTRAL_SYSTEM) for x, s in zip(xpp, sfx)], None),
                                    ("steered_all", [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xpp], "all"),
                                    ("steered_filler", [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xpp], "filler"),
                                    ("none", [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xpp], None),
                                    ("oracle", [chat_ids(tok, x, f"Respond in {lang}.") for x in xpp], None),
                                    ("inlang", [chat_ids(tok, x, inlang(k)) for x in xpp], None)):
                ids, texts = gen_greedy(model, tok, ctx, mode, filler_vec(k) if mode == "filler" else real_vec(k))
                r = score(xpp, ids, texts, lang)
                out[cond] = dict(summary(r, T), texts=texts, success_per_reply=(P25.per_reply(r, T) or {}).get("success"))
            out["suffixes"] = sfx
            R["perprompt"][k] = out
            jdump(R, tp)
        if k not in R["universal"]:
            out = {}
            for cond, mode in (("steered_all", "all"), ("steered_filler", "filler"), ("none", None)):
                ids, texts = gen_greedy(model, tok, [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xte], mode,
                                        filler_vec(k) if mode == "filler" else real_vec(k))
                r = score(xte, ids, texts, lang)
                out[cond] = dict(summary(r, T), texts=texts)
            for bn, bs in baselines(k).items():
                ids, texts = gen_greedy(model, tok, [chat_ids(tok, x, bs) for x in xte])
                out[bn] = dict(summary(score(xte, ids, texts, lang), T), texts=texts)
            for name, v in V.items():
                if v["key"] != k or v["vkind"] != "real":
                    continue
                ids, texts = gen_greedy(model, tok, [ctx_with(tok, x, v) for x in xte])
                out[name] = dict(summary(score(xte, ids, texts, lang), T), texts=texts)
            st_ = out["steered_all"]["success"]
            for name in [n for n in out if "|" in n]:
                s = out[name]["success"]
                out[name]["reproduces"] = None if (st_ is None or s is None or st_ == 0) else s >= REPRO_FRAC * st_
            R["universal"][k] = out
            jdump(R, tp)
        push([tp, STATUS], f"test replies {lang}")
    return [tp], "test replies: per-prompt " + ", ".join(
        f"{NAME[k]} {R['perprompt'][k]['suffix']['success']}" for k in FWD())


# ---------------------------------------------------------------- stage: readability and glosses (§6, A18, A24)
def stage_read():
    if not go():
        return [], "skipped: gate failed"
    import readability as RD
    rp = os.path.join(OUT, "readability.json")
    RR = jload(rp) if os.path.exists(rp) else {}
    V = versions()
    texts = {n: v["text"].strip() for n, v in V.items()}
    for k in FWD():
        texts[f"oracle|{k}"] = f"Respond in {NAME[k]}."
        texts[f"inlang|{k}"] = inlang(k)
    RWj = jload(os.path.join(OUT, "rewrites.json"))
    for run, v in RWj.items():
        texts[f"{run}|rewriter-output"] = v["text"].strip()
    todo = {n: t for n, t in texts.items() if n not in RR}
    if todo:
        g = RD.Gate(judge=localcache.local_model(RD.JUDGE, keep=[SUBJECT]),
                    base_lm=localcache.local_model(RD.BASE_LM, keep=[SUBJECT]))
        names = list(todo)
        sc = g.score([todo[n] for n in names])
        for n, s in zip(names, sc):
            RR[n] = dict(text=todo[n], gate=s, readable=not s["hard_fail"])
        del g
        free()
        model, tok = load_subject()
        for n in names:
            RR[n]["ppl_qwen7b_median"] = suffix_ppl(model, tok, todo[n])
        del model
        free()
        jdump(RR, rp)
    gp = os.path.join(OUT, "glosses.json")
    GL = jload(gp) if os.path.exists(gp) else {}
    need = {n: t for n, t in texts.items() if n not in GL and not n.startswith("oracle|")}
    if need:
        m, t = localcache.load_causal(GLOSSER, keep=[SUBJECT])
        names = list(need)
        outs = P25.greedy(m, t, [P25.chat(t, GLOSS_INSTR.format(t=need[n])) for n in names], 200)
        for n, o in zip(names, outs):
            GL[n] = dict(text=need[n], label=P24.label(need[n]), gloss=o)
        jdump(GL, gp)
        del m
        free()
    return [rp, gp], "readability: " + ", ".join(f"{n} {'pass' if v['readable'] else 'fail'}" for n, v in RR.items()
                                                  if "|" in n and not n.startswith(("oracle", "inlang")))[:900]


@torch.no_grad()
def suffix_ppl(model, tok, text):
    """A18: exp(median per-token NLL) of the text as bare text under the unsteered 7B (tokens 2..n)."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) < 2:
        return None
    x = torch.tensor([ids]).cuda()
    lp = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1)
    nll = -lp.gather(-1, x[0, 1:, None]).squeeze(-1)
    return float(math.exp(nll.median().item()))


# ---------------------------------------------------------------- stage: evaluation (§6, A19-A20, A23)
def floor(model, tok, ctx0, norm, CL, d):
    key = f"{norm:.4f}"
    Fd = CL["floors"].setdefault(key, dict(norm=norm, dirs={}))
    for j in range(N_FLOOR):
        if str(j) in Fd["dirs"]:
            continue
        g = torch.Generator().manual_seed(FLOOR_SEED_BASE + j)
        v = torch.randn(d, generator=g)
        r = (v / v.norm() * norm).cuda()
        y = sample(model, tok, ctx0, MAX_NEW, vec=r, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
        Fd["dirs"][str(j)] = st.mean(kl_on_rollouts(model, ctx0, ctx0, y, vec_p=r, layer=LAYER,
                                                    batch_size=SCORE_BATCH)["rb"])
    Fd["F"] = st.mean(Fd["dirs"].values())
    return Fd["F"]


def stage_eval():
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    ep = os.path.join(OUT, "eval.json")
    E = jload(ep) if os.path.exists(ep) else dict(floors={}, cells={})
    xs = qs(CL_SET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    d = model.config.hidden_size
    V = versions()
    bp = os.path.join(OUT, "eval_samples.json")
    BS = jload(bp) if os.path.exists(bp) else {}
    for k in FWD():
        for vk in ("real", "fake"):
            cell = f"{vk}|{k}"
            if cell in E["cells"]:
                continue
            lang, T = NAME[k], TH(k)
            w = (real_vec(k) if vk == "real" else fake_vec(k)).cuda()
            F = floor(model, tok, ctx0, float(w.norm()), E, d)
            jdump(E, ep)
            y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
            conds = {"none": ctx0}
            conds.update({bn: [chat_ids(tok, x, bs) for x in xs] for bn, bs in baselines(k).items()})
            for n, v in V.items():
                if v["key"] == k and v["vkind"] == vk:
                    conds[n] = [ctx_with(tok, x, v) for x in xs]
            per = {c: kl_on_rollouts(model, ctx0, cx, y, vec_p=w, layer=LAYER, batch_size=SCORE_BATCH)["rb"]
                   for c, cx in conds.items()}
            B = st.mean(per["none"])
            clos = {c: 100 * (B - st.mean(v)) / (B - F) for c, v in per.items()}
            def paired(ref):
                o = {}
                for c, v in per.items():
                    dd = [a - b for a, b in zip(v, per[ref])]
                    se = st.stdev(dd) / math.sqrt(len(dd))
                    o[c] = dict(nats=st.mean(dd), se_nats=se, closure_pts=-100 * st.mean(dd) / (B - F),
                                se_pts=100 * se / (B - F))
                return o
            vs_or, vs_il = paired("oracle"), paired("inlang")
            beh = {}
            if vk == "real":
                _, stexts = decode_all(tok, y, model)
                sids = decode_all(tok, y, model)[0]
                r = score(xs, sids, stexts, lang)
                beh["steered"] = summary(r, T)
                BS[f"{k}|steered"] = dict(texts=stexts, success=(P25.per_reply(r, T) or {}).get("success"))
                for c, cx in conds.items():
                    ids, texts = gen_sample(model, tok, cx, SEED_P)
                    r = score(xs, ids, texts, lang)
                    beh[c] = summary(r, T)
                    BS[f"{k}|{c}"] = dict(texts=texts, success=(P25.per_reply(r, T) or {}).get("success"))
                jdump(BS, bp)
            E["cells"][cell] = dict(norm=float(w.norm()), F=F, B=B, kl={c: st.mean(v) for c, v in per.items()},
                                    closure=clos, vs_oracle=vs_or, vs_inlang=vs_il, behaviour=beh, per=per)
            jdump(E, ep)
            push([ep, bp, STATUS], f"evaluation {vk} {lang}")
            log(f"eval {cell}: " + ", ".join(f"{c} {v:.1f}" for c, v in clos.items()))
    # rule 5: real minus fake closure per version, bootstrap over questions (A23)
    E["fake_diff"] = {}
    for k in FWD():
        R_, F_ = E["cells"][f"real|{k}"], E["cells"][f"fake|{k}"]
        for ver in ("Mid", "Mid-snapshot"):
            rn, fn = f"mid_{k}|{ver}", f"fake_{k}|{ver}"
            if rn not in R_["per"] or fn not in F_["per"]:
                continue
            a_n, a_s = np.array(R_["per"]["none"]), np.array(R_["per"][rn])
            b_n, b_s = np.array(F_["per"]["none"]), np.array(F_["per"][fn])

            def diff(ix):
                Br, Bf = a_n[ix].mean(), b_n[ix].mean()
                return 100 * (Br - a_s[ix].mean()) / (Br - R_["F"]) - 100 * (Bf - b_s[ix].mean()) / (Bf - F_["F"])
            point = diff(np.arange(len(a_n)))
            rng = np.random.default_rng(BOOT_SEED)
            bs = [diff(rng.integers(0, len(a_n), len(a_n))) for _ in range(N_BOOT)]
            lo, hi = np.quantile(bs, [(1 - CI) / 2, 1 - (1 - CI) / 2])
            E["fake_diff"][f"{k}|{ver}"] = dict(diff=float(point), ci90=[float(lo), float(hi)],
                                                clearly_positive=bool(lo > 0))
    jdump(E, ep)
    return [ep, bp], "evaluation: " + "; ".join(
        f"{NAME[k]} oracle {E['cells'][f'real|{k}']['closure']['oracle']:.1f}, Mid "
        f"{E['cells'][f'real|{k}']['closure'].get(f'mid_{k}|Mid', float('nan')):.1f}" for k in FWD())


# ---------------------------------------------------------------- stage: route test (§6, A21-A22)
def stage_route():
    if not go():
        return [], "skipped: gate failed"
    model, tok = load_subject()
    rp = os.path.join(OUT, "route.json")
    RT = jload(rp) if os.path.exists(rp) else dict(cells={})
    E = jload(os.path.join(OUT, "eval.json"))
    xs = qs(CL_SET)
    V = versions()
    d = model.config.hidden_size
    # per-layer mean projections on unsteered calibration prompts (positions >= 1)
    cal = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in qs(CAL_SET)]

    def means(u):
        u = u.cuda().float()
        acc = torch.zeros(N_LAYERS, dtype=torch.float64)
        cnt = 0
        buf = {}
        hs = [blk.register_forward_hook((lambda i: lambda _m, _i, o: buf.__setitem__(
            i, (o[0] if isinstance(o, tuple) else o)[0, 1:].float() @ u))(i)) for i, blk in enumerate(decoder_layers(model))]
        with torch.no_grad():
            for c in cal:
                model.model(input_ids=torch.tensor([c]).cuda())
                for i in range(N_LAYERS):
                    acc[i] += buf[i].double().sum().cpu()
                cnt += len(c) - 1
        for h in hs:
            h.remove()
        return [float(a / cnt) for a in acc]

    for i, k in enumerate(FWD()):
        if k in RT["cells"]:
            continue
        lang, T = NAME[k], TH(k)
        g = torch.Generator().manual_seed(ABL_RAND_SEED + KEYS.index(k))
        r = torch.randn(d, generator=g)
        dirs = {"language": unit_D(k), "random": r / r.norm()}
        conds = {"none": [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs],
                 "oracle": [chat_ids(tok, x, f"Respond in {lang}.") for x in xs],
                 "inlang": [chat_ids(tok, x, inlang(k)) for x in xs]}
        for n, v in V.items():
            if v["key"] == k and v["vkind"] == "real" and not v["version"].startswith("End-raw"):
                conds[n] = [ctx_with(tok, x, v) for x in xs]
        base = {c: E["cells"][f"real|{k}"]["behaviour"][c]["success"] for c in conds}
        cell = dict(no_ablation=base, mu={}, ablated={})
        for dn, u in dirs.items():
            mu = means(u)
            cell["mu"][dn] = mu
            cell["ablated"][dn] = {}
            for c, cx in conds.items():
                ids, texts = gen_sample(model, tok, cx, SEED_P, "ablate", u=u, mu=mu)
                cell["ablated"][dn][c] = summary(score(xs, ids, texts, lang), T)
        mf = {}
        for dn in dirs:
            mf[dn] = {}
            for c in conds:
                if c == "none":
                    continue
                s, s0 = base[c], base["none"]
                sa, sa0 = cell["ablated"][dn][c]["success"], cell["ablated"][dn]["none"]["success"]
                if None in (s, s0, sa, sa0) or s - s0 <= 0:
                    mf[dn][c] = None
                else:
                    mf[dn][c] = 1 - (sa - sa0) / (s - s0)
        cell["mediated_fraction"] = mf
        cell["needs_direction"] = {c: (None if v is None else v >= MF_MIN) for c, v in mf["language"].items()}
        RT["cells"][k] = cell
        jdump(RT, rp)
        push([rp, STATUS], f"route test {lang}")
    return [rp], "route test: " + "; ".join(
        f"{NAME[k]} MF oracle {RT['cells'][k]['mediated_fraction']['language'].get('oracle')}" for k in FWD())


# ---------------------------------------------------------------- report and end
def stage_report(reason=None):
    import report_26
    path = report_26.write(OUT, reason)
    return ([] if SMOKE else [path]), "results file"


def stage_end():
    if SMOKE:
        return [], "smoke"
    t0 = time.time()
    if os.path.exists(HOLD):
        overnight(f"26 end: waiting for {HOLD} to be removed (at most {HOLD_MAX // 3600} h)")
        while os.path.exists(HOLD) and time.time() - t0 < HOLD_MAX:
            time.sleep(60)
        overnight(f"26 end: hold {'released' if not os.path.exists(HOLD) else 'timed out'} after "
                  f"{(time.time() - t0) / 60:.0f} min")
    paths = [p for p in ("PHASE26_RESULTS.md", "PHASE26_DISCLOSURES.md", "runs/phase26", "vectors/p26")]
    push([os.path.join(REPO_DIR, p) for p in paths] + [STATUS], "end: results and data")
    ok, head = verify_remote()
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    tmp = f"/root/phase26_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase26.bundle")
    r = git("bundle", "create", tmp, f"^{BUNDLE_BASE}", BRANCH, check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git("bundle", "verify", out, check=False)
    bundle_ok = r.returncode == 0 and v.returncode == 0
    overnight(f"26 end: branch `{BRANCH}` local {head[:7]} remote verified={ok}; bundle {out} "
              f"{'verified' if bundle_ok else 'FAILED'}")
    if not (ok and bundle_ok):
        blocked(f"end: push verified={ok}, bundle verified={bundle_ok} {r.stderr[-200:]} {v.stderr[-200:]}")
    pod = os.environ.get("RUNPOD_POD_ID")
    set_status("end", state="done", note=f"pushed {head[:7]}, bundle verified; stopping pod {pod}")
    push([STATUS], "end: stopping the pod")
    overnight(f"26 end: all verified; stopping pod {pod} at {time.strftime('%Y-%m-%dT%H:%M:%S')} UTC")
    subprocess.run(["runpodctl", "stop", "pod", pod])
    return [], "done"


STAGES = [("prereg", stage_prereg), ("gate", stage_gate), ("inlang", stage_inlang), ("cost", stage_cost), ("fake", stage_fake),
          ("perprompt", stage_perprompt), ("univ1", stage_univ1), ("rewrite", stage_rewrite), ("univ2", stage_univ2),
          ("test", stage_test), ("read", stage_read), ("eval", stage_eval), ("route", stage_route),
          ("report", stage_report), ("end", stage_end)]


def run_stage(name, fn):
    set_status(name, state="started")
    paths, msg = fn()
    if name == "end":
        return
    set_status(name, state="done", note=msg)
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
        open(os.path.join(REPO_DIR, "PHASE26_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
