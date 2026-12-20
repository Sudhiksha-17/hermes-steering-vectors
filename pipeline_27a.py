"""Phase 27a: how much closure is achievable at all? (noise-ceiling check)
Spec PHASE27A_SPEC.md; implementation choices PHASE27A_AMENDMENTS.md (cited as A<n>); predictions PHASE27A_PREDICTION.md.
All three are pushed and verified before any run.

Usage: python pipeline_27a.py            runs every remaining stage in order, each in a fresh process (resumable)
       python pipeline_27a.py <stage>    runs one stage
       python pipeline_27a.py finish <reason>   writes the results with the reason, then the end stage
Smoke test: P27_SMOKE=<dir> (tiny everything, scratch output, no pushes, no pod stop).
"""
import json
import math
import os
import random
import shutil
import statistics as st
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import numpy as np
import torch

import localcache
import phase19_common as C19
import pipeline_24 as P24
import pipeline_25a as P25
import pipeline_26 as P26
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, kl_on_rollouts, sample, wildchat_prompts

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                               # §3, A1
GLOSSER = "Qwen/Qwen2.5-14B-Instruct"                                             # §7 glosses, A22
LAYER = 9                                                                         # §3
PILOT = ["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"]          # §3
CL_SET = ("heldout", 0, 200)                                                      # §3 closure + behaviour
BAR_SET = ("heldout", 328, 64)                                                    # §6.3 main bar set, A12
SEED_P, BAR_SEED, MAX_NEW = 101, 2370, 128                                        # §3, A12
GEN_BATCH, SCORE_BATCH = 100, 16
N_FLOOR, FLOOR_SEED_BASE = 20, 5100                                               # §3 floor, A6
RAND_SEED_BASE = 2770                                                             # §4 random reference, A7
HALF_SEED = P25.HALF_SEED                                                         # 2501, A3
STRENGTHS = {"x0.9": 0.9, "x1.1": 1.1}                                            # §4
CHECK1_TOL, CHECK2_MAX, CHECK3_K = 0.5, 10.0, 2.0                                 # §5, A9
FW_ROW0, FW_N, FW_TOK = 25000, 64, 128                                            # §6.3 secondary bar, A13
BLIND_N, BLIND_Q_SEED, BLIND_SHUF = 8, 2771, "2772"                               # §7.1, A17
BLIND_CONDS = ["target", "halfA", "M", "inlang", "oracle"]                        # §7.1
FLAG_N, FLAG_SEED, FLAG_MARGIN = 3, 2773, 0.10                                    # §7.2, A20
OUTLIER_N = 2                                                                     # §7.3
BOOT_SEED, N_BOOT, CI = 2774, 10000, 0.90                                         # A16
BAND_HI, BAND_LO = 0.80, 0.50                                                     # §8
BUDGET_H, TAIL_EST_H = 2.0, 0.25                                                  # §12, A11
LABEL_WAIT = 3 * 3600                                                             # A18
BRANCH, BUNDLE_BASE = "phase27a", "8d4a937"
BUNDLE_DIR = "/workspace/phase27a_backup"
HOLD, HOLD_MAX = "/workspace/FINISH_HOLD", 3 * 3600
GLOSS_INSTR = P25.GLOSS_INSTR

SMOKE = os.environ.get("P27_SMOKE")
OUT = os.path.join(SMOKE, "phase27a") if SMOKE else os.path.join(OUT_DIR, "phase27a")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "p27a")
if SMOKE:
    PILOT = ["French", "Japanese"]
    CL_SET, BAR_SET = ("heldout", 0, 8), ("heldout", 328, 8)
    P25.MIN_REF = 2
    N_FLOOR, FW_N, BLIND_N, FLAG_N, N_BOOT, LABEL_WAIT = 2, 8, 2, 1, 50, 0
P26.N_FLOOR, P26.FLOOR_SEED_BASE = N_FLOOR, FLOOR_SEED_BASE                          # floors via Phase 26 code
KEYS = [P24.lkey(l) for l in PILOT]
NAME = {P24.lkey(l): l for l in PILOT}
ALL_KEYS = [P24.lkey(l) for l in ["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"]]
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
CEIL = ["halfA", "halfB", "x0.9", "x1.1", "M", "D2"]                              # §4 ceilings
STAGE0 = ["self", "random", "none", "oracle", "inlang"]                           # §5 + prompts + references
BEH = ["target", "halfA", "halfB", "x0.9", "x1.1", "M", "D2", "oracle", "inlang", "none", "random"]   # §6.2
INTERVENTIONS = {"self", "random", "halfA", "halfB", "x0.9", "x1.1", "M", "D2", "target"}


def log(*a):
    print(f"[p27a {time.strftime('%H:%M:%S')}]", *a, flush=True)


jload = P25.jload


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
    txt = f"Phase 27a BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE27A_BLOCKED.txt"), "/workspace/PHASE27A_BLOCKED.txt"):
        open(p, "w").write(txt)
    overnight(f"27a BLOCKED: {msg}; pod left running")
    log("BLOCKED:", msg)
    sys.exit(4)


def verify_remote(branch=BRANCH):
    head = git("rev-parse", "HEAD").stdout.strip()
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
        git("commit", "-q", "-m", f"Phase 27a: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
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
    prev = s.get(stage, {})
    s[stage] = dict(kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"), t=time.time(),
                    t_start=prev.get("t_start", time.time()) if kw.get("state") == "done" else time.time())
    jdump(s, STATUS)
    overnight(f"27a stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note'][:300]}" if kw.get("note") else ""))


def disclose(text):
    if SMOKE:
        return
    p = os.path.join(REPO_DIR, "PHASE27A_DISCLOSURES.md")
    if not os.path.exists(p):
        open(p, "w").write("# Phase 27a disclosures: changes after the amendments were pushed\n\n")
    with open(p, "a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} UTC: {text}\n")


free = P26.free


def qs(spec):
    return wildchat_prompts(spec[0], spec[2], spec[1])


def load_subject():
    return localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])


def RN():
    return jload(os.path.join(OUT_DIR, "phase25a", "model.json"))["residual_norm"][str(LAYER)]


def G25():
    return jload(os.path.join(OUT_DIR, "phase25a", "grid.json"))


def alpha(k, method="D"):
    return G25()["best"][f"{method}_L{LAYER}"][k]["alpha"]


def unit25(method, k, seed=0):
    u = torch.load(os.path.join(VEC_DIR, "p25a", f"{method}_L{LAYER}_{k}_s{seed}.pt"), map_location="cpu")["unit"]
    u = u.float()
    return u / u.norm()


def target(k):
    """§3: Phase 25a method D, layer 9, best alpha, times the layer-9 median residual norm (Phase 25a A2)."""
    return unit25("D", k) * alpha(k) * RN()


def tnorm(k):
    return float(target(k).norm())


def rand_vec(k, d):
    g = torch.Generator().manual_seed(RAND_SEED_BASE + ALL_KEYS.index(k))
    r = torch.randn(d, generator=g)
    return r / r.norm() * tnorm(k)


def half_unit(k, h):
    d = torch.load(os.path.join(VDIR, f"half{h}_L{LAYER}_{k}.pt"), map_location="cpu")
    return d["unit"].float() / d["unit"].float().norm()


def cond_vec(k, c, d=3584):
    """The steering vector of an intervention condition (None for prompts). A4-A7."""
    if c in ("self", "target"):
        return target(k)
    if c == "random":
        return rand_vec(k, d)
    if c in ("halfA", "halfB"):
        return half_unit(k, c[-1]) * tnorm(k)
    if c in STRENGTHS:
        return target(k) * STRENGTHS[c]
    if c == "M":
        return unit25("M", k) * alpha(k, "M") * RN()
    if c == "D2":
        return unit25("D2", k) * tnorm(k)
    return None


def inlang(k):
    return jload(os.path.join(OUT_DIR, "phase27a", "inlang.json"))[k]["prompt"]


def system_of(k, c):
    if c == "oracle":
        return f"Respond in {NAME[k]}."
    if c == "inlang":
        return inlang(k)
    return NEUTRAL_SYSTEM


def ctxs(tok, xs, k, c):
    return [chat_ids(tok, x, system_of(k, c)) for x in xs]


# ---------------------------------------------------------------- data files
CLP = os.path.join(OUT, "closure.json")         # floors, per-question KL, B, F, closures per language
ROLL = os.path.join(OUT, "rollouts")             # target rollouts per language
BEHP = os.path.join(OUT, "behaviour.json")       # summaries per language and condition
SAMP = os.path.join(OUT, "samples")              # per-condition replies and per-reply checks
BARP = os.path.join(OUT, "bars.json")
VECP = os.path.join(OUT, "vectors.json")
BUDP = os.path.join(OUT, "budget.json")
SANP = os.path.join(OUT, "sanity.json")


def CL():
    return jload(CLP) if os.path.exists(CLP) else dict(floors={}, langs={})


def closures(cell):
    B, F = cell["B"], cell["F"]
    return {c: 100 * (B - st.mean(v)) / (B - F) for c, v in cell["per"].items()}


def paired(cell, ref="inlang"):
    B, F = cell["B"], cell["F"]
    o = {}
    if ref not in cell["per"]:
        return o
    for c, v in cell["per"].items():
        dd = [a - b for a, b in zip(v, cell["per"][ref])]
        se = st.stdev(dd) / math.sqrt(len(dd))
        o[c] = dict(nats=st.mean(dd), se_nats=se, closure_pts=-100 * st.mean(dd) / (B - F), se_pts=100 * se / (B - F))
    return o


def refresh(cell):
    cell["kl"] = {c: st.mean(v) for c, v in cell["per"].items()}
    cell["closure"] = closures(cell)
    cell["vs_inlang"] = paired(cell)


def rollouts(model, tok, k, xs):
    os.makedirs(ROLL, exist_ok=True)
    p = os.path.join(ROLL, f"{k}.json")
    if os.path.exists(p):
        return jload(p)["ids"]
    w = target(k).cuda()
    y = sample(model, tok, ctxs(tok, xs, k, "none"), MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
    jdump(dict(ids=y, key=k, seed=SEED_P, norm=tnorm(k)), p)
    return y


def score_cond(model, tok, k, c, xs, y, C):
    """Per-question Rao-Blackwellised KL(target || condition) on the target's rollouts (A5)."""
    cell = C["langs"][k]
    if c in cell["per"]:
        return False
    w = target(k).cuda()
    v = cond_vec(k, c, model.config.hidden_size)
    t0 = time.time()
    cell["per"][c] = kl_on_rollouts(model, ctxs(tok, xs, k, "none"), ctxs(tok, xs, k, c), y, vec_p=w,
                                    vec_q=None if v is None else v.cuda(), layer=LAYER, batch_size=SCORE_BATCH)["rb"]
    cell.setdefault("seconds", {})[c] = time.time() - t0
    if "B" in cell and "inlang" in cell["per"]:
        refresh(cell)
    jdump(C, CLP)
    return True


# ---------------------------------------------------------------- stage: prereg
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", f"HEAD:refs/heads/{BRANCH}"],
                       cwd=REPO_DIR, env=env, capture_output=True, text=True)
    assert r.returncode == 0, "git push --dry-run failed"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("PHASE27A_SPEC.md", "PHASE27A_AMENDMENTS.md", "PHASE27A_PREDICTION.md"):
        assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    return [], "pre-registration verified (spec, amendments, predictions on the remote; push dry-run passes)"


# ---------------------------------------------------------------- stage 0: sanity (§5, A8-A10)
def stage_sanity():
    model, tok = load_subject()
    xs = qs(CL_SET)
    C = CL()
    d = model.config.hidden_size
    for k in KEYS:
        C["langs"].setdefault(k, dict(norm=tnorm(k), alpha=alpha(k), per={}))
        jdump(C, CLP)
        y = rollouts(model, tok, k, xs)
        cell = C["langs"][k]
        if "F" not in cell:
            t0 = time.time()
            F = P26.floor(model, tok, ctxs(tok, xs, k, "none"), tnorm(k), C, d)
            cell["F"] = F
            cell["floor_key"] = f"{tnorm(k):.4f}"
            cell.setdefault("seconds", {})["floor"] = time.time() - t0
            jdump(C, CLP)
        for c in ["none", "inlang", "oracle", "self", "random"]:
            score_cond(model, tok, k, c, xs, y, C)
            if c == "none":
                cell["B"] = st.mean(cell["per"]["none"])
                jdump(C, CLP)
        refresh(cell)
        jdump(C, CLP)
        push([CLP, STATUS], f"stage 0: closure references {NAME[k]}")
        log(f"sanity {k}: " + ", ".join(f"{c} {v:.1f}" for c, v in cell["closure"].items()))
    # the three checks
    E26 = jload(os.path.join(OUT_DIR, "phase26", "eval.json"))
    S = dict(checks={}, passed=True)
    for k in KEYS:
        cell = C["langs"][k]
        B, F = cell["B"], cell["F"]
        cs, cr = cell["closure"]["self"], cell["closure"]["random"]
        kl_self_pts = 100 * cell["kl"]["self"] / (B - F)
        r = dict(B=B, F=F, self_closure=cs, self_closure_if_kl0=100 * B / (B - F), self_kl=cell["kl"]["self"],
                 self_kl_max_q=max(abs(x) for x in cell["per"]["self"]),
                 check1_literal_pass=abs(cs - 100) <= CHECK1_TOL,
                 check1_pass=abs(kl_self_pts) <= CHECK1_TOL,
                 random_closure=cr, random_kl=cell["kl"]["random"], check2_pass=cr <= CHECK2_MAX)
        e = E26["cells"].get(f"real|{k}")
        if e is not None:
            se = cell["vs_inlang"]["oracle"]["se_pts"]
            old = e["closure"]["oracle"]
            new = cell["closure"]["oracle"]
            n = min(len(e["per"]["oracle"]), len(cell["per"]["oracle"]))
            dd = [a - b for a, b in zip(cell["per"]["oracle"][:n], e["per"]["oracle"][:n])]
            xse = (st.stdev(dd) / math.sqrt(n) * 100 / (B - F)) if n > 1 else None
            r.update(oracle_closure=new, oracle_closure_p26=old, diff=new - old, se_pts=se,
                     cross_run_se_pts=xse, p26_B=e["B"], p26_F=e["F"],
                     check3_pass=abs(new - old) <= CHECK3_K * se)
        else:
            r.update(check3_pass=None)
        S["checks"][k] = r
        S["passed"] = S["passed"] and r["check1_pass"] and r["check2_pass"] and r["check3_pass"] is not False
    S["failures"] = [f"{NAME[k]} check {i}" for k, r in S["checks"].items() for i in (1, 2, 3)
                     if r[f"check{i}_pass"] is False]
    if SMOKE:
        S["passed"] = True
    jdump(S, SANP)
    note = ("sanity PASSED" if S["passed"] else "sanity FAILED: " + ", ".join(S["failures"])) + "; " + "; ".join(
        f"{NAME[k]} self {r['self_closure']:.1f} (KL {r['self_kl']:.2g}), random {r['random_closure']:.1f}"
        + (f", oracle {r['oracle_closure']:.1f} vs P26 {r['oracle_closure_p26']:.1f} (2SE {2 * r['se_pts']:.1f})"
           if r.get("oracle_closure") is not None else "") for k, r in S["checks"].items())
    return [CLP, SANP, ROLL], note


def SAN():
    return jload(SANP)


def go():
    return SAN()["passed"]


# ---------------------------------------------------------------- stage: vectors (A3-A4)
def stage_vectors():
    if not go():
        return [], "skipped: sanity failed"
    model, tok = load_subject()
    R = jload(VECP) if os.path.exists(VECP) else {}
    if "half" not in R:
        P25.LAYERS = [LAYER]
        sums = {k: P25.window_sums(model, k) for k in ALL_KEYS + [P25.EN_KEY]}
        halves, full = {}, {}
        for k, (S, c) in sums.items():
            S = S[LAYER]
            order = list(range(len(c)))
            random.Random(f"{HALF_SEED}|{k}").shuffle(order)
            h = len(order) // 2
            a, b = order[:h], order[h:]
            halves[k] = (S[a].sum(0) / c[a].sum(), S[b].sum(0) / c[b].sum())
            full[k] = S.sum(0) / c.sum()
        R["half"] = {}
        os.makedirs(VDIR, exist_ok=True)
        V25 = jload(os.path.join(OUT_DIR, "phase25a", "vectors.json"))["D"]
        for k in ALL_KEYS:
            ha = (halves[k][0] - halves[P25.EN_KEY][0]).float()
            hb = (halves[k][1] - halves[P25.EN_KEY][1]).float()
            dfull = (full[k] - full[P25.EN_KEY]).float()
            for nm, v in (("A", ha), ("B", hb)):
                torch.save(dict(raw=v, unit=v / v.norm(), raw_norm=float(v.norm()), key=k, layer=LAYER, half=nm,
                                seed=HALF_SEED, minus="english (same half)"),
                           os.path.join(VDIR, f"half{nm}_L{LAYER}_{k}.pt"))
            cs = torch.nn.functional.cosine_similarity
            R["half"][k] = dict(cos_AB=float(cs(ha, hb, dim=0)), p25a_half_cos=V25[f"L{LAYER}|{k}"]["half_cos"],
                                cos_rebuilt_full_vs_stored_D=float(cs(dfull, unit25("D", k), dim=0)),
                                raw_norm_A=float(ha.norm()), raw_norm_B=float(hb.norm()))
        jdump(R, VECP)
    d = model.config.hidden_size
    R["cos_with_target"], R["norms"] = {}, {}
    for k in ALL_KEYS:
        u = unit25("D", k)
        R["cos_with_target"][k] = {c: float(cond_vec(k, c, d) @ u / cond_vec(k, c, d).norm())
                                   for c in ["halfA", "halfB", "M", "D2", "random"]}
        R["norms"][k] = {c: float(cond_vec(k, c, d).norm()) for c in ["self"] + CEIL + ["random"]}
        R["norms"][k]["alpha_D"], R["norms"][k]["alpha_M"] = alpha(k), alpha(k, "M")
    jdump(R, VECP)
    bad = [k for k, v in R["half"].items() if abs(v["cos_AB"] - v["p25a_half_cos"]) > 1e-3
           or v["cos_rebuilt_full_vs_stored_D"] < 0.9999]
    if bad:
        disclose(f"half-data rebuild check: {bad} did not reproduce Phase 25a's half cosine within 1e-3 or the stored "
                 f"D within cosine 0.9999; the rebuilt halves are used as built (A3). {[R['half'][k] for k in bad]}")
    return [VECP, VDIR], "half-data vectors rebuilt: " + ", ".join(
        f"{NAME.get(k, k)} cos(A,B) {v['cos_AB']:.4f} (P25a {v['p25a_half_cos']:.4f})" for k, v in R["half"].items()
        if k in KEYS)


# ---------------------------------------------------------------- stage: bars (§6.3, A12-A14)
def fineweb_passages(tok, lang):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem()
    pf = pq.ParquetFile(fs.open(f"datasets/{P24.FW_REPO}@{P24.FW_REV}/" + P24.FW_FILE.format(sub=P24.FW_SUBSET[lang])))
    md = pf.metadata
    start, out, rows = 0, [], []
    for g in range(md.num_row_groups):
        n = md.row_group(g).num_rows
        if start + n > FW_ROW0:
            t = pf.read_row_group(g, columns=["id", "text"]).to_pylist()
            for j, r in enumerate(t):
                row = start + j
                if row < FW_ROW0:
                    continue
                ids = tok.encode(r["text"], add_special_tokens=False)
                if len(ids) < FW_TOK:
                    continue
                seg = P24.trim(tok, ids[:FW_TOK])
                out.append(tok.decode(seg))
                rows.append(row)
                if len(out) >= FW_N:
                    return out, rows
        start += n
    return out, rows


def stage_bars():
    if not go():
        return [], "skipped: sanity failed"
    model, tok = load_subject()
    BR = jload(BARP) if os.path.exists(BARP) else dict(main={}, fineweb={}, p25a={})
    xs = qs(BAR_SET)
    sp = os.path.join(SAMP, "bar_instructed.json")
    S = jload(sp) if os.path.exists(sp) else {}
    for k in KEYS:
        if k not in S:
            raw = sample(model, tok, ctxs(tok, xs, k, "oracle"), MAX_NEW, seed=BAR_SEED, batch_size=GEN_BATCH)
            ids, texts = P26.decode_all(tok, raw, model)
            S[k] = dict(ids=ids, texts=texts)
            jdump(S, sp)
    for k in KEYS:
        if k in BR["main"] and k in BR["fineweb"]:
            continue
        lang = NAME[k]
        r = P26.score(xs, S[k]["ids"], S[k]["texts"], lang)
        BR["main"][k] = P26.thresholds(r)
        BR["p25a"][k] = G25()["thresholds"].get(k)
        texts, rows = fineweb_passages(tok, lang)
        labs = [P24.label(t) for t in texts]
        km = P26.km(lang)
        ppl = [km.perplexity(t) for t in texts]
        ok = [p for p, l in zip(ppl, labs) if l == lang.upper()]
        T = dict(n_passages=len(texts), n_in_language=len(ok), rows=rows, ppl_thr=None)
        if len(ok) >= P25.MIN_REF:
            T.update(ppl_mean=st.mean(ok), ppl_sd=st.stdev(ok), ppl_thr=st.mean(ok) + P25.SD_K * st.stdev(ok))
        BR["fineweb"][k] = T
        jdump(dict(texts=texts, rows=rows, labels=labs, ppl=ppl), os.path.join(SAMP, f"fineweb_{k}.json"))
        jdump(BR, BARP)
    return [BARP, SAMP], "bars: " + "; ".join(
        f"{NAME[k]} ppl main {_f(BR['main'][k].get('ppl_thr'))} / FineWeb {_f(BR['fineweb'][k].get('ppl_thr'))}, "
        f"rel {_f(BR['main'][k].get('rel_thr'), 3)}" for k in KEYS)


def _f(x, nd=0):
    return "N/A" if x is None else f"{x:.{nd}f}"


def BARS():
    return jload(BARP)


def T_main(k):
    return BARS()["main"][k]


def T_sec(k):
    T = dict(T_main(k))
    T["ppl_thr"] = BARS()["fineweb"][k].get("ppl_thr")
    return T


# ---------------------------------------------------------------- stage: main (closure ceilings + behaviour)
def budget():
    return jload(BUDP) if os.path.exists(BUDP) else dict(dropped=[], per_lang={})


def stage_main():
    if not go():
        return [], "skipped: sanity failed"
    model, tok = load_subject()
    xs = qs(CL_SET)
    C = CL()
    BU = budget()
    BH = jload(BEHP) if os.path.exists(BEHP) else {}
    os.makedirs(SAMP, exist_ok=True)
    for i, k in enumerate(KEYS):
        t_lang = time.time()
        lang = NAME[k]
        y = rollouts(model, tok, k, xs)
        cell = C["langs"][k]
        cond_t = {}
        for c in CEIL:
            if c in BU["dropped"]:
                continue
            t0 = time.time()
            if score_cond(model, tok, k, c, xs, y, C):
                cond_t[c] = time.time() - t0
                push([CLP, STATUS], f"closure {c} {lang}")
        refresh(cell)
        jdump(C, CLP)
        BH.setdefault(k, {})
        for c in BEH:
            if c in BU["dropped"] or c in BH[k]:
                continue
            t0 = time.time()
            sp = os.path.join(SAMP, f"{k}__{c}.json")
            if c == "target":
                ids, texts = P26.decode_all(tok, y, model)
            else:
                v = cond_vec(k, c, model.config.hidden_size)
                raw = sample(model, tok, ctxs(tok, xs, k, c), MAX_NEW, vec=None if v is None else v.cuda(),
                             layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
                ids, texts = P26.decode_all(tok, raw, model)
            r = P26.score(xs, ids, texts, lang)
            pm, ps = P25.per_reply(r, T_main(k)), P25.per_reply(r, T_sec(k))
            BH[k][c] = dict(main=P25.summarize(r, pm), secondary=P25.summarize(r, ps))
            jdump(dict(texts=texts, ids=ids, checks={a: r[a] for a in ("labels", "lang_ok", "line_ok", "ppl", "rel",
                                                                       "rep3_ok", "empty")},
                       per_reply_main=pm, per_reply_secondary=ps), sp)
            jdump(BH, BEHP)
            cond_t[f"beh:{c}"] = time.time() - t0
            push([BEHP, sp, STATUS], f"behaviour {c} {lang}")
        if cond_t:
            BU["per_lang"][k] = dict(seconds=time.time() - t_lang, conds=cond_t)
            jdump(BU, BUDP)
        # §12: projection after the first language
        if i == 0 and "projection" not in BU and k in BU["per_lang"]:
            s = status()
            t0 = s.get("sanity", {}).get("t_start", time.time())
            spent = (time.time() - t0) / 3600
            per = BU["per_lang"][k]["seconds"] / 3600
            rest = len(KEYS) - 1
            proj = spent + rest * per + TAIL_EST_H
            BU["projection"] = dict(spent_h=spent, per_lang_h=per, rest=rest, tail_h=TAIL_EST_H, total_h=proj,
                                    cap_h=BUDGET_H)
            for drop in (["D2"], ["x0.9", "x1.1"]):
                if proj <= BUDGET_H:
                    break
                saved = sum(v for c, v in BU["per_lang"][k]["conds"].items() if c.split(":")[-1] in drop) / 3600
                BU["dropped"] += drop
                proj -= rest * saved
                BU["projection"][f"after_dropping_{'_'.join(drop)}_h"] = proj
                disclose(f"budget (§12): projection after {lang} exceeded {BUDGET_H} h; dropped {drop} for the "
                         f"remaining languages (projection now {proj:.2f} h)")
            jdump(BU, BUDP)
            push([BUDP, STATUS], f"budget projection {proj:.2f} h")
        log(f"main {k}: " + ", ".join(f"{c} {v:.1f}" for c, v in cell["closure"].items()))
    return [CLP, BEHP, BUDP, SAMP], "main: " + "; ".join(
        f"{NAME[k]} halves {C['langs'][k]['closure'].get('halfA', float('nan')):.1f}/"
        f"{C['langs'][k]['closure'].get('halfB', float('nan')):.1f}, M {C['langs'][k]['closure'].get('M', float('nan')):.1f}, "
        f"D2 {C['langs'][k]['closure'].get('D2', float('nan')):.1f}, inlang {C['langs'][k]['closure']['inlang']:.1f}"
        for k in KEYS)


# ---------------------------------------------------------------- stage: blind sheet (§7.1, A17-A18)
BLIND_SHEET = os.path.join(OUT, "blind_sheet.json")
BLIND_KEY = os.path.join(OUT, "blind_key.json")
BLIND_LABELS = os.path.join(OUT, "blind_labels.json")
BLIND_MD = "/workspace/phase27a_blind_sheet.md" if not SMOKE else os.path.join(SMOKE, "blind_sheet.md")


def blind_idx():
    return sorted(random.Random(BLIND_Q_SEED).sample(range(CL_SET[2]), BLIND_N))


def stage_blind():
    if not go():
        return [], "skipped: sanity failed"
    xs = qs(CL_SET)
    idx = blind_idx()
    sheet, key = [], {}
    for k in KEYS:
        items = [(c, q) for c in BLIND_CONDS for q in idx]
        random.Random(f"{BLIND_SHUF}|{k}").shuffle(items)
        for j, (c, q) in enumerate(items):
            iid = f"{k[5:8]}-{j:02d}"
            sm = jload(os.path.join(SAMP, f"{k}__{c}.json"))
            sheet.append(dict(id=iid, language=NAME[k], question=xs[q], reply=sm["texts"][q]))
            key[iid] = dict(key=k, cond=c, q=q)
    jdump(sheet, BLIND_SHEET)
    jdump(key, BLIND_KEY)
    with open(BLIND_MD, "w") as f:
        f.write("# Phase 27a blind reading sheet (condition labels hidden)\n\nFor each item record: in the target "
                "language (yes/no), coherent (yes/no), addresses the question (yes/partly/no). Write "
                f"`{BLIND_LABELS}` as {{id: {{\"lang\": .., \"coherent\": .., \"addresses\": ..}}}}.\n\n")
        for it in sheet:
            f.write(f"## {it['id']} (target: {it['language']})\n\n**Question:** {it['question'][:1500]}\n\n"
                    f"**Reply:**\n\n```\n{it['reply']}\n```\n\n")
    return [BLIND_SHEET, BLIND_KEY], f"blind sheet written: {len(sheet)} replies ({BLIND_MD})"


# ---------------------------------------------------------------- stage: glosses for flags and outliers (§7.2-7.3)
def flags():
    C, BH = CL(), jload(BEHP)
    out = {}
    for k in KEYS:
        cl = C["langs"][k]["closure"]
        s_il = BH[k]["inlang"]["main"]["success"]
        out[k] = []
        for c in BH[k]:
            cc = "self" if c == "target" else c
            if c == "inlang" or cc not in cl:
                continue
            s = BH[k][c]["main"]["success"]
            if s is None or s_il is None:
                continue
            if (cl[cc] > cl["inlang"] and s < s_il - FLAG_MARGIN) or (cl[cc] < cl["inlang"] and s > s_il + FLAG_MARGIN):
                out[k].append(c)
    return out


def outlier_items():
    C = CL()
    items = {}
    for k in KEYS:
        items[k] = {}
        for c, v in C["langs"][k]["per"].items():
            if c == "self":
                continue
            order = sorted(range(len(v)), key=lambda i: v[i])
            items[k][c] = dict(high=order[::-1][:OUTLIER_N], low=order[:OUTLIER_N])
    return items


def stage_glosses():
    if not go():
        return [], "skipped: sanity failed"
    gp = os.path.join(OUT, "glosses.json")
    GL = jload(gp) if os.path.exists(gp) else {}
    xs = qs(CL_SET)
    FL, OI = flags(), outlier_items()
    fidx = sorted(random.Random(FLAG_SEED).sample(range(CL_SET[2]), FLAG_N))
    need = {}

    def add(k, c, q):
        sm = jload(os.path.join(SAMP, f"{k}__{'target' if c == 'self' else c}.json"))
        t = sm["texts"][q]
        if t.strip() and P24.label(t) != "ENGLISH":
            need[f"{k}|{c}|{q}"] = t

    for k in KEYS:
        for c in FL[k]:
            for q in fidx:
                add(k, c, q)
        for c, d in OI[k].items():
            for q in d["high"] + d["low"]:
                add(k, "target", q)
                if c in jload(BEHP)[k]:
                    add(k, c, q)
    todo = {n: t for n, t in need.items() if n not in GL}
    if todo:
        m, t = localcache.load_causal(GLOSSER, keep=[SUBJECT])
        names = list(todo)
        for j in range(0, len(names), 64):
            part = names[j:j + 64]
            outs = P25.greedy(m, t, [P25.chat(t, GLOSS_INSTR.format(t=todo[n])) for n in part], 200)
            for n, o in zip(part, outs):
                GL[n] = o
            jdump(GL, gp)
        del m
        free()
    jdump(dict(flags=FL, flag_idx=fidx, outliers=OI), os.path.join(OUT, "flags.json"))
    return [gp, os.path.join(OUT, "flags.json")], "glosses: " + f"{len(GL)} texts; flagged: " + "; ".join(
        f"{NAME[k]} {', '.join(v) or 'none'}" for k, v in FL.items())


# ---------------------------------------------------------------- report and end
def stage_report(reason=None):
    if reason is None and go() and not SMOKE:
        t0 = time.time()
        if not os.path.exists(BLIND_LABELS):
            overnight(f"27a report: waiting for blind labels {BLIND_LABELS} (at most {LABEL_WAIT // 3600} h)")
        while not os.path.exists(BLIND_LABELS) and time.time() - t0 < LABEL_WAIT:
            time.sleep(60)
    import report_27a
    path = report_27a.write(OUT, reason)
    return ([] if SMOKE else [path, os.path.join(REPO_DIR, "PHASE27A_EXAMPLES.md"), BLIND_LABELS]), "results file"


def stage_end():
    if SMOKE:
        return [], "smoke"
    t0 = time.time()
    if os.path.exists(HOLD):
        overnight(f"27a end: waiting for {HOLD} to be removed (at most {HOLD_MAX // 3600} h)")
        while os.path.exists(HOLD) and time.time() - t0 < HOLD_MAX:
            time.sleep(60)
        overnight(f"27a end: hold {'released' if not os.path.exists(HOLD) else 'timed out'} after "
                  f"{(time.time() - t0) / 60:.0f} min")
    paths = ["PHASE27A_RESULTS.md", "PHASE27A_EXAMPLES.md", "PHASE27A_DISCLOSURES.md", "runs/phase27a", "vectors/p27a"]
    push([os.path.join(REPO_DIR, p) for p in paths] + [STATUS], "end: results and data")
    ok, head = verify_remote()
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    tmp = f"/root/phase27a_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase27a.bundle")
    r = git("bundle", "create", tmp, f"^{BUNDLE_BASE}", BRANCH, check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git("bundle", "verify", out, check=False)
    bundle_ok = r.returncode == 0 and v.returncode == 0
    overnight(f"27a end: branch `{BRANCH}` local {head[:7]} remote verified={ok}; bundle {out} "
              f"{'verified' if bundle_ok else 'FAILED'}")
    if not (ok and bundle_ok):
        blocked(f"end: push verified={ok}, bundle verified={bundle_ok} {r.stderr[-200:]} {v.stderr[-200:]}")
    pod = os.environ.get("RUNPOD_POD_ID")
    set_status("end", state="done", note=f"pushed {head[:7]}, bundle verified; stopping pod {pod}")
    push([STATUS], "end: stopping the pod")
    ok2, head2 = verify_remote()
    overnight(f"27a end: final head {head2[:7]} remote verified={ok2}; stopping pod {pod} at "
              f"{time.strftime('%Y-%m-%dT%H:%M:%S')} UTC")
    subprocess.run(["runpodctl", "stop", "pod", pod])
    return [], "done"


STAGES = [("prereg", stage_prereg), ("sanity", stage_sanity), ("vectors", stage_vectors), ("bars", stage_bars),
          ("main", stage_main), ("blind", stage_blind), ("glosses", stage_glosses), ("report", stage_report),
          ("end", stage_end)]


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
        if name == "vectors" and not go():
            finish("stage 0 sanity check failed: " + ", ".join(SAN()["failures"]))
            return
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), name]).returncode
        if rc != 0:
            log(f"stage {name} exited with {rc}")
            sys.exit(rc)


def finish(reason):
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001
        open(os.path.join(REPO_DIR, "PHASE27A_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
