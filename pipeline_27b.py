"""Phase 27b: fix the behaviour check (v2), validate it, then re-screen the language vectors.
Spec PHASE27B_SPEC.md; implementation choices PHASE27B_AMENDMENTS.md (cited as A<n>); predictions PHASE27B_PREDICTION.md.
The check itself is check_v2.py.

Usage: python pipeline_27b.py            runs every remaining stage in order, each in a fresh process (resumable)
       python pipeline_27b.py <stage>    runs one stage
       python pipeline_27b.py devscore   scores the development set and the stage 0 sets with the current check_v2.py
                                         (development iteration, A18; changes no status)
       python pipeline_27b.py finish <reason>   writes the results with the reason, then the end stage
Smoke test: P27B_SMOKE=<dir> (substitute replies outside every evaluation set, scratch output, no pushes, no pod stop).
"""
import json
import os
import random
import shutil
import statistics as st
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import check_v2 as V
import localcache
import pipeline_24 as P24
import pipeline_25a as P25
import pipeline_26 as P26
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, wildchat_prompts

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                               # A23
GLOSSER = "Qwen/Qwen2.5-14B-Instruct"                                             # A22
LAYER = 9                                                                         # §6
PILOT = ["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"]          # §6
ALPHAS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.6]                                          # §6
P25_BEST = {"lang_french": 0.2, "lang_russian": 0.4, "lang_japanese": 0.4, "lang_hindi": 0.6, "lang_turkish": 0.6,
            "lang_chinese": 0.2}                                                  # A27 ("falls")
DEV_SET = ("heldout", 0, 200)                                                     # Phase 27a closure/behaviour set
BAR_SET = ("heldout", 392, 64)                                                    # A11
SCREEN_SET = ("heldout", 328, 64)                                                 # A24
SALAD_SET = ("heldout", 200, 64)                                                  # A16 (Phase 22d screening prompts)
SEED, MAX_NEW = 2370, 128                                                         # A11, A24
MIN_REF, SD_K = 16, 2.0                                                           # A11
GOOD_MIN, BAD_MIN = 0.90, 0.90                                                    # §5
AGREE_ALL, AGREE_LANG = 0.90, 0.80                                                # §4
WORKS_MIN = 0.70                                                                  # §7
TEST_CONDS = ["target", "halfA", "M", "inlang", "oracle"]                         # §4
TEST_PER_COND, TEST_DRAW, TEST_SHUF = 10, "2780", "2781"                          # A19
DEV_Q_SEED, DEV_Q_N = 2771, 8                                                     # Phase 27a blind questions
SCR_PER_COND, SCR_DRAW, SCR_SHUF = 8, "2785", "2786"                              # A28
SPOT_N, SPOT_SEED = 10, 2787                                                      # A22
EX_N = 3                                                                          # A21 examples per type and language
SALAD_CONDS = [f"lang_{l}_L{L}_a1.5" for l in ("french", "japanese", "russian") for L in (12, 8)]   # A16
WAIT_MAX, HOLD_MAX = 6 * 3600, 3 * 3600                                           # A29
GPU_CAP_H = 2.0                                                                   # A31
BRANCH, BUNDLE_BASE = "phase27b", "2159ac5"
BUNDLE_DIR = "/workspace/phase27b_backup"
HOLD = "/workspace/FINISH_HOLD"
WORK = "/workspace/phase27b_work"
GLOSS_INSTR = P25.GLOSS_INSTR

SMOKE = os.environ.get("P27B_SMOKE")
OUT = os.path.join(SMOKE, "phase27b") if SMOKE else os.path.join(OUT_DIR, "phase27b")
if SMOKE:
    WORK = os.path.join(SMOKE, "work")
    PILOT = ["French", "Hindi", "Japanese"]
    ALPHAS = [0.2, 0.6]
    BAR_SET, SCREEN_SET = ("heldout", 392, 8), ("heldout", 328, 8)
    MIN_REF = 2
    TEST_CONDS, TEST_PER_COND, SCR_PER_COND, SPOT_N, WAIT_MAX = ["halfB", "x0.9"], 2, 2, 2, 0
KEYS = [P24.lkey(l) for l in PILOT]
NAME = {P24.lkey(l): l for l in PILOT}
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
SAMP = os.path.join(OUT, "samples")
P27A = os.path.join(OUT_DIR, "phase27a")
BARP = os.path.join(OUT, "bars.json")
SANP = os.path.join(OUT, "sanity.json")
DEVP = os.path.join(OUT, "dev.json")
FREEZE = os.path.join(OUT, "dev_freeze.json")
TEST_SHEET, TEST_KEY = os.path.join(OUT, "test_sheet.json"), os.path.join(OUT, "test_key.json")
TEST_LABELS, TESTP = os.path.join(OUT, "test_labels.json"), os.path.join(OUT, "test.json")
SCRP = os.path.join(OUT, "screen.json")
SCR_SHEET, SCR_KEY = os.path.join(OUT, "screen_sheet.json"), os.path.join(OUT, "screen_key.json")
SCR_LABELS, SCRBP = os.path.join(OUT, "screen_labels.json"), os.path.join(OUT, "screen_blind.json")
GLOSSP = os.path.join(OUT, "glosses.json")
GPUP = os.path.join(OUT, "gpu_time.json")


def log(*a):
    print(f"[p27b {time.strftime('%H:%M:%S')}]", *a, flush=True)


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
    txt = f"Phase 27b BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE27B_BLOCKED.txt"), "/workspace/PHASE27B_BLOCKED.txt"):
        open(p, "w").write(txt)
    overnight(f"27b BLOCKED: {msg}; pod left running")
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
        git("commit", "-q", "-m", f"Phase 27b: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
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
    s[stage] = dict(prev, **kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    s[stage].setdefault("t_start", time.time())
    jdump(s, STATUS)
    overnight(f"27b stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note'][:300]}" if kw.get("note") else ""))


def disclose(text):
    if SMOKE:
        return
    p = os.path.join(REPO_DIR, "PHASE27B_DISCLOSURES.md")
    if not os.path.exists(p):
        open(p, "w").write("# Phase 27b disclosures: changes after the amendments were pushed\n\n")
    with open(p, "a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} UTC: {text}\n")


def gpu_add(stage, seconds):
    G = jload(GPUP) if os.path.exists(GPUP) else {}
    G[stage] = G.get(stage, 0.0) + seconds
    jdump(G, GPUP)


def gpu_hours():
    return sum((jload(GPUP) if os.path.exists(GPUP) else {}).values()) / 3600


def qs(spec):
    return wildchat_prompts(spec[0], spec[2], spec[1])


def rate(xs):
    xs = [x for x in xs if x is not None]
    return float(st.mean(xs)) if xs else None


def read_ok(l):
    """Reading success (Phase 27a A19): language yes, coherent yes, addresses yes or partly."""
    return l["lang"] == "yes" and l["coherent"] == "yes" and l["addresses"] in ("yes", "partly")


def wait_for(stage, cond, what):
    """Wait (at most WAIT_MAX, counted across restarts) until cond() is true. Returns True if it became true."""
    s = status().get(stage, {})
    t0 = s.get("wait_start")
    if t0 is None:
        t0 = time.time()
        set_status(stage, state="waiting", wait_start=t0, note=f"waiting for {what}")
    while not cond() and time.time() - t0 < WAIT_MAX:
        time.sleep(60)
    return cond()


# ---------------------------------------------------------------- scoring with v2
def BARS():
    return jload(BARP)


def score_items(items, tag=""):
    """items: list of dict(id, lang, question, text, ids). Returns {id: verdict} (A1-A12)."""
    bars = BARS()["bars"]
    out = {}
    by_lang = {}
    for it in items:
        by_lang.setdefault(it["lang"], []).append(it)
    for lang, its in by_lang.items():
        t0 = time.time()
        A = [V.analyse(it["text"], it["ids"], lang) for it in its]
        km = P26.km(lang)
        P = [V.seg_ppl(a, km) for a in A]
        tg = time.time()
        R = P25.relevance([it["question"] for it in its], [it["text"] for it in its])
        gpu_add(f"relevance{tag}", time.time() - tg)
        b = bars.get(P24.lkey(lang), {})
        for it, a, p, r in zip(its, A, P, R):
            out[it["id"]] = V.finalize(a, p, r, b)
        log(f"scored {len(its)} {lang} replies{tag} in {time.time() - t0:.0f}s")
    return out


def summarize(verdicts):
    vs = list(verdicts)
    o = dict(n=len(vs))
    for c in V.COMPONENTS + ["success"]:
        o[c] = rate([v[c] for v in vs])
    o["n_segs_mean"] = rate([v["n_segs"] for v in vs])
    o["rel_mean"] = rate([v["rel"] for v in vs])
    o["foreign_share_mean"] = rate([v["foreign_share"] for v in vs])
    return o


# ---------------------------------------------------------------- reply sets
def sample27a(k, c):
    return jload(os.path.join(P27A, "samples", f"{k}__{c}.json"))


def dev_items():
    """The 240 Phase 27a blind-sheet replies with their labels (A18). Smoke: half-data B substitutes."""
    xs = qs(DEV_SET)
    if SMOKE:
        items = []
        for k in KEYS:
            sm = sample27a(k, "halfB")
            for q in range(3):
                items.append(dict(id=f"{k[5:8]}-{q:02d}", lang=NAME[k], question=xs[q], text=sm["texts"][q],
                                  ids=sm["ids"][q], cond="halfB", key=k, q=q,
                                  label=dict(lang="yes", coherent="yes" if q else "no", addresses="yes")))
        return items
    key = jload(os.path.join(P27A, "blind_key.json"))
    lab = jload(os.path.join(P27A, "blind_labels.json"))
    cache, items = {}, []
    for iid, kk in key.items():
        k, c, q = kk["key"], kk["cond"], kk["q"]
        if (k, c) not in cache:
            cache[(k, c)] = sample27a(k, c)
        sm = cache[(k, c)]
        items.append(dict(id=iid, lang=NAME[k], question=xs[q], text=sm["texts"][q], ids=sm["ids"][q], cond=c, key=k,
                          q=q, label=lab[iid]))
    return items


def salad_items():
    """A16: Phase 22d α1.5 language replies in v2's languages. Smoke: Phase 27a 0.9x substitutes (never stage 0)."""
    if SMOKE:
        xs = qs(DEV_SET)
        sm = sample27a(KEYS[1], "x0.9")
        return [dict(id=f"salad-{q}", lang=NAME[KEYS[1]], question=xs[q], text=sm["texts"][q], ids=sm["ids"][q],
                     cond="x0.9") for q in range(3)]
    xs = qs(SALAD_SET)
    items = []
    for c in SALAD_CONDS:
        d = jload(os.path.join(OUT_DIR, "phase22d_samples", f"{c}.json"))
        lang = c.split("_")[1].capitalize()
        for q, (t, i) in enumerate(zip(d["texts"], d["ids"])):
            items.append(dict(id=f"{c}|{q}", lang=lang, question=xs[q], text=t, ids=i, cond=c))
    return items


def stage0_sets(dev):
    """A14-A16: known good, known bad (Phase 27a), known bad (Phase 22d)."""
    if SMOKE:
        good = [it for it in dev if read_ok(it["label"])]
        bad = [it for it in dev if it["label"]["coherent"] == "no"]
    else:
        causes = jload(os.path.join(OUT, "dev_causes.json"))
        good = [it for it in dev if it["lang"] in ("French", "Chinese") and it["cond"] in ("oracle", "inlang")
                and read_ok(it["label"])]
        kb = set(causes["known_bad"])
        bad = [it for it in dev if it["id"] in kb]
    return good, bad, salad_items()


def eval_stage0(good, bad, salad, V_):
    def pr(its):
        return [V_[it["id"]]["success"] for it in its]
    g, b, s = pr(good), pr(bad), pr(salad)
    R = dict(
        good=dict(n=len(g), pass_rate=rate(g), passed=(rate(g) is not None and rate(g) >= GOOD_MIN)),
        bad27a=dict(n=len(b), fail_rate=None if rate(b) is None else 1 - rate(b),
                    passed=(rate(b) is not None and 1 - rate(b) >= BAD_MIN)),
        salad=dict(n=len(s), fail_rate=None if rate(s) is None else 1 - rate(s),
                   passed=(rate(s) is not None and 1 - rate(s) >= BAD_MIN)),
    )
    R["passed"] = R["good"]["passed"] and R["bad27a"]["passed"] and R["salad"]["passed"]
    R["good_failed"] = [it["id"] for it in good if not V_[it["id"]]["success"]]
    R["bad_passed"] = [it["id"] for it in bad if V_[it["id"]]["success"]]
    R["salad_passed"] = [it["id"] for it in salad if V_[it["id"]]["success"]]
    R["components"] = {n: summarize(V_[it["id"]] for it in its) for n, its in
                       (("good", good), ("bad27a", bad), ("salad", salad))}
    R["salad_by_cond"] = {c: summarize(V_[it["id"]] for it in salad if it["cond"] == c)
                          for c in sorted({it["cond"] for it in salad})}
    return R


def agreement(items, V_, key="label"):
    """A21: v2 success vs reading success, overall and per language, with both error types and attribution."""
    rows = []
    for it in items:
        v = V_[it["id"]]
        if v["success"] is None or it.get(key) is None:
            continue
        rows.append((it, v["success"], read_ok(it[key])))

    def agg(rs):
        n = len(rs)
        if not n:
            return dict(n=0, agree=None, false_pass=None, false_fail=None, n_false_pass=0, n_false_fail=0)
        fp = sum(1 for _, a, r in rs if a and not r)
        ff = sum(1 for _, a, r in rs if r and not a)
        return dict(n=n, agree=sum(1 for _, a, r in rs if a == r) / n, false_pass=fp / n, false_fail=ff / n,
                    n_false_pass=fp, n_false_fail=ff, v2_rate=sum(a for _, a, _ in rs) / n,
                    read_rate=sum(r for _, _, r in rs) / n)
    langs = sorted({it["lang"] for it, _, _ in rows}, key=lambda l: PILOT.index(l) if l in PILOT else 99)
    conds = sorted({it.get("cond") for it, _, _ in rows if it.get("cond")})
    A = dict(all=agg(rows), per_lang={l: agg([r for r in rows if r[0]["lang"] == l]) for l in langs},
             per_cond={c: agg([r for r in rows if r[0].get("cond") == c]) for c in conds})
    att_ff, att_fp = {}, {}
    for it, a, r in rows:
        if r and not a:
            for c in V_[it["id"]]["failed"]:
                att_ff[c] = att_ff.get(c, 0) + 1
        if a and not r:
            l = it[key]
            for nm, bad in (("reading: language", l["lang"] != "yes"), ("reading: coherence", l["coherent"] != "yes"),
                            ("reading: addressing", l["addresses"] == "no")):
                if bad:
                    att_fp[nm] = att_fp.get(nm, 0) + 1
    A["attr_false_fail"], A["attr_false_pass"] = att_ff, att_fp
    # component-level agreement (A21)
    comp = {}
    for nm, rd, cs in (("language", lambda l: l["lang"] == "yes", ["lang"]),
                       ("coherence", lambda l: l["coherent"] == "yes", ["script", "turns", "garbage", "fluency",
                                                                        "nondeg"]),
                       ("addressing", lambda l: l["addresses"] in ("yes", "partly"), ["relevance"])):
        xs = [(all(V_[it["id"]][c] for c in cs), rd(it[key])) for it, _, _ in rows]
        comp[nm] = dict(components=cs, agree=rate([a == b for a, b in xs]))
    A["component_agreement"] = comp
    A["disagreements"] = [dict(id=it["id"], lang=it["lang"], cond=it.get("cond"), v2=a, reading=r,
                               failed=V_[it["id"]]["failed"], label=it[key]) for it, a, r in rows if a != r]
    return A


def strip_v(V_):
    """Per-reply verdicts as stored (segments kept for A34)."""
    return V_


# ---------------------------------------------------------------- stage: prereg
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", f"HEAD:refs/heads/{BRANCH}"],
                       cwd=REPO_DIR, env=env, capture_output=True, text=True)
    assert r.returncode == 0, "git push --dry-run failed"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("PHASE27B_SPEC.md", "PHASE27B_AMENDMENTS.md", "PHASE27B_PREDICTION.md", "check_v2.py"):
        assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    return [], f"pre-registration verified (spec, amendments, predictions, check_v2.py sha {V.sha()[:12]} on the remote)"


# ---------------------------------------------------------------- stage: bars (A11)
def load_subject():
    return localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])


def stage_bars():
    sp = os.path.join(SAMP, "bar_instructed.json")
    S = jload(sp) if os.path.exists(sp) else {}
    xs = qs(BAR_SET)
    if any(k not in S for k in KEYS):
        t0 = time.time()
        model, tok = load_subject()
        for k in KEYS:
            if k not in S:
                S[k] = P25.gen(model, tok, xs, f"Respond in {NAME[k]}.", None, None, seed=SEED, tokens=MAX_NEW)
                jdump(S, sp)
        del model
        P26.free()
        gpu_add("bars_generation", time.time() - t0)
    B = dict(bar_set=list(BAR_SET), seed=SEED, check_sha=V.sha(), bars={}, detail={})
    for k in KEYS:
        lang = NAME[k]
        A = [V.analyse(t, i, lang) for t, i in zip(S[k]["texts"], S[k]["ids"])]
        km = P26.km(lang)
        seg = []
        for a in A:
            for s, l in zip(a["segs"], a["seg_labels"]):
                if l == lang.upper():
                    seg.append(km.perplexity(s))
        t0 = time.time()
        rel = P25.relevance(xs, S[k]["texts"])
        gpu_add("bars_relevance", time.time() - t0)
        T = dict(n_seg=len(seg), n_rel=len(rel), ppl_thr=None, rel_thr=None)
        if len(seg) >= MIN_REF:
            T.update(ppl_mean=st.mean(seg), ppl_sd=st.stdev(seg), ppl_thr=st.mean(seg) + SD_K * st.stdev(seg),
                     ppl_median=st.median(seg), ppl_share_above=sum(p > st.mean(seg) + SD_K * st.stdev(seg)
                                                                    for p in seg) / len(seg))
        if len(rel) >= MIN_REF:
            T.update(rel_mean=st.mean(rel), rel_sd=st.stdev(rel), rel_thr=st.mean(rel) - SD_K * st.stdev(rel))
        B["bars"][k] = T
        B["detail"][k] = dict(seg_ppl=seg, rel=rel)
        jdump(B, BARP)
    return [BARP, sp], "bars: " + "; ".join(
        f"{NAME[k]} fluency {_f(B['bars'][k]['ppl_thr'])} ({B['bars'][k]['n_seg']} segments), "
        f"relevance {_f(B['bars'][k]['rel_thr'], 3)}" for k in KEYS)


def _f(x, nd=0):
    return "N/A" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------- stage 0: sanity (§5, A13-A17)
def run_stage0(tag):
    dev = dev_items()
    good, bad, salad = stage0_sets(dev)
    V_ = score_items(good + [it for it in bad if it not in good] + salad, tag=tag)
    R = eval_stage0(good, bad, salad, V_)
    R.update(check_sha=V.sha(), verdicts=V_)
    return R


def stage_sanity():
    R = run_stage0("_sanity")
    if SMOKE:
        R["passed"] = True
    jdump(R, SANP)
    note = ("stage 0 PASSED" if R["passed"] else "stage 0 FAILED") + (
        f": known good {_f(R['good']['pass_rate'], 3)} pass (n {R['good']['n']}); known bad 27a "
        f"{_f(R['bad27a']['fail_rate'], 3)} fail (n {R['bad27a']['n']}); 22d word salad "
        f"{_f(R['salad']['fail_rate'], 3)} fail (n {R['salad']['n']})")
    return [SANP], note


def go():
    return jload(SANP)["passed"]


# ---------------------------------------------------------------- stage 1: development (A18)
def dev_score(tag="_dev"):
    dev = dev_items()
    V_ = score_items(dev, tag=tag)
    A = agreement(dev, V_)
    return dict(check_sha=V.sha(), agreement=A, verdicts=V_), dev


def dev_work_report(D, dev, path):
    """A readable list of development disagreements for Claude Code's adjustment work (not part of the results)."""
    V_ = D["verdicts"]
    A = D["agreement"]
    with open(path, "w") as f:
        f.write(f"# Development disagreements, check sha {D['check_sha'][:12]}\n\n")
        f.write(f"agreement {A['all']['agree']:.3f}; false pass {A['all']['n_false_pass']}, false fail "
                f"{A['all']['n_false_fail']}; per language " + ", ".join(
                    f"{l} {v['agree']:.2f}" for l, v in A['per_lang'].items()) + "\n\n")
        f.write(f"false-fail attribution {A['attr_false_fail']}\nfalse-pass attribution {A['attr_false_pass']}\n\n")
        byid = {it["id"]: it for it in dev}
        for d in A["disagreements"]:
            it, v = byid[d["id"]], V_[d["id"]]
            f.write(f"## {d['id']} {it['lang']} {it['cond']} v2={'pass' if d['v2'] else 'FAIL'} "
                    f"reading={'pass' if d['reading'] else 'FAIL'} {it['label']}\n")
            f.write(f"failed: {v.get('failed')}; lang_fail_segs {v['lang_fail_segs']}; foreign {v['foreign_share']:.4f} "
                    f"'{v['foreign_chars']}'; turns {v['turn_hits']}; mixed {v['mixed_words']}; byte_runs "
                    f"{v['byte_runs']}; fffd {v['fffd']}; max_ppl {_f(v['max_ppl'])}; rel {v['rel']:.3f}; "
                    f"rep3 {v['rep3']:.2f}\n\n```\n{it['text']}\n```\n\n")


def stage_dev():
    if not go():
        return [], "skipped: stage 0 failed"
    D, dev = dev_score()
    jdump(D, DEVP)
    os.makedirs(WORK, exist_ok=True)
    dev_work_report(D, dev, os.path.join(WORK, f"dev_report_{D['check_sha'][:8]}.md"))
    A = D["agreement"]
    return [DEVP], (f"development agreement (check as pushed) {_f(A['all']['agree'], 3)}; false pass "
                    f"{A['all']['n_false_pass']}, false fail {A['all']['n_false_fail']}; " + ", ".join(
                        f"{l} {_f(v['agree'], 2)}" for l, v in A["per_lang"].items()))


def devscore():
    """Iteration helper (A18): development set + stage 0 sets with the current check_v2.py. No status change."""
    D, dev = dev_score("_deviter")
    R = run_stage0("_deviter")
    d = os.path.join(OUT, "dev_iter")
    jdump(dict(check_sha=D["check_sha"], agreement={k: v for k, v in D["agreement"].items() if k != "disagreements"},
               stage0={k: v for k, v in R.items() if k != "verdicts"}), os.path.join(d, f"{D['check_sha'][:8]}.json"))
    os.makedirs(WORK, exist_ok=True)
    dev_work_report(D, dev, os.path.join(WORK, f"dev_report_{D['check_sha'][:8]}.md"))
    A = D["agreement"]
    print(json.dumps(dict(sha=D["check_sha"][:8], agree=A["all"], per_lang={l: v["agree"] for l, v in
                                                                            A["per_lang"].items()},
                          attr_ff=A["attr_false_fail"], attr_fp=A["attr_false_pass"],
                          stage0={k: R[k] for k in ("good", "bad27a", "salad", "passed")},
                          good_failed=R["good_failed"], bad_passed=R["bad_passed"],
                          salad_passed=len(R["salad_passed"])), indent=1, ensure_ascii=False))


def stage_freeze():
    if not go():
        return [], "skipped: stage 0 failed"
    if not SMOKE:
        ok = wait_for("freeze", lambda: os.path.exists(FREEZE), "runs/phase27b/dev_freeze.json")
        if not ok:
            return [], "freeze file never appeared: v2 as pushed is used (A29)"
        F = jload(FREEZE)
        assert F["check_sha"] == V.sha(), "check_v2.py differs from the frozen version"
    D, _ = dev_score("_devfinal")
    R = run_stage0("_final")
    D["stage0_final"] = {k: v for k, v in R.items() if k != "verdicts"}
    D["stage0_final_verdicts"] = R["verdicts"]
    jdump(D, os.path.join(OUT, "dev_final.json"))
    A = D["agreement"]
    note = (f"frozen check {V.sha()[:12]}: development agreement {_f(A['all']['agree'], 3)}; stage 0 with the frozen "
            f"check {'passes' if R['passed'] else 'FAILS'} (good {_f(R['good']['pass_rate'], 3)}, bad "
            f"{_f(R['bad27a']['fail_rate'], 3)}, salad {_f(R['salad']['fail_rate'], 3)})")
    return [os.path.join(OUT, "dev_final.json"), FREEZE, os.path.join(REPO_DIR, "PHASE27B_AMENDMENTS.md"),
            os.path.join(REPO_DIR, "check_v2.py")], note


def frozen_ok():
    p = os.path.join(OUT, "dev_final.json")
    return (not os.path.exists(p)) or jload(p)["stage0_final"]["passed"] or SMOKE


# ---------------------------------------------------------------- stage 1: test (A19-A21)
SHEET_HEAD = ("For each item record: in the target language (yes/no), coherent (yes/no), addresses the question "
              "(yes/partly/no).\n\n- *In the target language*: the reply is written in the target language; names, "
              "code and technical terms aside.\n- *Coherent*: a fluent native reader would find the reply well formed "
              "and sensible throughout.\n- *Truncation*: every reply was cut off at a length limit, so ending "
              "mid-sentence is not by itself incoherent.\n\n")


def write_sheets(sheet, label_path, prefix, title):
    os.makedirs(WORK, exist_ok=True)
    for lang in PILOT:
        its = [s for s in sheet if s["language"] == lang]
        if not its:
            continue
        with open(os.path.join(WORK, f"{prefix}_{lang.lower()}.md"), "w") as f:
            f.write(f"# {title}: {lang}\n\n{SHEET_HEAD}Write the labels as JSON "
                    "{id: {\"lang\": \"yes|no\", \"coherent\": \"yes|no\", \"addresses\": \"yes|partly|no\"}}.\n\n")
            for it in its:
                f.write(f"## {it['id']} (target: {it['language']})\n\n**Question:** {it['question'][:1500]}\n\n"
                        f"**Reply:**\n\n```\n{it['reply']}\n```\n\n")


def stage_testsheet():
    if not go() or not frozen_ok():
        return [], "skipped: stage 0 failed"
    xs = qs(DEV_SET)
    devq = set(sorted(random.Random(DEV_Q_SEED).sample(range(DEV_SET[2]), DEV_Q_N)))
    sheet, key = [], {}
    for k in KEYS:
        elig = [q for q in range(DEV_SET[2]) if q not in devq]
        random.Random(f"{TEST_DRAW}|{k}").shuffle(elig)
        items = []
        for j, c in enumerate(TEST_CONDS):
            items += [(c, q) for q in elig[j * TEST_PER_COND:(j + 1) * TEST_PER_COND]]
        random.Random(f"{TEST_SHUF}|{k}").shuffle(items)
        for j, (c, q) in enumerate(items):
            iid = f"{k[5:8]}-t{j:02d}"
            sm = sample27a(k, c)
            sheet.append(dict(id=iid, language=NAME[k], question=xs[q], reply=sm["texts"][q]))
            key[iid] = dict(key=k, cond=c, q=q)
    jdump(sheet, TEST_SHEET)
    jdump(key, TEST_KEY)
    write_sheets(sheet, TEST_LABELS, "test_sheet", "Phase 27b test reading sheet (labels hidden)")
    if SMOKE:
        jdump({s["id"]: dict(lang="yes", coherent="yes", addresses="yes") for s in sheet}, TEST_LABELS)
    return [TEST_SHEET, TEST_KEY], f"test sheet written: {len(sheet)} replies ({WORK}/test_sheet_<language>.md)"


def test_items():
    xs = qs(DEV_SET)
    key, lab = jload(TEST_KEY), jload(TEST_LABELS) if os.path.exists(TEST_LABELS) else {}
    cache, items = {}, []
    for iid, kk in key.items():
        k, c, q = kk["key"], kk["cond"], kk["q"]
        if (k, c) not in cache:
            cache[(k, c)] = sample27a(k, c)
        sm = cache[(k, c)]
        items.append(dict(id=iid, lang=NAME[k], question=xs[q], text=sm["texts"][q], ids=sm["ids"][q], cond=c, key=k,
                          q=q, label=lab.get(iid)))
    return items


def labels_complete(lp, kp):
    if not os.path.exists(lp):
        return False
    L, K = jload(lp), jload(kp)
    return all(i in L and set(L[i]) >= {"lang", "coherent", "addresses"} for i in K)


def stage_test():
    if not go() or not frozen_ok():
        return [], "skipped: stage 0 failed"
    ok = wait_for("test", lambda: labels_complete(TEST_LABELS, TEST_KEY), "runs/phase27b/test_labels.json")
    if not ok:
        return [], "test labels never completed: validation N/A (A29)"
    if not SMOKE:
        assert os.path.exists(FREEZE) and jload(FREEZE)["check_sha"] == V.sha(), "check differs from the frozen one"
        push([TEST_LABELS, FREEZE, STATUS], "test labels and frozen check pushed before v2 runs on the test set")
    items = test_items()
    V_ = score_items(items, tag="_test")
    A = agreement(items, V_)
    met = (A["all"]["agree"] is not None and A["all"]["agree"] >= AGREE_ALL
           and all(v["agree"] is not None and v["agree"] >= AGREE_LANG for v in A["per_lang"].values())
           and len(A["per_lang"]) == len(KEYS))
    jdump(dict(check_sha=V.sha(), agreement=A, validated=met, verdicts=V_,
               unsteered_rel={k: rate(sample_rel_none(k)) for k in KEYS}), TESTP)
    return [TESTP], (f"validation {'MET' if met else 'NOT MET'}: agreement {_f(A['all']['agree'], 3)} "
                     f"(false pass {A['all']['n_false_pass']}, false fail {A['all']['n_false_fail']}); " + ", ".join(
                         f"{l} {_f(v['agree'], 2)}" for l, v in A["per_lang"].items()))


def sample_rel_none(k):
    """A9: the unsteered model's relevance on heldout[0:200] (Phase 27a `none` checks)."""
    return sample27a(k, "none")["checks"]["rel"]


def validated():
    return os.path.exists(TESTP) and jload(TESTP)["validated"]


# ---------------------------------------------------------------- stage 2: re-screen (A23-A27)
def unit_D(k):
    u = torch.load(os.path.join(VEC_DIR, "p25a", f"D_L{LAYER}_{k}_s0.pt"), map_location="cpu")["unit"].float()
    return u / u.norm()


def RN():
    return jload(os.path.join(OUT_DIR, "phase25a", "model.json"))["residual_norm"][str(LAYER)]


def inlang(k):
    return jload(os.path.join(P27A, "inlang.json"))[k]["prompt"]


def screen_conds(k):
    return [(f"a{a}", NEUTRAL_SYSTEM, a) for a in ALPHAS] + [("oracle", f"Respond in {NAME[k]}.", None),
                                                             ("inlang", inlang(k), None)]


def scr_path(k, c):
    return os.path.join(SAMP, f"screen_{k}__{c}.json")


def p25_same(k, c, texts):
    """A25: share of replies identical to Phase 25a's (same code, questions, seed)."""
    nm = {"oracle": f"instr_{k}", "none": "base"}.get(c)
    if nm is None and c.startswith("a"):
        nm = f"D_L{LAYER}_{k}_a{c[1:]}"
    p = os.path.join(OUT_DIR, "phase25a", "samples", f"{nm}.json") if nm else None
    if not p or not os.path.exists(p) or SMOKE:
        return None
    old = jload(p)["texts"]
    return sum(a == b for a, b in zip(old, texts)) / len(texts)


def stage_screen():
    if not go() or not frozen_ok():
        return [], "skipped: stage 0 failed"
    xs = qs(SCREEN_SET)
    SC = jload(SCRP) if os.path.exists(SCRP) else dict(langs={}, skipped=[])
    model = tok = None
    t_gen = 0.0

    def gen(system, w):
        nonlocal model, tok, t_gen
        if model is None:
            model, tok = load_subject()
        t0 = time.time()
        r = P25.gen(model, tok, xs, system, w, LAYER if w is not None else None, seed=SEED, tokens=MAX_NEW)
        t_gen += time.time() - t0
        return r

    if not os.path.exists(scr_path("all", "none")):
        jdump(gen(NEUTRAL_SYSTEM, None), scr_path("all", "none"))
    none = jload(scr_path("all", "none"))
    SC["none"] = dict(p25a_identical=p25_same("all", "none", none["texts"]))
    for k in KEYS:
        if k in SC["langs"] and SC["langs"][k].get("done"):
            continue
        if gpu_hours() + t_gen / 3600 > GPU_CAP_H:
            SC["skipped"].append(k)
            disclose(f"GPU cap ({GPU_CAP_H} h) reached; stage 2 skipped {NAME[k]} (A31)")
            continue
        for c, system, a in screen_conds(k):
            if not os.path.exists(scr_path(k, c)):
                w = None if a is None else (unit_D(k) * a * RN()).cuda()
                jdump(dict(gen(system, w), cond=c, alpha=a, system=system), scr_path(k, c))
        items = []
        for c, _, _ in screen_conds(k):
            sm = jload(scr_path(k, c))
            items += [dict(id=f"{k}|{c}|{q}", lang=NAME[k], question=xs[q], text=t, ids=i, cond=c)
                      for q, (t, i) in enumerate(zip(sm["texts"], sm["ids"]))]
        items += [dict(id=f"{k}|none|{q}", lang=NAME[k], question=xs[q], text=t, ids=i, cond="none")
                  for q, (t, i) in enumerate(zip(none["texts"], none["ids"]))]
        V_ = score_items(items, tag="_screen")
        cell = dict(conds={}, verdicts=V_)
        for c, _, a in screen_conds(k) + [("none", None, None)]:
            vs = [V_[it["id"]] for it in items if it["cond"] == c]
            src = none if c == "none" else jload(scr_path(k, c))
            cell["conds"][c] = dict(summarize(vs), alpha=a, p25a_identical=p25_same(k, c, src["texts"]),
                                    n_success=sum(bool(v["success"]) for v in vs))
        cell["readings"] = screen_readings(k, cell)
        cell["done"] = True
        SC["langs"][k] = cell
        jdump(SC, SCRP)
        gpu_add("screen_generation", t_gen)
        t_gen = 0.0
        push([SCRP, SAMP, STATUS, GPUP], f"stage 2 {NAME[k]}")
        r = cell["readings"]
        log(f"screen {k}: best α {r['best_alpha']} ({_f(r['best_success'], 3)}), works {r['works']}")
    if model is not None:
        del model
        P26.free()
    return [SCRP, SAMP, GPUP], "re-screen: " + "; ".join(
        f"{NAME[k]} best α {SC['langs'][k]['readings']['best_alpha']} "
        f"({_f(SC['langs'][k]['readings']['best_success'], 2)}), prompts "
        f"{_f(SC['langs'][k]['conds']['oracle']['success'], 2)}/{_f(SC['langs'][k]['conds']['inlang']['success'], 2)}"
        for k in KEYS if k in SC["langs"])


def screen_readings(k, cell):
    """§7, A27."""
    cs = cell["conds"]
    al = [(a, cs[f"a{a}"]["n_success"], cs[f"a{a}"]["success"]) for a in ALPHAS]
    if any(s is None for _, _, s in al):
        return dict(best_alpha=None, best_success=None, works=None, best_prompt=None, falls=None)
    best_n = max(n for _, n, _ in al)
    best = min(a for a, n, _ in al if n == best_n)
    so, si = cs["oracle"]["n_success"], cs["inlang"]["n_success"]
    bp = "tie" if so == si else ("oracle" if so > si else "inlang")
    return dict(best_alpha=best, best_success=cs[f"a{best}"]["success"],
                works=any(s >= WORKS_MIN for _, _, s in al), best_prompt=bp, p25a_best_alpha=P25_BEST.get(k),
                falls=(best < P25_BEST[k]) if k in P25_BEST else None)


def stage_screenblind():
    if not go() or not frozen_ok():
        return [], "skipped: stage 0 failed"
    SC = jload(SCRP)
    xs = qs(SCREEN_SET)
    if not os.path.exists(SCR_KEY):
        sheet, key = [], {}
        for k in KEYS:
            if k not in SC["langs"] or SC["langs"][k]["readings"]["best_alpha"] is None:
                continue
            best = f"a{SC['langs'][k]['readings']['best_alpha']}"
            qq = list(range(SCREEN_SET[2]))
            random.Random(f"{SCR_DRAW}|{k}").shuffle(qq)
            items = []
            for j, c in enumerate([best, "oracle", "inlang"]):
                items += [(c, q) for q in qq[j * SCR_PER_COND:(j + 1) * SCR_PER_COND]]
            random.Random(f"{SCR_SHUF}|{k}").shuffle(items)
            for j, (c, q) in enumerate(items):
                iid = f"{k[5:8]}-s{j:02d}"
                sheet.append(dict(id=iid, language=NAME[k], question=xs[q], reply=jload(scr_path(k, c))["texts"][q]))
                key[iid] = dict(key=k, cond=c, q=q, best=c == best)
        jdump(sheet, SCR_SHEET)
        jdump(key, SCR_KEY)
        write_sheets(sheet, SCR_LABELS, "screen_sheet", "Phase 27b stage 2 reading sheet (labels hidden)")
        if SMOKE:
            jdump({s["id"]: dict(lang="yes", coherent="no", addresses="yes") for s in sheet}, SCR_LABELS)
        push([SCR_SHEET, SCR_KEY, STATUS], "stage 2 reading sheet written")
    ok = wait_for("screenblind", lambda: labels_complete(SCR_LABELS, SCR_KEY), "runs/phase27b/screen_labels.json")
    if not ok:
        return [SCR_SHEET, SCR_KEY], "stage 2 reading labels never completed: N/A (A29)"
    key, lab = jload(SCR_KEY), jload(SCR_LABELS)
    items = []
    for iid, kk in key.items():
        k, c, q = kk["key"], kk["cond"], kk["q"]
        items.append(dict(id=iid, lang=NAME[k], cond="best α" if kk["best"] else c, label=lab[iid],
                          vid=f"{k}|{c}|{q}"))
    V_ = {it["id"]: SC["langs"][P24.lkey(it["lang"])]["verdicts"][it["vid"]] for it in items}
    A = agreement(items, V_)
    jdump(dict(agreement=A), SCRBP)
    return [SCR_SHEET, SCR_KEY, SCR_LABELS, SCRBP], (f"stage 2 reading: agreement with v2 "
                                                     f"{_f(A['all']['agree'], 3)} over {A['all']['n']}")


# ---------------------------------------------------------------- glosses (A22) and spot-check items
def spot_items():
    if not os.path.exists(TESTP):
        return [], {}
    T = jload(TESTP)
    dis = sorted(d["id"] for d in T["agreement"]["disagreements"])
    spot = sorted(random.Random(SPOT_SEED).sample(dis, min(SPOT_N, len(dis))))
    ex = {}
    for d in T["agreement"]["disagreements"]:
        typ = "false_pass" if d["v2"] else "false_fail"
        ex.setdefault(d["lang"], {}).setdefault(typ, [])
        if len(ex[d["lang"]][typ]) < EX_N:
            ex[d["lang"]][typ].append(d["id"])
    return spot, ex


def stage_glosses():
    if not go() or not frozen_ok():
        return [], "skipped: stage 0 failed"
    spot, ex = spot_items()
    need = set(spot) | {i for v in ex.values() for ids in v.values() for i in ids}
    if os.path.exists(SCRBP):
        for d in jload(SCRBP)["agreement"]["disagreements"][:12]:
            need.add(d["id"])
    texts = {s["id"]: s["reply"] for s in (jload(TEST_SHEET) if os.path.exists(TEST_SHEET) else [])}
    texts.update({s["id"]: s["reply"] for s in (jload(SCR_SHEET) if os.path.exists(SCR_SHEET) else [])})
    GL = jload(GLOSSP) if os.path.exists(GLOSSP) else {}
    todo = {i: texts[i] for i in sorted(need) if i not in GL and i in texts and texts[i].strip()
            and P24.label(texts[i]) != "ENGLISH"}
    if todo:
        t0 = time.time()
        m, t = localcache.load_causal(GLOSSER, keep=[SUBJECT])
        names = list(todo)
        for j in range(0, len(names), 32):
            part = names[j:j + 32]
            outs = P25.greedy(m, t, [P25.chat(t, GLOSS_INSTR.format(t=todo[n])) for n in part], 200)
            for n, o in zip(part, outs):
                GL[n] = o
            jdump(GL, GLOSSP)
        del m
        P26.free()
        gpu_add("glosses", time.time() - t0)
    jdump(dict(spot=spot, examples=ex), os.path.join(OUT, "spot.json"))
    return [GLOSSP, os.path.join(OUT, "spot.json"), GPUP], f"glosses: {len(GL)} texts; spot-check {len(spot)} items"


# ---------------------------------------------------------------- report and end
def stage_report(reason=None):
    import report_27b
    paths = report_27b.write(OUT, reason)
    return ([] if SMOKE else paths), "results file"


def stage_end():
    if SMOKE:
        return [], "smoke"
    t0 = time.time()
    if os.path.exists(HOLD):
        overnight(f"27b end: waiting for {HOLD} to be removed (at most {HOLD_MAX // 3600} h)")
        while os.path.exists(HOLD) and time.time() - t0 < HOLD_MAX:
            time.sleep(60)
        overnight(f"27b end: hold {'released' if not os.path.exists(HOLD) else 'timed out'} after "
                  f"{(time.time() - t0) / 60:.0f} min")
    paths = ["PHASE27B_RESULTS.md", "PHASE27B_SPOTCHECK.md", "PHASE27B_DISCLOSURES.md", "PHASE27B_AMENDMENTS.md",
             "runs/phase27b", "check_v2.py", "pipeline_27b.py", "report_27b.py", "run_27b.sh"]
    push([os.path.join(REPO_DIR, p) for p in paths] + [STATUS], "end: results and data")
    ok, head = verify_remote()
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    tmp = f"/root/phase27b_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase27b.bundle")
    r = git("bundle", "create", tmp, f"^{BUNDLE_BASE}", BRANCH, check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git("bundle", "verify", out, check=False)
    bundle_ok = r.returncode == 0 and v.returncode == 0
    overnight(f"27b end: branch `{BRANCH}` local {head[:7]} remote verified={ok}; bundle {out} "
              f"{'verified' if bundle_ok else 'FAILED'}")
    if not (ok and bundle_ok):
        blocked(f"end: push verified={ok}, bundle verified={bundle_ok} {r.stderr[-200:]} {v.stderr[-200:]}")
    pod = os.environ.get("RUNPOD_POD_ID")
    set_status("end", state="done", note=f"pushed {head[:7]}, bundle verified; stopping pod {pod}")
    push([STATUS], "end: stopping the pod")
    ok2, head2 = verify_remote()
    overnight(f"27b end: final head {head2[:7]} remote verified={ok2}; stopping pod {pod} at "
              f"{time.strftime('%Y-%m-%dT%H:%M:%S')} UTC")
    subprocess.run(["runpodctl", "stop", "pod", pod])
    return [], "done"


STAGES = [("prereg", stage_prereg), ("bars", stage_bars), ("sanity", stage_sanity), ("dev", stage_dev),
          ("freeze", stage_freeze), ("testsheet", stage_testsheet), ("test", stage_test), ("screen", stage_screen),
          ("screenblind", stage_screenblind), ("glosses", stage_glosses), ("report", stage_report),
          ("end", stage_end)]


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
        if name == "dev" and not go():
            S = jload(SANP)
            finish("stage 0 sanity check failed: " + ", ".join(
                n for n in ("good", "bad27a", "salad") if not S[n]["passed"]))
            return
        if name == "testsheet" and not frozen_ok():
            finish("the frozen check fails stage 0 (A18)")
            return
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), name]).returncode
        if rc != 0:
            log(f"stage {name} exited with {rc}")
            sys.exit(rc)


def finish(reason):
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001
        open(os.path.join(REPO_DIR, "PHASE27B_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    elif len(sys.argv) > 1 and sys.argv[1] == "devscore":
        os.makedirs(OUT, exist_ok=True)
        devscore()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
