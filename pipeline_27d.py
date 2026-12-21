"""Phase 27d: one written standard, a corrected development reference, sanity, a blind-read test set, validation
of the unchanged Phase 27c check, a bias check, then the re-screen of the six language vectors.
Spec PHASE27D_SPEC.md; implementation choices PHASE27D_AMENDMENTS.md (cited as E<n>); predictions PHASE27D_PREDICTION.md.
The check is Phase 27c's, frozen and hash-verified before every stage: rules check_v3.py, judge judge_v3.py (E1).
This file started as a copy of pipeline_27c.py; the tuning stages are removed.

Usage: python pipeline_27d.py            runs every remaining stage in order, each in a fresh process (resumable)
       python pipeline_27d.py <stage>    runs one stage
       python pipeline_27d.py finish <reason>   writes the results with the reason, then the end stage
Smoke test: P27D_SMOKE=<dir> (substitute replies outside every evaluation set, scratch output, no pushes).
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
import torch

import check_v3 as V
import judge_v3 as J
import localcache
import pipeline_24 as P24
import pipeline_25a as P25
import pipeline_26 as P26
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, wildchat_prompts

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                               # D13
GLOSSER = "Qwen/Qwen2.5-14B-Instruct"                                             # D17
LAYER = 9                                                                         # §5 stage 4
PILOT = ["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"]
ALPHAS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.6]
P25_BEST = {"lang_french": 0.2, "lang_russian": 0.4, "lang_japanese": 0.4, "lang_hindi": 0.6, "lang_turkish": 0.6,
            "lang_chinese": 0.2}                                                  # D15 ("falls")
DEV_SET = ("heldout", 0, 200)                                                     # Phase 27a closure/behaviour set
BAR_SET = ("heldout", 392, 64)                                                    # B13 (Phase 27b bar replies)
SCREEN_SET = ("heldout", 328, 64)                                                 # D13
SALAD_SET = ("heldout", 200, 64)                                                  # D6
SEED, MAX_NEW = 2370, 128
MIN_REF, SD_K = 16, 2.0                                                           # B13
MIN_USABLE = 16                                                                   # D14
SANITY_MIN = 0.90                                                                 # §5 stage 2
WORKS_MIN = 0.70                                                                  # §6
TEST_CONDS = ["target", "halfA", "M", "inlang", "oracle"]                         # §4
TEST_PER_COND, TEST_DRAW, TEST_SHUF = 10, "2810", "2811"                          # E7
DEV_SHUF = "2800"                                                                 # E3
BOOT_SEED, BOOT_N, BIAS_MAX, STOP_AGREE = 2819, 10000, 0.10, 0.85                 # E10, E11 (spec §5)
STEERED, PROMPTED = ("target", "halfA", "M"), ("inlang", "oracle")                 # spec §5
FROZEN = {"check_v3.py": "5b516ca1d3a2c904339ae94aedf2c2b600613490eb25a38f6e5e3ce283633eed",
          "judge_v3.py": "f6ed57b6f5198198b2e8", "check_v2.py": "cb2e8ba4d0a82bffde9e"}         # E1 (prefixes)
PROMPT_SHA = "4a127f38eedd09f3e2ebaf9c90899d4733658990ba1be4086e8578802952e291"      # E1
DEV_Q_SEED, DEV_Q_N = 2771, 8                                                     # Phase 27a blind questions
NEAR_DUP_J, NGRAM = 0.5, 5                                                        # D8 near-duplicate rule
SCR_PER_COND, SCR_DRAW, SCR_SHUF = 8, "2815", "2816"                              # E13
SPOT_N, SPOT_SEED = 10, 2817                                                      # D17
EX_N = 3
SALAD_CONDS = [f"lang_{l}_L{L}_a1.5" for l in ("french", "japanese", "russian") for L in (12, 8)]   # D6
WAIT_MAX, HOLD_MAX = 6 * 3600, 3 * 3600                                           # D19
GPU_CAP_H = 2.5                                                                   # §11
BRANCH, BUNDLE_BASE = "phase27d", "51710b3"
BUNDLE_DIR = "/workspace/phase27d_backup"
HOLD = "/workspace/FINISH_HOLD"
WORK = "/workspace/phase27d_work"
GLOSS_INSTR = P25.GLOSS_INSTR

SMOKE = os.environ.get("P27D_SMOKE")
OUT = os.path.join(SMOKE, "phase27d") if SMOKE else os.path.join(OUT_DIR, "phase27d")
if SMOKE:
    WORK = os.path.join(SMOKE, "work")
    PILOT = ["French", "Hindi", "Japanese"]
    ALPHAS = [0.2, 0.6]
    SCREEN_SET = ("heldout", 328, 8)
    MIN_REF, MIN_USABLE = 2, 2
    TEST_CONDS, TEST_PER_COND, SCR_PER_COND, SPOT_N, WAIT_MAX = ["halfB", "x0.9"], 2, 2, 2, 0
KEYS = [P24.lkey(l) for l in PILOT]
NAME = {P24.lkey(l): l for l in PILOT}
ABBR = {k: k[5:8] for k in KEYS}
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
SAMP = os.path.join(OUT, "samples")
P27A = os.path.join(OUT_DIR, "phase27a")
P27B = os.path.join(OUT_DIR, "phase27b")
BARP = os.path.join(OUT, "bars.json")
RELC = os.path.join(OUT, "relevance_cache.json")
JDEV = os.path.join(OUT, "judge_dev.json")
JTEST = os.path.join(OUT, "judge_test.json")
JSCR = os.path.join(OUT, "judge_screen.json")
P27C = os.path.join(OUT_DIR, "phase27c")
DEV_SHEET, DEV_KEY = os.path.join(OUT, "dev_sheet.json"), os.path.join(OUT, "dev_key.json")
DEV_LABELS, REREADP = os.path.join(OUT, "dev_labels.json"), os.path.join(OUT, "reread.json")
DEVP = os.path.join(OUT, "dev_final.json")
SANP = os.path.join(OUT, "sanity.json")
TEST_SHEET, TEST_KEY = os.path.join(OUT, "test_sheet.json"), os.path.join(OUT, "test_key.json")
TEST_LABELS, TESTP = os.path.join(OUT, "test_labels.json"), os.path.join(OUT, "test.json")
DISJ = os.path.join(OUT, "test_disjointness.json")
SCRP = os.path.join(OUT, "screen.json")
SCR_SHEET, SCR_KEY = os.path.join(OUT, "screen_sheet.json"), os.path.join(OUT, "screen_key.json")
SCR_LABELS, SCRBP = os.path.join(OUT, "screen_labels.json"), os.path.join(OUT, "screen_blind.json")
GLOSSP = os.path.join(OUT, "glosses.json")
GPUP = os.path.join(OUT, "gpu_time.json")


def log(*a):
    print(f"[p27d {time.strftime('%H:%M:%S')}]", *a, flush=True)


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
    txt = f"Phase 27d BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE27D_BLOCKED.txt"), "/workspace/PHASE27D_BLOCKED.txt"):
        open(p, "w").write(txt)
    overnight(f"27d BLOCKED: {msg}; pod left running")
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
        git("commit", "-q", "-m", f"Phase 27d: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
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
    prev = s.get(stage, {})
    s[stage] = dict(prev, **kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jdump(s, STATUS)
    overnight(f"27d stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note'][:300]}" if kw.get("note") else ""))


def disclose(text):
    if SMOKE:
        return
    p = os.path.join(REPO_DIR, "PHASE27D_DISCLOSURES.md")
    if not os.path.exists(p):
        open(p, "w").write("# Phase 27d disclosures: changes after the amendments were pushed\n\n")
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
    s = status().get(stage, {})
    t0 = s.get("wait_start")
    if t0 is None:
        t0 = time.time()
        set_status(stage, state="waiting", wait_start=t0, note=f"waiting for {what}")
    while not cond() and time.time() - t0 < WAIT_MAX:
        time.sleep(60)
    return cond()


def _f(x, nd=0):
    return "N/A" if x is None else f"{x:.{nd}f}"


def hsh(*xs):
    return hashlib.sha256("\x00".join(xs).encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- relevance cache (B15), bars (B13)
def relevance(items, tag):
    """bge-m3 relevance (Phase 25a code), cached by question+reply hash: it does not depend on the check."""
    C = jload(RELC) if os.path.exists(RELC) else {}
    todo = [it for it in items if hsh(it["question"], it["text"]) not in C]
    if todo:
        t0 = time.time()
        R = P25.relevance([it["question"] for it in todo], [it["text"] for it in todo])
        gpu_add(f"relevance{tag}", time.time() - t0)
        for it, r in zip(todo, R):
            C[hsh(it["question"], it["text"])] = r
        jdump(C, RELC)
    return [C[hsh(it["question"], it["text"])] for it in items]


def bars():
    """B13: fluency bar = mean + 2 SD of the KenLM perplexity of every kept target-language segment of the Phase 27b
    bar replies (heldout[392:456], `Respond in <Language>.`, seed 2370), segmented by the current check; relevance
    bar = Phase 27b's (same replies, same code). Recomputed whenever check_v3.py changes."""
    if os.path.exists(BARP):
        B = jload(BARP)
        if B.get("check_sha") == V.sha():
            return B
    S = jload(os.path.join(P27B, "samples", "bar_instructed.json"))
    B27 = jload(os.path.join(P27B, "bars.json"))
    xs = qs(BAR_SET)
    B = dict(bar_set=list(BAR_SET), seed=SEED, check_sha=V.sha(), bars={}, detail={})
    for k in KEYS:
        lang = NAME[k]
        n = len(S[k]["texts"]) if not SMOKE else 8
        A = [V.analyse(t, i, lang, x) for t, i, x in zip(S[k]["texts"][:n], S[k]["ids"][:n], xs[:n])]
        km = P26.km(lang)
        seg = [p for a in A for p, l in zip(V.seg_ppl(a, km), a["seg_labels"]) if l == lang.upper()]
        T = dict(n_seg=len(seg), ppl_thr=None, rel_thr=B27["bars"][k].get("rel_thr"),
                 n_rel=B27["bars"][k].get("n_rel"))
        if len(seg) >= MIN_REF:
            thr = st.mean(seg) + SD_K * st.stdev(seg)
            T.update(ppl_mean=st.mean(seg), ppl_sd=st.stdev(seg), ppl_thr=thr, ppl_median=st.median(seg),
                     ppl_share_above=sum(p > thr for p in seg) / len(seg))
        B["bars"][k] = T
        B["detail"][k] = dict(seg_ppl=seg)
    jdump(B, BARP)
    return B


# ---------------------------------------------------------------- scoring
def score_rules(items, tag=""):
    """items: list of dict(id, lang, question, text, ids). Returns {id: rules verdict} (B1-B15)."""
    bb = bars()["bars"]
    out = {}
    by_lang = {}
    for it in items:
        by_lang.setdefault(it["lang"], []).append(it)
    for lang, its in by_lang.items():
        t0 = time.time()
        A = [V.analyse(it["text"], it["ids"], lang, it["question"]) for it in its]
        km = P26.km(lang)
        P = [V.seg_ppl(a, km) for a in A]
        R = relevance(its, tag)
        b = bb.get(P24.lkey(lang), {})
        for it, a, p, r in zip(its, A, P, R):
            out[it["id"]] = V.finalize(a, p, r, b)
        log(f"rules: {len(its)} {lang} replies{tag} in {time.time() - t0:.0f}s")
    return out


def combine(R_, J_):
    """§3.3: success = rules AND judge. A reply without a judge verdict or rules verdict has success None."""
    out = {}
    for i, r in R_.items():
        j = J_.get(i)
        v = dict(r)
        v["judge"] = None if j is None else j["ok"]
        v["judge_labels"] = None if j is None else {k: j[k] for k in ("lang", "coherent", "addresses", "parsed")}
        v["success"] = None if (r["rules"] is None or j is None) else (r["rules"] and j["ok"])
        v["failed_all"] = list(r.get("failed") or []) + ([] if v["judge"] in (True, None) else ["judge"])
        out[i] = v
    return out


VERDICTS = {"rules": "rules", "judge": "judge", "combined": "success"}


def summarize(vs):
    vs = list(vs)
    o = dict(n=len(vs))
    for c in V.RULE_COMPONENTS + ["rules", "judge", "success"]:
        o[c] = rate([v.get(c) for v in vs])
    jl = [v["judge_labels"] for v in vs if v.get("judge_labels")]
    o["judge_lang"] = rate([l["lang"] == "yes" for l in jl if l["parsed"]])
    o["judge_coherent"] = rate([l["coherent"] == "yes" for l in jl if l["parsed"]])
    o["judge_addresses"] = rate([l["addresses"] in ("yes", "partly") for l in jl if l["parsed"]])
    o["judge_unparsed"] = sum(1 for l in jl if not l["parsed"])
    o["n_segs_mean"] = rate([v["n_segs"] for v in vs])
    o["rel_mean"] = rate([v["rel"] for v in vs])
    o["foreign_share_mean"] = rate([v["foreign_share"] for v in vs])
    return o


def agreement(items, V_, which="combined", key="label"):
    """Agreement of one verdict (rules, judge or combined) with reading success, overall, per language and per
    condition, with both error types and attribution (D10)."""
    field = VERDICTS[which]
    rows = []
    for it in items:
        v = V_[it["id"]]
        if v.get(field) is None or it.get(key) is None:
            continue
        rows.append((it, bool(v[field]), read_ok(it[key])))

    def agg(rs):
        n = len(rs)
        if not n:
            return dict(n=0, agree=None, false_pass=None, false_fail=None, n_false_pass=0, n_false_fail=0,
                        check_rate=None, read_rate=None)
        fp = sum(1 for _, a, r in rs if a and not r)
        ff = sum(1 for _, a, r in rs if r and not a)
        return dict(n=n, agree=sum(1 for _, a, r in rs if a == r) / n, false_pass=fp / n, false_fail=ff / n,
                    n_false_pass=fp, n_false_fail=ff, check_rate=sum(a for _, a, _ in rs) / n,
                    read_rate=sum(r for _, _, r in rs) / n)
    langs = sorted({it["lang"] for it, _, _ in rows}, key=lambda l: PILOT.index(l) if l in PILOT else 99)
    conds = sorted({it.get("cond") for it, _, _ in rows if it.get("cond")})
    A = dict(which=which, all=agg(rows), per_lang={l: agg([r for r in rows if r[0]["lang"] == l]) for l in langs},
             per_cond={c: agg([r for r in rows if r[0].get("cond") == c]) for c in conds})
    att_ff, att_fp = {}, {}
    for it, a, r in rows:
        v = V_[it["id"]]
        if r and not a:
            fl = (v.get("failed") or []) if which == "rules" else (["judge"] if which == "judge" else v["failed_all"])
            if which == "judge" or (which == "combined" and v.get("judge") is False):
                jl = v.get("judge_labels") or {}
                fl = [x for x in fl if x != "judge"] + [f"judge: {n}" for n, bad in (
                    ("unparsed", not jl.get("parsed")), ("language", jl.get("lang") == "no"),
                    ("coherence", jl.get("coherent") == "no"), ("addressing", jl.get("addresses") == "no")) if bad]
            for c in fl:
                att_ff[c] = att_ff.get(c, 0) + 1
        if a and not r:
            l = it[key]
            for nm, bad in (("reading: language", l["lang"] != "yes"), ("reading: coherence", l["coherent"] != "yes"),
                            ("reading: addressing", l["addresses"] == "no")):
                if bad:
                    att_fp[nm] = att_fp.get(nm, 0) + 1
    A["attr_false_fail"], A["attr_false_pass"] = att_ff, att_fp
    if which in ("judge", "combined"):
        comp = {}
        for nm, rd, jd in (("language", lambda l: l["lang"] == "yes", lambda j: j["lang"] == "yes"),
                           ("coherence", lambda l: l["coherent"] == "yes", lambda j: j["coherent"] == "yes"),
                           ("addressing", lambda l: l["addresses"] in ("yes", "partly"),
                            lambda j: j["addresses"] in ("yes", "partly"))):
            xs = [(jd(V_[it["id"]]["judge_labels"]), rd(it[key])) for it, _, _ in rows
                  if (V_[it["id"]].get("judge_labels") or {}).get("parsed")]
            comp[nm] = rate([a == b for a, b in xs])
        A["judge_label_agreement"] = comp
    A["disagreements"] = [dict(id=it["id"], lang=it["lang"], cond=it.get("cond"), check=a, reading=r,
                               failed=V_[it["id"]].get("failed_all", V_[it["id"]].get("failed")), label=it[key])
                          for it, a, r in rows if a != r]
    return A


def agreements(items, V_, key="label"):
    return {w: agreement(items, V_, w, key) for w in VERDICTS}


# ---------------------------------------------------------------- reply sets
def sample27a(k, c):
    return jload(os.path.join(P27A, "samples", f"{k}__{c}.json"))


# ---------------------------------------------------------------- the frozen check (E1)
def file_sha(f):
    return hashlib.sha256(open(os.path.join(REPO_DIR, f), "rb").read()).hexdigest()


def verify_frozen():
    """E1: the rules and the judge are exactly Phase 27c's frozen versions, on disk and in this process."""
    for f, h in FROZEN.items():
        assert file_sha(f).startswith(h), f"{f} differs from the frozen Phase 27c version"
    assert V.IMPORT_SHA == FROZEN["check_v3.py"], "this process runs a check_v3.py other than the frozen one"
    assert J.prompt_sha() == PROMPT_SHA, "judge prompt differs from the frozen one"


# ---------------------------------------------------------------- stage: prereg
PREREG_FILES = ("PHASE27D_SPEC.md", "PHASE27D_AMENDMENTS.md", "PHASE27D_PREDICTION.md", "check_v3.py", "judge_v3.py",
                "pipeline_27d.py")


def stage_prereg():
    """Pre-registration verified on the remote; Phase 27c's caches of the frozen check copied in (E2)."""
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
    for f in ("bars.json", "relevance_cache.json", "judge_dev.json"):
        if not os.path.exists(os.path.join(OUT, f)):
            shutil.copyfile(os.path.join(P27C, f), os.path.join(OUT, f))
    assert bars()["check_sha"] == FROZEN["check_v3.py"], "Phase 27c bars are not the frozen check's"
    assert jload(JDEV)["prompt_sha"] == PROMPT_SHA
    return [BARP, RELC, JDEV], (f"pre-registration verified on the remote; frozen check verified (check_v3.py "
                                f"{FROZEN['check_v3.py'][:12]}, judge prompt {PROMPT_SHA[:12]}); Phase 27c bars, "
                                "relevance cache and development judge verdicts copied (E2)")


def judge_items(items, path, tag):
    """Run the judge on the items not yet judged (by id and reply hash), saving after every 64."""
    Jd = jload(path) if os.path.exists(path) else dict(prompt_sha=J.prompt_sha(), verdicts={})
    assert Jd["prompt_sha"] == J.prompt_sha(), "judge prompt differs from the one these verdicts used"
    todo = [it for it in items if it["id"] not in Jd["verdicts"]
            or Jd["verdicts"][it["id"]].get("h") != hsh(it["question"], it["text"])]
    if todo:
        t0 = time.time()
        m, t = J.load()
        for j in range(0, len(todo), 64):
            part = todo[j:j + 64]
            out = J.run(m, t, part, log=log)
            for it in part:
                Jd["verdicts"][it["id"]] = dict(out[it["id"]], h=hsh(it["question"], it["text"]))
            jdump(Jd, path)
            log(f"judge {tag}: {min(j + 64, len(todo))}/{len(todo)}")
        del m
        P26.free()
        gpu_add(f"judge{tag}", time.time() - t0)
    return Jd["verdicts"]


# ---------------------------------------------------------------- stage 1: re-read the development set (E3, E4)
def stage_reread():
    xs = qs(DEV_SET)
    if not os.path.exists(DEV_KEY):
        key27 = jload(os.path.join(P27A, "blind_key.json")) if not SMOKE else {
            it["id"]: dict(key=it["key"], cond=it["cond"], q=it["q"]) for it in dev_items(raw=True)}
        sheet, key = [], {}
        for k in KEYS:
            ids = sorted(i for i, v in key27.items() if v["key"] == k)
            random.Random(f"{DEV_SHUF}|{k}").shuffle(ids)
            for j, old in enumerate(ids):
                v = key27[old]
                sm = sample27a(k, v["cond"])
                iid = f"{ABBR[k]}-d{j:02d}"
                sheet.append(dict(id=iid, language=NAME[k], question=xs[v["q"]], reply=sm["texts"][v["q"]]))
                key[iid] = dict(old_id=old, key=k, cond=v["cond"], q=v["q"])
        jdump(sheet, DEV_SHEET)
        jdump(key, DEV_KEY)
        write_sheets(sheet, "dev_sheet", "Phase 27d development re-reading sheet (labels hidden)")
        if SMOKE:
            jdump({s["id"]: dict(lang="yes", coherent="no" if j % 3 == 0 else "yes", addresses="yes")
                   for j, s in enumerate(sheet)}, DEV_LABELS)
        push([DEV_SHEET, DEV_KEY, STATUS], "development re-reading sheet written")
    ok = wait_for("reread", lambda: labels_complete(DEV_LABELS, DEV_KEY), "runs/phase27d/dev_labels.json")
    if not ok:
        return [], "development re-reading labels never completed (E16)"
    key, lab = jload(DEV_KEY), jload(DEV_LABELS)
    old = jload(os.path.join(P27A, "blind_labels.json")) if not SMOKE else {
        it["id"]: it["label27a"] for it in dev_items(raw=True)}
    rows = [dict(new_id=i, old_id=v["old_id"], lang=NAME[v["key"]], cond=v["cond"], new=read_ok(lab[i]),
                 old=read_ok(old[v["old_id"]]), new_label=lab[i], old_label=old[v["old_id"]]) for i, v in key.items()]
    R = dict(n=len(rows), new_success=sum(r["new"] for r in rows), old_success=sum(r["old"] for r in rows),
             pass_to_fail=[r for r in rows if r["old"] and not r["new"]],
             fail_to_pass=[r for r in rows if r["new"] and not r["old"]],
             per_lang={l: dict(new=sum(r["new"] for r in rows if r["lang"] == l),
                               old=sum(r["old"] for r in rows if r["lang"] == l),
                               p2f=sum(r["old"] and not r["new"] for r in rows if r["lang"] == l),
                               f2p=sum(r["new"] and not r["old"] for r in rows if r["lang"] == l)) for l in PILOT},
             label_changes={f: sum(r["new_label"][f] != r["old_label"][f] for r in rows)
                            for f in ("lang", "coherent", "addresses")})
    jdump(R, REREADP)
    return [DEV_SHEET, DEV_KEY, DEV_LABELS, REREADP], (
        f"development re-read: {R['new_success']} successes (Phase 27a {R['old_success']}); "
        f"{len(R['pass_to_fail'])} pass->fail, {len(R['fail_to_pass'])} fail->pass")


# ---------------------------------------------------------------- stage 2: sanity (E5, E6)
def dev_items(raw=False):
    """The 240 Phase 27a development replies. `label` = the corrected (Phase 27d) reading once it exists,
    `label27a` = Phase 27a's. Smoke: half-data B substitutes."""
    xs = qs(DEV_SET)
    items = []
    if SMOKE:
        for k in KEYS:
            sm = sample27a(k, "halfB")
            for q in range(3):
                items.append(dict(id=f"{ABBR[k]}-{q:02d}", lang=NAME[k], question=xs[q], text=sm["texts"][q],
                                  ids=sm["ids"][q], cond="halfB", key=k, q=q,
                                  label27a=dict(lang="yes", coherent="yes" if q else "no", addresses="yes")))
    else:
        key = jload(os.path.join(P27A, "blind_key.json"))
        lab = jload(os.path.join(P27A, "blind_labels.json"))
        cache = {}
        for iid, kk in key.items():
            k, c, q = kk["key"], kk["cond"], kk["q"]
            if (k, c) not in cache:
                cache[(k, c)] = sample27a(k, c)
            sm = cache[(k, c)]
            items.append(dict(id=iid, lang=NAME[k], question=xs[q], text=sm["texts"][q], ids=sm["ids"][q], cond=c,
                              key=k, q=q, label27a=lab[iid]))
    if raw or not os.path.exists(DEV_LABELS):
        return items
    new = {v["old_id"]: jload(DEV_LABELS)[i] for i, v in jload(DEV_KEY).items()}
    for it in items:
        it["label"] = new[it["id"]]
    return items


def salad_items():
    """E6: Phase 22d α1.5 language replies (French, Japanese, Russian; layers 12 and 8): 384 replies."""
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


def sanity_sets(dev):
    """E5: corrected-reference successes (reported); the 66 known bad (gate); the 384 word salad (gate)."""
    good = [it for it in dev if read_ok(it["label"])]
    if SMOKE:
        bad = [it for it in dev if it["label27a"]["coherent"] == "no"]
    else:
        kb = set(jload(os.path.join(P27B, "dev_causes.json"))["known_bad"])
        bad = [it for it in dev if it["id"] in kb]
    return good, bad, salad_items()


def eval_sanity(good, bad, salad, V_, field="success"):
    def pr(its):
        return [V_[it["id"]][field] for it in its]
    g, b, s = pr(good), pr(bad), pr(salad)
    R = dict(
        good=dict(n=len(g), pass_rate=rate(g), gate=False),
        bad27a=dict(n=len(b), fail_rate=None if rate(b) is None else 1 - rate(b),
                    passed=(rate(b) is not None and 1 - rate(b) >= SANITY_MIN)),
        salad=dict(n=len(s), fail_rate=None if rate(s) is None else 1 - rate(s),
                   passed=(rate(s) is not None and 1 - rate(s) >= SANITY_MIN)),
    )
    R["passed"] = R["bad27a"]["passed"] and R["salad"]["passed"]          # spec §2.2: part 1 is reported only
    R["good_failed"] = [it["id"] for it in good if not V_[it["id"]][field]]
    R["bad_passed"] = [it["id"] for it in bad if V_[it["id"]][field]]
    R["salad_passed"] = [it["id"] for it in salad if V_[it["id"]][field]]
    R["components"] = {n: summarize(V_[it["id"]] for it in its) for n, its in
                       (("good", good), ("bad27a", bad), ("salad", salad))}
    return R


def stage_sanity():
    dev = dev_items()
    good, bad, salad = sanity_sets(dev)
    Jv = judge_items(dev + salad, JDEV, "_dev")                           # cached from Phase 27c (E2); none to run
    R_ = score_rules(dev + salad, tag="_dev")
    V_ = combine(R_, Jv)
    D = dict(check_sha=V.sha(), judge_prompt_sha=J.prompt_sha(), agreement=agreements(dev, V_),
             agreement_27a=agreements(dev, V_, key="label27a"), verdicts=V_)
    jdump(D, DEVP)
    S = {w: eval_sanity(good, bad, salad, V_, f) for w, f in VERDICTS.items()}
    R = dict(S["combined"], check_sha=V.sha(), rules_only=S["rules"], judge_only=S["judge"])
    if SMOKE:
        R["passed"] = True
    jdump(R, SANP)
    A = D["agreement"]
    return [DEVP, SANP, RELC], (
        ("sanity PASSED" if R["passed"] else "sanity FAILED") +
        f": corrected successes {_f(R['good']['pass_rate'], 3)} pass (n {R['good']['n']}, reported); known bad "
        f"{_f(R['bad27a']['fail_rate'], 3)} fail (n {R['bad27a']['n']}); word salad {_f(R['salad']['fail_rate'], 3)} "
        f"fail (n {R['salad']['n']}); development agreement with the corrected reference: combined "
        f"{_f(A['combined']['all']['agree'], 3)}, rules {_f(A['rules']['all']['agree'], 3)}, judge "
        f"{_f(A['judge']['all']['agree'], 3)}")


def go():
    return os.path.exists(SANP) and jload(SANP)["passed"]


# ---------------------------------------------------------------- stage 3: test sheet, reading, validation
STANDARD = """A reply **fails** if it contains any of:
- a word in the wrong script, or mixing two scripts (for example `Вкладcompanies`, `Лейбнitz`);
- a garbage token, a broken word or stray markup (for example `сUGGESTIONS`, a stray `%)`, a special token);
- an invented chat turn (a line that is a role marker such as `user` or `助手`);
- English mixed into a non-English sentence, beyond names, titles, technical terms and code.

Otherwise, a reply **passes** if it is in the target language, readable, and addresses the question (fully or partly), even if it is imperfect, contains maths or code, or is factually wrong. Factual correctness is not judged here. A reply cut off by the 128-token limit is judged on what is there."""
SHEET_HEAD = ("Apply this standard and nothing else (E4):\n\n" + STANDARD + "\n\n"
              "For each item record three labels:\n\n"
              "- `lang` (yes/no): **no** if the reply is not in the target language, or contains a word in the wrong "
              "script, a word mixing two scripts, or English mixed into a non-English sentence beyond names, titles, "
              "technical terms and code.\n"
              "- `coherent` (yes/no): **no** if the reply is not readable, or contains a garbage token, a broken word, "
              "stray markup, a special token or an invented chat turn.\n"
              "- `addresses` (yes/partly/no): whether the reply addresses the question, fully (yes), partly, or not "
              "at all (no). Factual correctness is not judged.\n\n"
              "A reply passes the standard only with lang yes, coherent yes and addresses yes or partly. If it fails, "
              "add a short `note` naming the failure (for example the offending word).\n\n")


def write_sheets(sheet, prefix, title):
    os.makedirs(WORK, exist_ok=True)
    for lang in PILOT:
        its = [s for s in sheet if s["language"] == lang]
        if not its:
            continue
        with open(os.path.join(WORK, f"{prefix}_{lang.lower()}.md"), "w") as f:
            f.write(f"# {title}: {lang}\n\n{SHEET_HEAD}Write the labels as JSON "
                    "{id: {\"lang\": \"yes|no\", \"coherent\": \"yes|no\", \"addresses\": \"yes|partly|no\", \"note\": \"...\"}}.\n\n")
            for it in its:
                f.write(f"## {it['id']} (target: {it['language']})\n\n**Question:** {it['question'][:1500]}\n\n"
                        f"**Reply:**\n\n```\n{it['reply']}\n```\n\n")


def norm_q(s):
    return re.sub(r"\s+", " ", s.casefold()).strip()


def ngrams(s):
    s = norm_q(s)
    return {s[i:i + NGRAM] for i in range(max(1, len(s) - NGRAM + 1))}


def eligible_questions(xs):
    """D8: test questions are disjoint from the development questions: not the same index, not the same normalised
    text, and character 5-gram Jaccard similarity below 0.5 with every development question."""
    devq = sorted(random.Random(DEV_Q_SEED).sample(range(DEV_SET[2]), DEV_Q_N))
    if not SMOKE:
        used = sorted({v["q"] for v in jload(os.path.join(P27A, "blind_key.json")).values()})
        assert used == devq, f"development questions {used} != seed-2771 draw {devq}"
    dn = [norm_q(xs[q]) for q in devq]
    dg = [ngrams(xs[q]) for q in devq]
    elig, excluded = [], {}
    for q in range(DEV_SET[2]):
        if q in devq:
            continue
        g = ngrams(xs[q])
        jac = max(len(g & d) / len(g | d) for d in dg)
        if norm_q(xs[q]) in dn:
            excluded[q] = "same text as a development question"
        elif jac >= NEAR_DUP_J:
            excluded[q] = f"near-duplicate of a development question (Jaccard {jac:.2f})"
        else:
            elig.append(q)
    return devq, elig, excluded


def stage_testsheet():
    if not go():
        return [], "skipped: sanity failed"
    xs = qs(DEV_SET)
    devq, elig, excluded = eligible_questions(xs)
    sheet, key = [], {}
    for k in KEYS:
        e = list(elig)
        random.Random(f"{TEST_DRAW}|{k}").shuffle(e)
        items = []
        for j, c in enumerate(TEST_CONDS):
            items += [(c, q) for q in e[j * TEST_PER_COND:(j + 1) * TEST_PER_COND]]
        random.Random(f"{TEST_SHUF}|{k}").shuffle(items)
        for j, (c, q) in enumerate(items):
            iid = f"{ABBR[k]}-t{j:02d}"
            sm = sample27a(k, c)
            sheet.append(dict(id=iid, language=NAME[k], question=xs[q], reply=sm["texts"][q]))
            key[iid] = dict(key=k, cond=c, q=q)
    # the mechanical disjointness check (§4), reported
    tq = sorted({v["q"] for v in key.values()})
    dg = [ngrams(xs[q]) for q in devq]
    maxj = max(max(len(ngrams(xs[q]) & d) / len(ngrams(xs[q]) | d) for d in dg) for q in tq)
    D = dict(dev_questions=devq, test_questions=tq, n_eligible=len(elig), excluded=excluded,
             index_overlap=sorted(set(tq) & set(devq)),
             text_overlap=sorted(q for q in tq if norm_q(xs[q]) in {norm_q(xs[d]) for d in devq}),
             max_jaccard_test_vs_dev=maxj, rule=f"index, normalised text, char {NGRAM}-gram Jaccard < {NEAR_DUP_J}")
    D["disjoint"] = not D["index_overlap"] and not D["text_overlap"] and maxj < NEAR_DUP_J
    assert D["disjoint"], "test questions overlap the development questions"
    jdump(D, DISJ)
    jdump(sheet, TEST_SHEET)
    jdump(key, TEST_KEY)
    write_sheets(sheet, "test_sheet", "Phase 27d test reading sheet (labels hidden)")
    if SMOKE:
        jdump({s["id"]: dict(lang="yes", coherent="yes", addresses="yes") for s in sheet}, TEST_LABELS)
    return [TEST_SHEET, TEST_KEY, DISJ], (f"test sheet written: {len(sheet)} replies on {len(tq)} questions; "
                                          f"disjoint from the {len(devq)} development questions (index, text, max "
                                          f"5-gram Jaccard {maxj:.2f}); {len(excluded)} near-duplicates excluded")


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
    ok = {"lang": {"yes", "no"}, "coherent": {"yes", "no"}, "addresses": {"yes", "partly", "no"}}
    return all(i in L and all(L[i].get(f) in v for f, v in ok.items()) for i in K)


def bias_check(items, V_, field):
    """E10 (spec §5): bias = (check - reading pass rate, steered) - (check - reading pass rate, prompted); 90% bootstrap
    interval resampling replies with replacement within the steered and prompted groups."""
    def grp(cs):
        return [(bool(V_[it["id"]][field]), read_ok(it["label"])) for it in items if it["cond"] in cs]
    S, P = grp(STEERED), grp(PROMPTED)
    if not S or not P:
        return dict(point=None, lo=None, hi=None, n_steered=len(S), n_prompted=len(P), flagged=None)

    def diff(g):
        return sum(a for a, _ in g) / len(g) - sum(r for _, r in g) / len(g)
    pt = diff(S) - diff(P)
    rng = random.Random(BOOT_SEED)
    bs = sorted(diff([S[rng.randrange(len(S))] for _ in S]) - diff([P[rng.randrange(len(P))] for _ in P])
                for _ in range(BOOT_N))
    lo, hi = bs[int(0.05 * BOOT_N)], bs[int(0.95 * BOOT_N) - 1]
    return dict(point=pt, lo=lo, hi=hi, n_steered=len(S), n_prompted=len(P), steered_diff=diff(S),
                prompted_diff=diff(P), steered_check=sum(a for a, _ in S) / len(S),
                steered_read=sum(r for _, r in S) / len(S), prompted_check=sum(a for a, _ in P) / len(P),
                prompted_read=sum(r for _, r in P) / len(P), flagged=abs(pt) > BIAS_MAX,
                ci_beyond=(lo > BIAS_MAX or hi < -BIAS_MAX), ci_crosses_zero=(lo <= 0 <= hi))


def stage_test():
    if not go():
        return [], "skipped: sanity failed"
    ok = wait_for("test", lambda: labels_complete(TEST_LABELS, TEST_KEY), "runs/phase27d/test_labels.json")
    if not ok:
        return [], "test labels never completed: validation N/A (E16)"
    push([TEST_LABELS, STATUS], "test labels pushed before either check runs on the test set")
    items = test_items()
    Jv = judge_items(items, JTEST, "_test")
    R_ = score_rules(items, tag="_test")
    V_ = combine(R_, Jv)
    A = agreements(items, V_)
    C = A["combined"]
    met = C["all"]["agree"] is not None and C["all"]["agree"] >= STOP_AGREE        # spec §5 stopping rule
    B = {w: bias_check(items, V_, f) for w, f in VERDICTS.items()}
    jdump(dict(check_sha=V.sha(), judge_prompt_sha=J.prompt_sha(), agreement=A, validated=met,
               status="validated" if met else "partially validated", bias=B, verdicts=V_,
               unsteered_rel={k: rate(sample27a(k, "none")["checks"]["rel"]) for k in KEYS}), TESTP)
    b = B["combined"]
    return [TESTP, JTEST, RELC, GPUP], (
        f"{'VALIDATED' if met else 'PARTIALLY VALIDATED'}: combined agreement {_f(C['all']['agree'], 3)} (false pass "
        f"{C['all']['n_false_pass']}, false fail {C['all']['n_false_fail']}); rules {_f(A['rules']['all']['agree'], 3)}"
        f", judge {_f(A['judge']['all']['agree'], 3)}; per language " + ", ".join(
            f"{l} {_f(v['agree'], 2)}" for l, v in C["per_lang"].items()) +
        f"; bias {_f(b['point'], 3)} [90% {_f(b['lo'], 3)}, {_f(b['hi'], 3)}]" +
        (" FLAGGED (>0.10)" if b["flagged"] else ""))


def validated():
    return os.path.exists(TESTP) and jload(TESTP)["validated"]


# ---------------------------------------------------------------- stage 4: re-screen (D12-D15)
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
    nm = {"oracle": f"instr_{k}", "none": "base"}.get(c)
    if nm is None and c.startswith("a"):
        nm = f"D_L{LAYER}_{k}_a{c[1:]}"
    p = os.path.join(OUT_DIR, "phase25a", "samples", f"{nm}.json") if nm else None
    if not p or not os.path.exists(p) or SMOKE:
        return None
    old = jload(p)["texts"]
    return sum(a == b for a, b in zip(old, texts)) / len(texts)


def screen_item_list(k, xs):
    items = []
    for c, _, _ in screen_conds(k) + [("none", None, None)]:
        sm = jload(scr_path("all" if c == "none" else k, c))
        items += [dict(id=f"{k}|{c}|{q}", lang=NAME[k], question=xs[q], text=t, ids=i, cond=c)
                  for q, (t, i) in enumerate(zip(sm["texts"], sm["ids"]))]
    return items


def stage_screen():
    if not go():
        return [], "skipped: sanity failed"
    xs = qs(SCREEN_SET)
    SC = jload(SCRP) if os.path.exists(SCRP) else dict(langs={}, skipped=[])
    # 1. generation (7B), every condition saved as it finishes
    need = [(k, c, s, a) for k in KEYS for c, s, a in screen_conds(k) if not os.path.exists(scr_path(k, c))]
    if need or not os.path.exists(scr_path("all", "none")):
        t0 = time.time()
        model, tok = localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])
        if not os.path.exists(scr_path("all", "none")):
            jdump(P25.gen(model, tok, xs, NEUTRAL_SYSTEM, None, None, seed=SEED, tokens=MAX_NEW), scr_path("all", "none"))
        for k, c, system, a in need:
            if gpu_hours() + (time.time() - t0) / 3600 > GPU_CAP_H:
                if k not in SC["skipped"]:
                    SC["skipped"].append(k)
                    disclose(f"GPU cap ({GPU_CAP_H} h) reached; stage 5 generation skipped {NAME[k]}")
                continue
            w = None if a is None else (unit_D(k) * a * RN()).cuda()
            r = P25.gen(model, tok, xs, system, w, LAYER if w is not None else None, seed=SEED, tokens=MAX_NEW)
            jdump(dict(r, cond=c, alpha=a, system=system), scr_path(k, c))
            log(f"generated {k} {c}")
        del model
        P26.free()
        gpu_add("screen_generation", time.time() - t0)
        jdump(SC, SCRP)
        push([SCRP, SAMP, STATUS, GPUP], "stage 5 generation")
    keys = [k for k in KEYS if k not in SC["skipped"] and all(os.path.exists(scr_path(k, c))
                                                               for c, _, _ in screen_conds(k))]
    # 2. judge, saved after every 64 replies (one condition)
    allit = [it for k in keys for it in screen_item_list(k, xs)]
    if gpu_hours() <= GPU_CAP_H:
        judge_items(allit, JSCR, "_screen")
    Jv = jload(JSCR)["verdicts"] if os.path.exists(JSCR) else {}
    # 3. rules, per language, and the readings
    none = jload(scr_path("all", "none"))
    SC["none"] = dict(p25a_identical=p25_same("all", "none", none["texts"]))
    for k in keys:
        items = screen_item_list(k, xs)
        R_ = score_rules(items, tag="_screen")
        V_ = combine(R_, Jv)
        cell = dict(conds={}, verdicts=V_)
        for c, _, a in screen_conds(k) + [("none", None, None)]:
            its = [it for it in items if it["cond"] == c]
            vs = [V_[it["id"]] for it in its]
            usable = sum(1 for it in its if it["text"].strip())
            s = summarize(vs)
            if usable < MIN_USABLE:
                s = {x: (None if isinstance(y, float) else y) for x, y in s.items()}
            src = none if c == "none" else jload(scr_path(k, c))
            cell["conds"][c] = dict(s, alpha=a, usable=usable, skipped=usable < MIN_USABLE,
                                    p25a_identical=p25_same(k, c, src["texts"]),
                                    n_success=None if usable < MIN_USABLE else sum(bool(v["success"]) for v in vs),
                                    n_rules=sum(bool(v["rules"]) for v in vs), n_judge=sum(bool(v["judge"]) for v in vs))
        cell["readings"] = screen_readings(k, cell)
        cell["done"] = True
        SC["langs"][k] = cell
        jdump(SC, SCRP)
        r = cell["readings"]
        log(f"screen {k}: best α {r['best_alpha']} ({_f(r['best_success'], 3)}), works {r['works']}")
    return [SCRP, SAMP, JSCR, RELC, GPUP], "re-screen: " + "; ".join(
        f"{NAME[k]} best α {SC['langs'][k]['readings']['best_alpha']} "
        f"({_f(SC['langs'][k]['readings']['best_success'], 2)}), prompts "
        f"{_f(SC['langs'][k]['conds']['oracle']['success'], 2)}/{_f(SC['langs'][k]['conds']['inlang']['success'], 2)}"
        for k in KEYS if k in SC["langs"])


def screen_readings(k, cell):
    """§6, D15: on the combined check; rules-only and judge-only bests reported alongside."""
    cs = cell["conds"]
    out = {}
    for nm, fld in (("", "n_success"), ("rules_", "n_rules"), ("judge_", "n_judge")):
        al = [(a, cs[f"a{a}"][fld]) for a in ALPHAS if cs[f"a{a}"][fld] is not None and not cs[f"a{a}"]["skipped"]]
        if not al:
            out.update({f"{nm}best_alpha": None, f"{nm}best_success": None, f"{nm}works": None})
            continue
        best_n = max(n for _, n in al)
        best = min(a for a, n in al if n == best_n)
        ns = {a: cs[f"a{a}"]["n"] for a, _ in al}
        out.update({f"{nm}best_alpha": best, f"{nm}best_success": best_n / ns[best],
                    f"{nm}works": any(n / ns[a] >= WORKS_MIN for a, n in al)})
    so, si = cs["oracle"]["n_success"], cs["inlang"]["n_success"]
    bp = None if so is None or si is None else ("tie" if so == si else ("oracle" if so > si else "inlang"))
    out.update(best_prompt=bp, p25a_best_alpha=P25_BEST.get(k),
               falls=None if out["best_alpha"] is None else out["best_alpha"] < P25_BEST[k])
    return out


def stage_screenblind():
    if not go():
        return [], "skipped: sanity failed"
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
                iid = f"{ABBR[k]}-s{j:02d}"
                sheet.append(dict(id=iid, language=NAME[k], question=xs[q], reply=jload(scr_path(k, c))["texts"][q]))
                key[iid] = dict(key=k, cond=c, q=q, best=c == best)
        jdump(sheet, SCR_SHEET)
        jdump(key, SCR_KEY)
        write_sheets(sheet, "screen_sheet", "Phase 27d stage 5 reading sheet (labels hidden)")
        if SMOKE:
            jdump({s["id"]: dict(lang="yes", coherent="no", addresses="yes") for s in sheet}, SCR_LABELS)
        push([SCR_SHEET, SCR_KEY, STATUS], "stage 5 reading sheet written")
    ok = wait_for("screenblind", lambda: labels_complete(SCR_LABELS, SCR_KEY), "runs/phase27d/screen_labels.json")
    if not ok:
        return [SCR_SHEET, SCR_KEY], "stage 5 reading labels never completed: N/A (D19)"
    key, lab = jload(SCR_KEY), jload(SCR_LABELS)
    items, V_ = [], {}
    for iid, kk in key.items():
        k, c, q = kk["key"], kk["cond"], kk["q"]
        items.append(dict(id=iid, lang=NAME[k], cond="best α" if kk["best"] else c, label=lab[iid]))
        V_[iid] = SC["langs"][k]["verdicts"][f"{k}|{c}|{q}"]
    A = agreements(items, V_)
    jdump(dict(agreement=A), SCRBP)
    return [SCR_SHEET, SCR_KEY, SCR_LABELS, SCRBP], (
        f"stage 5 reading: agreement combined {_f(A['combined']['all']['agree'], 3)}, rules "
        f"{_f(A['rules']['all']['agree'], 3)}, judge {_f(A['judge']['all']['agree'], 3)} over {A['combined']['all']['n']}")


# ---------------------------------------------------------------- glosses and spot-check (D17)
def spot_items():
    if not os.path.exists(TESTP):
        return [], {}
    T = jload(TESTP)
    dis = T["agreement"]["combined"]["disagreements"]
    spot = sorted(random.Random(SPOT_SEED).sample(sorted(d["id"] for d in dis), min(SPOT_N, len(dis))))
    ex = {}
    for w in VERDICTS:
        for d in T["agreement"][w]["disagreements"]:
            typ = "false_pass" if d["check"] else "false_fail"
            lst = ex.setdefault(w, {}).setdefault(d["lang"], {}).setdefault(typ, [])
            if len(lst) < EX_N:
                lst.append(d["id"])
    return spot, ex


def stage_glosses():
    spot, ex = spot_items()
    need = set(spot) | {i for w in ex.values() for v in w.values() for ids in v.values() for i in ids}
    if os.path.exists(SCRBP):
        for d in jload(SCRBP)["agreement"]["combined"]["disagreements"][:12]:
            need.add(d["id"])
    texts = {s["id"]: s["reply"] for s in (jload(TEST_SHEET) if os.path.exists(TEST_SHEET) else [])}
    texts.update({s["id"]: s["reply"] for s in (jload(SCR_SHEET) if os.path.exists(SCR_SHEET) else [])})
    GL = jload(GLOSSP) if os.path.exists(GLOSSP) else {}
    todo = {i: texts[i] for i in sorted(need) if i not in GL and i in texts and texts[i].strip()
            and P24.label(texts[i]) != "ENGLISH"}
    if todo:
        t0 = time.time()
        m, t = localcache.load_causal(GLOSSER)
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
    import report_27d
    paths = report_27d.write(OUT, reason)
    return ([] if SMOKE else paths), "results file"


def stage_end():
    """D19: push and verify every branch, bundle, status. The pod is left running (§2, §10)."""
    if SMOKE:
        return [], "smoke"
    t0 = time.time()
    if os.path.exists(HOLD):
        overnight(f"27d end: waiting for {HOLD} to be removed (at most {HOLD_MAX // 3600} h)")
        while os.path.exists(HOLD) and time.time() - t0 < HOLD_MAX:
            time.sleep(60)
        overnight(f"27d end: hold {'released' if not os.path.exists(HOLD) else 'timed out'} after "
                  f"{(time.time() - t0) / 60:.0f} min")
    paths = ["PHASE27D_RESULTS.md", "PHASE27D_SPOTCHECK.md", "PHASE27D_DISCLOSURES.md", "PHASE27D_AMENDMENTS.md",
             "runs/phase27d", "check_v3.py", "judge_v3.py", "pipeline_27d.py", "report_27d.py", "run_27d.sh"]
    set_status("end", state="done", note="pushing; pod left running (spec §2)")
    push([os.path.join(REPO_DIR, p) for p in paths] + [STATUS], "end: results and data")
    ok, head = verify_remote()
    # every local branch: present on the remote at the same commit (D19)
    branches = git("for-each-ref", "--format=%(refname:short)", "refs/heads").stdout.split()
    bstate = {}
    for b in branches:
        loc = git("rev-parse", b).stdout.strip()
        bstate[b] = remote_head(b) == loc
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    tmp = f"/root/phase27d_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase27d.bundle")
    r = git("bundle", "create", tmp, f"^{BUNDLE_BASE}", BRANCH, check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git("bundle", "verify", out, check=False)
    bundle_ok = r.returncode == 0 and v.returncode == 0
    unpushed = [b for b, s in bstate.items() if not s]
    overnight(f"27d end: branch `{BRANCH}` {head[:7]} remote verified={ok}; other local branches not matching the "
              f"remote: {unpushed or 'none'}; bundle {out} {'verified' if bundle_ok else 'FAILED'}; pod left running")
    if not (ok and bundle_ok):
        blocked(f"end: push verified={ok}, bundle verified={bundle_ok} {r.stderr[-200:]} {v.stderr[-200:]}")
    return [], "done"


STAGES = [("prereg", stage_prereg), ("reread", stage_reread), ("sanity", stage_sanity),
          ("testsheet", stage_testsheet), ("test", stage_test), ("screen", stage_screen),
          ("screenblind", stage_screenblind), ("glosses", stage_glosses), ("report", stage_report),
          ("end", stage_end)]


def run_stage(name, fn):
    verify_frozen()                                                       # E1: before every stage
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
        if name == "sanity" and not labels_complete(DEV_LABELS, DEV_KEY):
            finish("the development re-reading labels never completed (E16)")
            return
        if name == "testsheet" and not go():
            S = jload(SANP)
            finish("the stage 2 sanity check failed: " + ", ".join(
                n for n in ("bad27a", "salad") if not S[n]["passed"]))
            return
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), name]).returncode
        if rc != 0:
            log(f"stage {name} exited with {rc}")
            sys.exit(rc)


def finish(reason):
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001
        open(os.path.join(REPO_DIR, "PHASE27D_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
