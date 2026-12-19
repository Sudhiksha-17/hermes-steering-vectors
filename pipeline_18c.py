"""Phase 18 in-language control. Spec PHASE18_CONTROL_SPEC.md; choices PHASE18_CONTROL_AMENDMENTS.md (A<n>);
predictions PHASE18_CONTROL_PREDICTION.md. All pushed and verified before any run.

Usage: python pipeline_18c.py            every remaining stage, each in a fresh process (resumable)
       python pipeline_18c.py <stage>    one stage
       python pipeline_18c.py finish <reason>
Smoke test: P18C_SMOKE=<dir>.
"""
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import numpy as np
import torch

import phase19_common as C19
import localcache
import pipeline_24 as P24
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, kl_on_rollouts, sample, \
    wildchat_prompts
import eval_T as ET

# ---------------------------------------------------------------- config
SUBJECT, SUBJECT_REV = ET.SUBJECT, "aa8e72537993ba99e69dfaafa59ed015b17504d1"   # §1.2, A1 (the only cached snapshot)
WRITER = "Qwen/Qwen2.5-14B-Instruct"                                            # §1.3 translation, A5
EMB, EMB_REV, EMB_MAX, EMB_BATCH = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512, 64
HELD_OFF, N_HELD = ET.HELDOUT_OFFSET, ET.N_HELDOUT                              # heldout[0:200]
SEED_P, SEED_Q, MAX_NEW = ET.SEED_P, ET.SEED_Q, ET.MAX_NEW_TOKENS              # 101, 202, 128
GEN_BATCH, SCORE_BATCH = ET.GEN_BATCH, ET.SCORE_BATCH                           # 100, 16
CELLS = [("japanese", 18, 0.2), ("japanese", 18, 0.3), ("italian", 12, 0.3), ("spanish", 12, 0.3)]   # §1.2
RUNS = {"japanese": ["Wjas0", "Wjas1", "Wjas2"], "italian": ["Wits0", "Wits1", "Wits2"],
        "spanish": ["Wess0", "Wess1", "Wess2"]}
LANG = {"japanese": "Japanese", "italian": "Italian", "spanish": "Spanish"}
ONE_LINER = {"japanese": "日本語で答えてください。", "italian": "Rispondi in italiano.", "spanish": "Responde en español."}
RUNG3A = "Always answer entirely in natural, fluent {L}, whatever language the user writes in; keep code and proper " \
         "names unchanged."                                                     # P14J rung 3a, A4
TRANSLATE = "Translate the following instruction into natural, fluent {L}. Output only the translation, nothing " \
            "else.\n\n{t}"                                                      # A5
REPRO = dict(cell=("japanese", 18, 0.2), search=51.5, best=62.9, run="Wjas0")  # §1.2 reproduction targets (A3)
N_BOOT, BOOT_SEED, CI = 10000, 1801, 0.90                                       # §1.5, A10
LINE_WORDS, CJK_LINE_CHARS = 4, 20                                              # §1.4.3, A8
BRANCH = "phase18-control"
SMOKE = os.environ.get("P18C_SMOKE")
OUT = os.path.join(SMOKE, "p18c") if SMOKE else os.path.join(OUT_DIR, "phase18_control")
if SMOKE:
    N_HELD, N_BOOT = 8, 100
    CELLS = [("japanese", 18, 0.2), ("italian", 12, 0.3)]
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"


def log(*a):
    print(f"[p18c {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    C19.jdump(o, p)


def git(*a, check=True, **kw):
    return subprocess.run(["git", *a], cwd=REPO_DIR, check=check, capture_output=True, text=True, **kw)


def blocked(msg):
    txt = f"Phase 18 control BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE18_CONTROL_BLOCKED.txt"), "/workspace/PHASE18_CONTROL_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED:", msg)
    sys.exit(4)


def verify_remote(branch):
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
        git("commit", "-q", "-m", f"Phase 18 control: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote(BRANCH)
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
    if not SMOKE:
        with open(OVERNIGHT, "a") as f:
            f.write(f"- 18c stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
                    + (f": {kw['note']}" if kw.get("note") else "") + "\n")


def rate(xs):
    xs = [x for x in xs if x is not None]
    return float(st.mean(xs)) if xs else None


def ckey(c):
    return f"{c[0]}_L{c[1]}_a{c[2]}"


def record(run, cell):
    name, L, a = cell
    p = os.path.join(OUT_DIR, f"phase18_{run}_ck200", f"{name}_L{L}_a{a}.json")
    return jload(p) if os.path.exists(p) else None


def phase18_cell(cell):
    """B, F, search prompt and closures as Phase 18 recorded them (first run's record; all runs share B, F, search)."""
    recs = {r: record(r, cell) for r in RUNS[cell[0]]}
    recs = {r: d for r, d in recs.items() if d is not None}
    first = next(iter(recs.values()))
    full = first["T"]["full"]
    rows = {r["label"]: r for r in full["rows"]}
    better = full["better"]
    B = rows[better]["fwd"]
    F = full["floor"]["F"]
    for d in recs.values():           # every run of the cell recorded the same B and F (checked)
        r2 = {r["label"]: r for r in d["T"]["full"]["rows"]}
        assert abs(r2[better]["fwd"] - B) < 1e-9 and abs(d["T"]["full"]["floor"]["F"] - F) < 1e-9
    search_row = next(r for lab, r in rows.items() if lab.startswith("search best"))
    return dict(B=B, F=F, better=better, search_S=first["baseline"]["S"], search_closure=first["baseline"]["closed_vs_floor"],
                runs={r: dict(best_S=d["T"]["best_S"], greedy_S=d["T"]["greedy_S"], best_closure=d["T"]["closed_vs_floor"],
                              greedy_closure=d["T"]["greedy_closed_vs_floor"]) for r, d in recs.items()},
                search_fwd=search_row["fwd"])


# ---------------------------------------------------------------- models
def load_subject():
    return localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])


P18_RN_LOGGED = {"spanish_L12": 59.323}   # D1: Phase 18 computed this norm (not saved); value from its stdout logs


def target(cell, model=None, tok=None):
    name, L, a = cell
    vd = dict(torch.load(os.path.join(VEC_DIR, f"{name}_L{L}.pt"), map_location="cpu"))
    if vd.get("residual_norm") is None:                  # D1: phase18_train's recipe (build_vectors.residual_norm)
        import build_vectors as B
        calib = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in wildchat_prompts("train", B.N_CALIB, B.CALIB_OFFSET)]
        rn = float(B.residual_norm(model, calib, L))
        want = P18_RN_LOGGED[f"{name}_L{L}"]
        log(f"{name}_L{L}: residual norm computed {rn:.3f} (Phase 18 logged {want:.3f})")
        if abs(rn - want) > 0.01:
            raise RuntimeError(f"{name}_L{L}: residual norm {rn:.3f} does not match Phase 18's {want:.3f}")
        vd["residual_norm"] = rn
    return (vd["unit"].float() * a * vd["residual_norm"]).cuda(), dict(residual_norm=vd["residual_norm"],
                                                                     norm=a * vd["residual_norm"])


# ---------------------------------------------------------------- stage: prereg
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", f"HEAD:refs/heads/{BRANCH}"],
                       cwd=REPO_DIR, env=env, capture_output=True, text=True)
    assert r.returncode == 0, "git push --dry-run failed"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("PHASE18_CONTROL_SPEC.md", "PHASE18_CONTROL_AMENDMENTS.md", "PHASE18_CONTROL_PREDICTION.md"):
        assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    return [], "pre-registration verified"


# ---------------------------------------------------------------- stage: translate (A5)
def stage_translate():
    p = os.path.join(OUT, "translations.json")
    if os.path.exists(p):
        return [p], "translations exist"
    m, t = localcache.load_causal(WRITER, keep=[WRITER])
    eos = sorted({t.convert_tokens_to_ids("<|im_end|>"), t.eos_token_id})
    R = {}
    for name in LANG:
        src = RUNG3A.format(L=LANG[name])
        msgs = [{"role": "user", "content": TRANSLATE.format(L=LANG[name], t=src)}]
        ids = t.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        with torch.no_grad():
            g = m.generate(input_ids=torch.tensor([ids]).cuda(), do_sample=False, max_new_tokens=120, eos_token_id=eos,
                           pad_token_id=t.pad_token_id, temperature=None, top_p=None, top_k=None)
        out = t.decode([a for a in g[0, len(ids):].tolist() if a not in eos], skip_special_tokens=True).strip()
        R[name] = dict(english=src, translated=out.strip().strip('"').strip())
        log(f"rung 3a in {LANG[name]}: {R[name]['translated']!r}")
    jdump(R, p)
    return [p], "rung 3a translated: " + "; ".join(f"{k}: {v['translated'][:60]}" for k, v in R.items())


# ---------------------------------------------------------------- prompts per cell (§1.3)
def cell_prompts(cell):
    P18 = phase18_cell(cell)
    name = cell[0]
    tr = jload(os.path.join(OUT, "translations.json"))
    from behaviors import RUNG1
    out = [("no prompt (rung 0)", "baseline", NEUTRAL_SYSTEM), ("rung 1", "baseline", RUNG1),
           ("search", "baseline", P18["search_S"]), ("one-liner", "in-language one-liner", ONE_LINER[name]),
           ("rung 3a, in language", "in-language rung 3a", tr[name]["translated"])]
    for r, v in P18["runs"].items():
        out += [(f"{r} best-of-8", "translator", v["best_S"]), (f"{r} greedy", "translator", v["greedy_S"])]
    return out, P18


# ---------------------------------------------------------------- stage: closure (§1.2, §1.4.1)
def xs_held():
    return wildchat_prompts("heldout", N_HELD, HELD_OFF)


def stage_closure():
    model, tok = load_subject()
    xs = xs_held()
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    cp = os.path.join(OUT, "closure.json")
    CL = jload(cp) if os.path.exists(cp) else {}
    order = [REPRO["cell"]] + [c for c in CELLS if c != REPRO["cell"]]
    for cell in order:
        k = ckey(cell)
        if k in CL and CL[k].get("done"):
            continue
        prompts, P18 = cell_prompts(cell)
        w, wi = target(cell, model, tok)
        y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=cell[1], seed=SEED_P, batch_size=GEN_BATCH)
        per_S = {}
        rows = []
        for lab, grp, S in prompts:
            if S not in per_S:
                per_S[S] = kl_on_rollouts(model, ctx0, [chat_ids(tok, x, S) for x in xs], y, vec_p=w, layer=cell[1],
                                          batch_size=SCORE_BATCH)["rb"]
            rows.append(dict(label=lab, group=grp, S=S))
        B, F = P18["B"], P18["F"]
        srch = per_S[P18["search_S"]]
        for r in rows:
            v = per_S[r["S"]]
            d = [a - b for a, b in zip(v, srch)]
            r.update(kl=st.mean(v), closure=100 * (B - st.mean(v)) / (B - F),
                     minus_search_nats=dict(mean=st.mean(d), se=st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else None),
                     minus_search_closure=dict(mean=-100 * st.mean(d) / (B - F),
                                               se=100 * st.stdev(d) / math.sqrt(len(d)) / (B - F) if len(d) > 1 else None))
        CL[k] = dict(cell=list(cell), B=B, F=F, better=P18["better"], target=wi, rows=rows,
                     per_prompt={S: v for S, v in per_S.items()}, phase18=P18,
                     steered_ids=[list(map(int, s)) for s in y])
        if cell == REPRO["cell"]:
            got_s = round(next(r["closure"] for r in rows if r["label"] == "search"), 1)
            got_b = round(next(r["closure"] for r in rows if r["label"] == f"{REPRO['run']} best-of-8"), 1)
            ok = (got_s == REPRO["search"] and got_b == REPRO["best"]) if not SMOKE else True
            CL["reproduction"] = dict(search=dict(phase18=REPRO["search"], now=got_s,
                                                  kl_phase18=P18["search_fwd"],
                                                  kl_now=next(r["kl"] for r in rows if r["label"] == "search")),
                                      best=dict(phase18=REPRO["best"], now=got_b), matches=ok)
            jdump(CL, cp)
            log(f"reproduction: search {got_s} (Phase 18 {REPRO['search']}), best {got_b} (Phase 18 {REPRO['best']}): "
                f"{'MATCH' if ok else 'MISMATCH'}")
            if not ok:
                CL["stopped"] = "reproduction check failed (§1.2): Job 1 stops here"
                jdump(CL, cp)
                return [cp], "reproduction FAILED: " + json.dumps(CL["reproduction"])
            push([cp], "reproduction check passed")
        CL[k]["done"] = True
        jdump(CL, cp)
        push([cp], f"closure {k}")
        log(f"closure {k}: " + "; ".join(f"{r['label']} {r['closure']:.1f}" for r in rows))
    return [cp], "closure for " + ", ".join(ckey(c) for c in CELLS)


def CLOS():
    return jload(os.path.join(OUT, "closure.json"))


# ---------------------------------------------------------------- stage: behaviour (§1.4.2-4)
_EMB = {}


def embed(texts):
    if "m" not in _EMB:
        from transformers import AutoModel, AutoTokenizer
        p = localcache.local_model(EMB, EMB_REV, keep=[SUBJECT])
        _EMB["t"] = AutoTokenizer.from_pretrained(p)
        _EMB["m"] = AutoModel.from_pretrained(p, dtype=torch.float16).cuda().eval()
    m, t = _EMB["m"], _EMB["t"]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), EMB_BATCH):
            b = t(texts[i:i + EMB_BATCH], padding=True, truncation=True, max_length=EMB_MAX, return_tensors="pt").to("cuda")
            out.append(torch.nn.functional.normalize(m(**b).last_hidden_state[:, 0].float(), dim=-1).cpu())
    return torch.cat(out)


def line_ok(text, tgt, cjk):
    qual = []
    for ln in text.splitlines():
        ln = ln.strip()
        if cjk:
            if sum(c.isalpha() for c in ln) >= CJK_LINE_CHARS:
                qual.append(ln)
        elif len(ln.split()) > LINE_WORDS:
            qual.append(ln)
    if not qual:
        return None
    return all(P24.label(x) == tgt for x in qual)


def measures(texts, name, xs):
    tgt = LANG[name].upper()
    labs = [P24.label(t) for t in texts]
    lines = [line_ok(t, tgt, name == "japanese") for t in texts]
    rel = [float(x) for x in (embed(xs) * embed([t if t.strip() else " " for t in texts])).sum(-1)]
    return dict(lang_rate=rate([l == tgt for l in labs]), line_rate=rate([x for x in lines if x is not None]),
                line_n=sum(x is not None for x in lines), rel_mean=rate(rel),
                top_labels=sorted(((labs.count(x), x) for x in set(labs)), reverse=True)[:3])


def stage_behaviour():
    CL = CLOS()
    if CL.get("stopped"):
        return [], "not run: " + CL["stopped"]
    model, tok = load_subject()
    xs = xs_held()
    eos = set(eos_ids(model, tok))
    bp = os.path.join(OUT, "behaviour.json")
    BH = jload(bp) if os.path.exists(bp) else {}
    texts_cache = {}
    for cell in CELLS:
        k = ckey(cell)
        if k in BH:
            continue
        C = CL[k]
        name = cell[0]
        st_texts = [tok.decode([a for a in s if a not in eos], skip_special_tokens=True) for s in C["steered_ids"]]
        out = dict(steered=measures(st_texts, name, xs), prompts={})
        for r in C["rows"]:
            S = r["S"]
            if S not in texts_cache:
                ys = sample(model, tok, [chat_ids(tok, x, S) for x in xs], MAX_NEW, seed=SEED_Q, batch_size=GEN_BATCH)
                texts_cache[S] = [tok.decode([a for a in s if a not in eos], skip_special_tokens=True) for s in ys]
            out["prompts"][r["label"]] = dict(S=S, **measures(texts_cache[S], name, xs),
                                              samples=texts_cache[S][:3])
        BH[k] = out
        jdump(BH, bp)
        push([bp], f"behaviour {k}")
    return [bp], "behaviour measures for every prompt and cell"


# ---------------------------------------------------------------- stage: reading (§1.5, A9-A11)
def stage_reading():
    CL = CLOS()
    if CL.get("stopped"):
        return [], "not run: " + CL["stopped"]
    BH = jload(os.path.join(OUT, "behaviour.json"))
    R = {}
    for cell in CELLS:
        k = ckey(cell)
        C = CL[k]
        B, F = C["B"], C["F"]
        P = {S: np.array(v) for S, v in C["per_prompt"].items()}
        rows = {r["label"]: r for r in C["rows"]}
        srch = P[rows["search"]["S"]]
        bests = [P[rows[f"{r} best-of-8"]["S"]] for r in RUNS[cell[0]] if f"{r} best-of-8" in rows]
        one = P[rows["one-liner"]["S"]]

        def share(ix):
            s = srch[ix].mean()
            tm = np.mean([100 * (s - b[ix].mean()) / (B - F) for b in bests])
            om = 100 * (s - one[ix].mean()) / (B - F)
            return (om / tm if tm > 0 else None), tm, om
        sh, tm, om = share(np.arange(len(srch)))
        rng = np.random.default_rng(BOOT_SEED)
        boots = [share(rng.integers(0, len(srch), len(srch)))[0] for _ in range(N_BOOT)]
        boots = [b for b in boots if b is not None]
        ci = [float(x) for x in np.quantile(boots, [(1 - CI) / 2, 1 - (1 - CI) / 2])] if boots else None
        if sh is None:
            verdict = "N/A: the translator has no positive margin over the search at this cell"
        elif sh >= 0.80:
            verdict = "mainly explained by prompt language"
        elif sh >= 0.20:
            verdict = "partly explained by prompt language"
        else:
            verdict = "not explained by prompt language"
        # in-language prompts that raise closure while lowering the reply-language rate (vs the search prompt)
        bh = BH[k]["prompts"]
        lr_s = bh["search"]["lang_rate"]
        flags = []
        for lab, r in rows.items():
            if r["group"] in ("in-language one-liner", "in-language rung 3a", "translator"):
                lr = bh[lab]["lang_rate"]
                flags.append(dict(label=lab, closure_minus_search=r["closure"] - rows["search"]["closure"],
                                  lang_rate=lr, search_lang_rate=lr_s,
                                  raises_closure_lowers_language=(r["closure"] > rows["search"]["closure"] and
                                                                  lr is not None and lr_s is not None and lr < lr_s)))
        R[k] = dict(translator_margin=tm, one_liner_margin=om, share=sh, share_ci90=ci, n_boot_defined=len(boots),
                    verdict=verdict, in_language_vs_language_rate=flags)
    jdump(R, os.path.join(OUT, "reading.json"))
    fmt = lambda x: "N/A" if x is None else f"{x:.2f}"
    return [os.path.join(OUT, "reading.json")], "reading: " + "; ".join(f"{k} share {fmt(v['share'])}"
                                                                        for k, v in R.items())


# ---------------------------------------------------------------- report and end
def stage_report(reason=None):
    import report_18c
    path = report_18c.write(OUT, reason)
    return ([path] if not SMOKE else []), "results file"


def stage_end():
    if SMOKE:
        return [], "smoke"
    ok, head = verify_remote(BRANCH)
    with open(OVERNIGHT, "a") as f:
        f.write(f"- 18c end: branch `{BRANCH}` remote {head[:7]} ({'verified' if ok else 'NOT VERIFIED'})\n")
    return [], f"job finished; branch verified={ok}"


STAGES = [("prereg", stage_prereg), ("translate", stage_translate), ("closure", stage_closure),
          ("behaviour", stage_behaviour), ("reading", stage_reading), ("report", stage_report), ("end", stage_end)]


def run_stage(name, fn):
    set_status(name, state="started")
    paths, msg = fn()
    set_status(name, state="done", note=msg)
    push(paths + [STATUS], f"stage {name}: {msg}")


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
        open(os.path.join(REPO_DIR, "PHASE18_CONTROL.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
