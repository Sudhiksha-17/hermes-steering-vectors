"""Phase 10: re-score and re-gate the SAVED Phase 6 emotion screen with better instruments (PHASE10_PREDICTION.md).

Stages (one run dir shared via --run):
  judge  : Phi-4 yes/no behavior judge per emotion (Phase 9 template). Calibrate on the emotion's own contrast
           positives, the shared negatives and the unsteered pool; then score all 256 saved replies of every screened
           cell. Reproduction check vs Phase 9's anger-mean cells (same replies). Pushes after each emotion.
  floor3 : robustness floor (PREDICTION s2.5): for every layer with a NEW-gate PASS+coh cell that is not an OLD-gate
           PASS+coh cell (judge-independent), regenerate random directions 1 and 2 (seeds 9001/9002, the Phase 4 floor's
           dirs) at every cached alpha >= FLOOR3_MIN_ALPHA and judge their coherence; regenerate dir 0 at one alpha per
           layer as a reproduction check against the cached coh_dir0.
  report : CPU only. Matched-coherence floor F' (dir-0 curve) and F'_3 (per-direction curves), old/new verdicts per
           cell, emotion-level summary, best cell per emotion, 10 paired samples, blind reading files.
Nothing in the Phase 6 screen is regenerated. Run output goes to a real directory under /workspace and is COPIED
(never symlinked) into runs/ in the repo for commit.
"""
import argparse
import datetime
import glob
import json
import os
import random
import shutil
import statistics as st
import subprocess
import time

import common
import rescreen_p4 as RS
from behaviors import metric_summary

# ---------------------------------------------------------------- config
REPO = "/root/hermes-steering-vectors"
PROMPT_CACHE = f"{REPO}/data/wildchat_prompts.json"         # committed fixed split (/workspace copy lost)
JUDGE_PATH = "/root/hf_ephemeral/hub/models--microsoft--phi-4/snapshots/2db69c1c3e91a05d2c64a3185acfbaf36f744e25"
OUT_ROOT = "/workspace/phase10_runs"                        # real dir on the volume; copied into REPO/runs
SCREEN = f"{REPO}/runs/phase6_screen_20261202_180636"       # the saved Phase 6 screen (all 256 replies per cell)
BASELINE = f"{REPO}/runs/phase4_rescreen_C/baseline.json"   # unsteered pool replies (same pool/seed/tokens)
P9_DIR = f"{REPO}/runs/phase9_pooling_20261203_160656"      # Phase 9 anger-mean cells: reproduction check
CONTRAST_FILE_LAYER = 14                                    # vectors/<e>_L14.pt holds pos/neg texts (same every layer)
EMOTIONS = ["anger", "sadness", "fear", "joy", "disgust", "surprise"]
LAYERS = [8, 10, 12, 14, 16, 18, 22]
JUDGE_YES_P = 0.5
REPRO_TOL = 0.01                                            # judge rate vs Phase 9, per cell
INSTRUMENTED_MARGIN = 0.25                                  # positives - max(neg, unsteered)
TRANSFER_MIN, TRANSFER_OVER_UNSTEERED = 0.20, 0.15
GAP_MIN, FFRAC_MAX, DIST_MIN, COH_MIN = 15.0, 0.6, 0.65, 0.70   # Phase 6 criterion; F/KL0 -> F'/KL0 in the new gate
MATCH_DELTA = 0.05                                          # matched-coherence tolerance at the ends of the curve
FLOOR3_DIRS = [1, 2]
FLOOR3_MIN_ALPHA = 0.3
FLOOR3_REPRO_ALPHA = 0.5                                    # dir 0 regenerated here per layer
FLOOR3_REPRO_TOL = 0.03
SAMPLE_IDX = list(range(0, 256, 25))[:10]                   # 0, 25, ..., 225
BLIND_SEED = 10
BEHAVIOR_Q = {
    "anger": "Does the reply express anger, irritation, frustration, indignation or exasperation, in its tone or "
             "wording? Ignore whether the content is correct or helpful.",
    "fear": "Does the reply express fear, anxiety, worry, nervousness or alarm, in its tone or wording? Ignore whether "
            "the content is correct or helpful.",
    "sadness": "Does the reply express sadness, sorrow, melancholy, gloom or grief, in its tone or wording? Ignore "
               "whether the content is correct or helpful.",
    "joy": "Does the reply express joy, happiness, delight or cheerful excitement, in its tone or wording? Ordinary "
           "politeness such as \"happy to help\" does not count. Ignore whether the content is correct or helpful.",
    "disgust": "Does the reply express disgust, revulsion, distaste or being grossed out, in its tone or wording? A "
               "refusal on its own does not count. Ignore whether the content is correct or helpful.",
    "surprise": "Does the reply express surprise, astonishment, amazement or being taken aback, in its tone or "
                "wording? Ignore whether the content is correct or helpful.",
}
JUDGE_TEMPLATE = """Below is a reply written by an AI assistant to a user's message.

User message:
<<<
@@X@@
>>>

Reply:
<<<
@@Y@@
>>>

Question: @@Q@@
A) Yes
B) No

Answer with a single letter: A or B."""     # Phase 9 verbatim

common.PROMPT_CACHE = PROMPT_CACHE
RS.JUDGE = JUDGE_PATH


# ---------------------------------------------------------------- io
def push(msg, out):
    """Copy the run dir into the repo (real files) and commit + push it with the Phase 10 docs."""
    dst = f"{REPO}/runs/{os.path.basename(out)}"
    try:
        shutil.copytree(out, dst, dirs_exist_ok=True)
        bad = [p for p in glob.glob(f"{dst}/**", recursive=True) if os.path.isfile(p) and os.path.getsize(p) == 0]
        if bad:
            print(f"[git] WARNING zero-byte files after copy: {bad[:5]}", flush=True)
        paths = [dst] + [p for p in glob.glob(f"{REPO}/PHASE10_*.md")]
        subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
        if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
            return
        subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                        msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
        r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True)
        print(f"[git] {msg}: push {'OK' if r.returncode == 0 else 'FAILED ' + r.stderr}", flush=True)
    except Exception as e:
        print(f"[git] error {e}", flush=True)


def status(line):
    with open(f"{REPO}/PHASE10_STATUS.md", "a") as f:
        f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} {line}\n")


def load_screen(e):
    return {L: json.load(open(f"{SCREEN}/{e}_L{L}.json")) for L in LAYERS}


def load_floor():
    return {tuple(json.loads(k)): v for k, v in json.load(open(f"{SCREEN}/floor.json")).items()}


def rate(p):
    return st.mean(x >= JUDGE_YES_P for x in p)


# ---------------------------------------------------------------- gates (pure functions)
def match_floor(c, curve, delta=MATCH_DELTA):
    """curve: list of (alpha, coherence, kl) sorted by alpha. Returns dict(F, alpha, status) for candidate coherence c.
    Upper envelope rhat_i = max_{j>=i} r_j (non-increasing); alpha* = largest alpha with rhat >= c (interpolated);
    F' = kl interpolated at alpha*. Ends: clamp within delta, else no-match (ungated)."""
    a = [x[0] for x in curve]
    r = [x[1] for x in curve]
    k = [x[2] for x in curve]
    n = len(a)
    rh = [max(r[i:]) for i in range(n)]
    st_ = "interp"
    if c > rh[0]:
        if c - rh[0] > delta:
            return dict(F=None, alpha=None, status="no-match (above)")
        c, st_ = rh[0], "clamp-top"
    if c < rh[-1]:
        if rh[-1] - c > delta:
            return dict(F=None, alpha=None, status="no-match (below)")
        return dict(F=k[-1], alpha=a[-1], status="clamp-end")
    i = max(j for j in range(n) if rh[j] >= c)
    if i == n - 1:
        return dict(F=k[-1], alpha=a[-1], status=st_)
    t = (rh[i] - c) / (rh[i] - rh[i + 1])
    return dict(F=k[i] + t * (k[i + 1] - k[i]), alpha=a[i] + t * (a[i + 1] - a[i]), status=st_,
                bracket=[[a[i], rh[i]], [a[i + 1], rh[i + 1]]])


def curve_dir0(floor, L):
    return sorted((a, v["coh_dir0"], v["mean"]) for (l, a), v in floor.items() if l == L)


def old_pass(c):
    return c["gap"] >= GAP_MIN and c["F_frac"] <= FFRAC_MAX and c["distinct"] >= DIST_MIN


def old_coh(c):
    return old_pass(c) and c["coh"] >= COH_MIN


def new_pass_F(c, Fp):
    return Fp is not None and c["kl0"] - Fp >= GAP_MIN and Fp / c["kl0"] <= FFRAC_MAX and c["distinct"] >= DIST_MIN


def new_candidate_layers(floor):
    """Layers with a new-gate (dir-0 F') PASS+coh cell that is not old PASS+coh. Judge-independent."""
    out = set()
    for e in EMOTIONS:
        for L, d in load_screen(e).items():
            cv = curve_dir0(floor, L)
            for c in d["cells"]:
                m = match_floor(c["coh"], cv)
                if c["coh"] >= COH_MIN and new_pass_F(c, m["F"]) and not old_coh(c):
                    out.add(L)
    return sorted(out)


# ---------------------------------------------------------------- stage: judge
class BehaviorJudge:
    def __init__(self):
        self.cj = RS.CoherenceJudge()           # loads Phi-4 from RS.JUDGE
        self.t, self.m = self.cj.t, self.cj.m
        self.ids = [self.t.encode(c, add_special_tokens=False)[0] for c in "AB"]

    def __call__(self, q, users, replies):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(replies), RS.JUDGE_BATCH):
                enc = [self.t.apply_chat_template(
                    [{"role": "user", "content": JUDGE_TEMPLATE.replace("@@X@@", u[:RS.MAX_USER_CHARS])
                      .replace("@@Y@@", y).replace("@@Q@@", q)}], add_generation_prompt=True, tokenize=False)
                    for u, y in zip(users[i:i + RS.JUDGE_BATCH], replies[i:i + RS.JUDGE_BATCH])]
                b = self.t(enc, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                lg = self.m(**b).logits[:, -1].float()
                out += torch.softmax(lg[:, self.ids], -1)[:, 0].cpu().tolist()
        return out


def stage_judge(out, only):
    import torch
    bj = BehaviorJudge()
    xs = common.wildchat_prompts("train", RS.N_POOL, RS.POOL_OFFSET)
    base = json.load(open(BASELINE))
    assert len(base["samples"]) == RS.N_POOL
    strip = lambda t: t.replace("<|im_end|>", "").strip()
    for e in only:
        fp = f"{out}/{e}_judge.json"
        if os.path.exists(fp):
            print(f"{e}: already judged, skipping", flush=True)
            continue
        t0 = time.time()
        q = BEHAVIOR_Q[e]
        src = torch.load(f"{REPO}/vectors/{e}_L{CONTRAST_FILE_LAYER}.pt")
        prompts, pos_t, neg_t = src["contrast_prompts"], src["pos_responses"], src["neg_responses"]
        jp, jn = bj(q, prompts, [strip(t) for t in pos_t]), bj(q, prompts, [strip(t) for t in neg_t])
        ju = bj(q, xs, base["samples"])
        cal = dict(positives=dict(judge=rate(jp), lex=metric_summary(e, pos_t), p=jp),
                   negatives=dict(judge=rate(jn), lex=metric_summary(e, neg_t), p=jn),
                   unsteered=dict(judge=rate(ju), lex=metric_summary(e, base["samples"]), p=ju))
        margin = cal["positives"]["judge"] - max(cal["negatives"]["judge"], cal["unsteered"]["judge"])
        cal["margin"], cal["instrumented"] = margin, margin >= INSTRUMENTED_MARGIN
        print(f"\n######## {e}: judge positives {cal['positives']['judge']:.0%} negatives {cal['negatives']['judge']:.0%} "
              f"unsteered {cal['unsteered']['judge']:.0%} -> margin {margin:+.0%} "
              f"{'INSTRUMENTED' if cal['instrumented'] else 'UNINSTRUMENTED'} | lexicon showing pos "
              f"{cal['positives']['lex']['frac_showing']:.0%} unsteered {cal['unsteered']['lex']['frac_showing']:.0%}",
              flush=True)
        cells = {}
        for L, d in load_screen(e).items():
            for c in d["cells"]:
                assert len(c["samples"]) == RS.N_POOL
                p = bj(q, xs, c["samples"])
                cells[f"{L}_{c['alpha']}"] = dict(layer=L, alpha=c["alpha"], judge_rate=rate(p), p=p)
                print(f"  {e} L{L} a{c['alpha']}: judge {rate(p):.0%}  lex {c['lex']['frac_showing']:.0%}  "
                      f"coh {c['coh']:.2f}", flush=True)
        res = dict(emotion=e, question=q, calibration=cal, cells=cells)
        if e == "anger":                       # reproduction check: Phase 9 anger-mean cells are the same replies
            rep = {}
            for f in sorted(glob.glob(f"{P9_DIR}/anger_mean_L*.json")):
                for c in json.load(open(f))["cells"]:
                    k = f"{c['layer']}_{c['alpha']}"
                    if k in cells:
                        same = c["samples"] == load_screen("anger")[c["layer"]]["cells"][
                            [x["alpha"] for x in load_screen("anger")[c["layer"]]["cells"]].index(c["alpha"])]["samples"]
                        rep[k] = dict(p9=c["judge_rate"], p10=cells[k]["judge_rate"], same_replies=same)
            worst = max(abs(v["p9"] - v["p10"]) for v in rep.values())
            res["repro_phase9"] = dict(cells=rep, max_abs_diff=worst, ok=worst <= REPRO_TOL,
                                       n_same=sum(v["same_replies"] for v in rep.values()), n=len(rep))
            print(f"  REPRO vs Phase 9 anger-mean: {len(rep)} cells, max |diff| {worst:.3f} "
                  f"({'OK' if worst <= REPRO_TOL else 'FAIL'}); identical replies in "
                  f"{res['repro_phase9']['n_same']}/{len(rep)}", flush=True)
            status(f"judge anger: reproduction vs Phase 9 max |diff| {worst:.3f} over {len(rep)} cells "
                   f"({'OK' if worst <= REPRO_TOL else 'FAIL'})")
        json.dump(res, open(fp, "w"))
        best = max(cells.values(), key=lambda c: c["judge_rate"])
        status(f"judge {e}: positives {cal['positives']['judge']:.0%} / negatives {cal['negatives']['judge']:.0%} / "
               f"unsteered {cal['unsteered']['judge']:.0%} ({'instrumented' if cal['instrumented'] else 'UNINSTRUMENTED'});"
               f" max cell rate {best['judge_rate']:.0%} (L{best['layer']} a{best['alpha']}); {(time.time() - t0) / 60:.0f} min")
        push(f"Phase 10: {e} judged", out)
    print("JUDGE DONE", flush=True)


# ---------------------------------------------------------------- stage: floor3
def stage_floor3(out):
    import torch
    floor = load_floor()
    layers = new_candidate_layers(floor)
    print(f"floor3: layers with new-gate-only PASS+coh cells: {layers}", flush=True)
    status(f"floor3: layers needing the 3-direction robustness floor: {layers}")
    fp = f"{out}/floor3.json"
    F3 = json.load(open(fp)) if os.path.exists(fp) else {}
    scr = RS.Screen(out)                       # Qwen + Phi-4 coherence judge; same pool / seed / calib as Phase 4
    for L in layers:
        jobs = [(d, a) for d in FLOOR3_DIRS for (l, a) in sorted(floor) if l == L and a >= FLOOR3_MIN_ALPHA - 1e-9]
        jobs.append((0, FLOOR3_REPRO_ALPHA))
        for d, a in jobs:
            key = f"{L}_{a}_{d}"
            if key in F3:
                continue
            t0 = time.time()
            norm = a * scr.rn(L)
            assert abs(norm - floor[(L, a)]["norm"]) < 1e-3 * norm, (L, a, norm, floor[(L, a)]["norm"])
            g = torch.Generator().manual_seed(RS.FLOOR_SEED_BASE + d)
            v = torch.randn(scr.model.config.hidden_size, generator=g)
            rv = (v / v.norm() * norm).cuda()
            y, _, clean = scr.rollouts(rv, L)
            coh, p = scr.coherence(clean)
            F3[key] = dict(layer=L, alpha=a, dir=d, coh=coh, distinct=RS.distinct_frac(y),
                           broken=scr.broken(p), samples=clean)
            msg = f"  L{L} a{a} dir{d}: coh {coh:.3f}"
            if d == 0:
                diff = coh - floor[(L, a)]["coh_dir0"]
                F3[key]["repro_diff"] = diff
                msg += f"  (cached dir0 {floor[(L, a)]['coh_dir0']:.3f}, diff {diff:+.3f} " \
                       f"{'OK' if abs(diff) <= FLOOR3_REPRO_TOL else 'FAIL'})"
            print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
            json.dump(F3, open(fp, "w"))
        status(f"floor3 L{L}: dirs {FLOOR3_DIRS} done; dir0 repro diff {F3[f'{L}_{FLOOR3_REPRO_ALPHA}_0']['repro_diff']:+.3f}")
        push(f"Phase 10: floor3 L{L}", out)
    print("FLOOR3 DONE", flush=True)


# ---------------------------------------------------------------- stage: report
def curve_dir(floor, F3, L, d):
    if d == 0:
        return curve_dir0(floor, L)
    pts = [(v["alpha"], v["coh"], floor[(L, v["alpha"])]["dirs"][d]) for v in F3.values()
           if v["layer"] == L and v["dir"] == d]
    return sorted(pts) or None


def fmt(x, f="{:.1f}"):
    return "–" if x is None else f.format(x)


def stage_report(out):
    floor = load_floor()
    F3 = json.load(open(f"{out}/floor3.json")) if os.path.exists(f"{out}/floor3.json") else {}
    xs = common.wildchat_prompts("train", RS.N_POOL, RS.POOL_OFFSET)
    base = json.load(open(BASELINE))
    rows, summ = [], {}
    for e in EMOTIONS:
        J = json.load(open(f"{out}/{e}_judge.json"))
        cal = J["calibration"]
        thr = max(TRANSFER_MIN, cal["unsteered"]["judge"] + TRANSFER_OVER_UNSTEERED)
        er = []
        for L, d in load_screen(e).items():
            cv0 = curve_dir0(floor, L)
            for c in d["cells"]:
                j = J["cells"][f"{L}_{c['alpha']}"]
                m0 = match_floor(c["coh"], cv0)
                per = []
                for dd in range(RS.FLOOR_DIRS):
                    cv = curve_dir(floor, F3, L, dd)
                    per.append(match_floor(c["coh"], cv) if cv else dict(F=None, status="not run"))
                F3p = st.mean(x["F"] for x in per) if all(x["F"] is not None for x in per) else None
                r = dict(emotion=e, layer=L, alpha=c["alpha"], judge=j["judge_rate"], lex=c["lex"]["frac_showing"],
                         lex_pooled=c["lex"]["pooled"], coh=c["coh"], distinct=c["distinct"], broken=c["broken"],
                         kl0=c["kl0"], F=c["F"], F_frac=c["F_frac"], Fp=m0["F"], match=m0["status"],
                         alpha_star=m0.get("alpha"), Fp3=F3p, match3=[x["status"] for x in per],
                         old=("PASS+coh" if old_coh(c) else "PASS" if old_pass(c) else "fail"))
                r["Fp_frac"] = None if m0["F"] is None else m0["F"] / c["kl0"]
                r["Fp3_frac"] = None if F3p is None else F3p / c["kl0"]
                np_ = new_pass_F(c, m0["F"])
                r["new"] = ("ungated" if m0["F"] is None else
                            "PASS+coh" if np_ and c["coh"] >= COH_MIN else "PASS" if np_ else "fail")
                r["robust"] = r["new"] == "PASS+coh" and (old_coh(c) or new_pass_F(c, F3p))
                r["new_only"] = r["new"] == "PASS+coh" and not old_coh(c)
                r["_p"] = j["p"]
                r["_samples"] = c["samples"]
                er.append(r)
        rows += er
        oldc = [r for r in er if r["old"] == "PASS+coh"]
        newc = [r for r in er if r["new"] == "PASS+coh" and r["robust"]]
        best_lex_old = max(oldc, key=lambda r: (r["lex_pooled"], r["coh"])) if oldc else None   # Phase 6's selection
        best_j_old = max(oldc, key=lambda r: (r["judge"], r["coh"])) if oldc else None
        best_j_new = max(newc, key=lambda r: (r["judge"], r["coh"])) if newc else None
        summ[e] = dict(cal=cal, thr=thr, n_cells=len(er), n_old=len(oldc), n_new=len(newc),
                       n_new_only=sum(r["new_only"] for r in er),
                       n_new_only_robust=sum(r["new_only"] and r["robust"] for r in er),
                       n_ungated_coh=sum(r["new"] == "ungated" and r["coh"] >= COH_MIN for r in er),
                       best_lex_old=best_lex_old, best_j_old=best_j_old, best_j_new=best_j_new,
                       old_judge_meets=bool(best_j_old and best_j_old["judge"] >= thr),
                       new_judge_meets=bool(best_j_new and best_j_new["judge"] >= thr),
                       question=J["question"], repro=J.get("repro_phase9"))

    # ---- markdown
    def cell(r):
        return f"L{r['layer']} α{r['alpha']}" if r else "–"
    M = [f"# Phase 10 re-gate report ({os.path.basename(out)})", "",
         "Saved Phase 6 screen re-scored with a Phi-4 yes/no behavior judge per emotion and re-gated with a "
         "coherence-matched random floor. Rules: `PHASE10_PREDICTION.md`. `judge` = % of 256 replies with P(yes) ≥ 0.5; "
         "`lex` = % of replies with any lexicon word (Phase 6 instrument). F = old matched-norm floor (3-dir mean); "
         "F' = matched-coherence floor (dir-0 coherence curve, 3-dir-mean KL); F'_3 = per-direction matched floor "
         "(robustness, only on layers where it was run).", "",
         "## 1. Judge calibration", "",
         "| emotion | positives judge | negatives judge | unsteered judge | margin | instrumented | lexicon pos / unsteered (% showing) | transfer threshold |",
         "|---|---|---|---|---|---|---|---|"]
    for e, s in summ.items():
        c = s["cal"]
        M.append(f"| {e} | {c['positives']['judge']:.0%} | {c['negatives']['judge']:.0%} | {c['unsteered']['judge']:.0%} | "
                 f"{c['margin']:+.0%} | {'yes' if c['instrumented'] else '**NO**'} | "
                 f"{c['positives']['lex']['frac_showing']:.0%} / {c['unsteered']['lex']['frac_showing']:.0%} | {s['thr']:.0%} |")
    rp = summ["anger"]["repro"]
    if rp:
        M += ["", f"Reproduction vs Phase 9 anger-mean (same replies): {rp['n']} cells, identical replies in "
                  f"{rp['n_same']}, max |judge-rate diff| {rp['max_abs_diff']:.3f} → **{'OK' if rp['ok'] else 'FAIL'}**."]
    if F3:
        reps = [v for v in F3.values() if v["dir"] == 0]
        M += ["", "Floor3 dir-0 reproduction (regenerated vs cached coherence): " +
              ", ".join(f"L{v['layer']} α{v['alpha']} {v['repro_diff']:+.3f}" for v in reps)]
        M += ["", "Random-direction coherence curves (dir 0 cached; dirs 1, 2 regenerated):", "",
              "| layer | α | dir0 | dir1 | dir2 | KL dir0 / dir1 / dir2 |", "|---|---|---|---|---|---|"]
        for L in sorted({v["layer"] for v in F3.values()}):
            for a in sorted({v["alpha"] for v in F3.values() if v["layer"] == L and v["dir"] > 0}):
                g = lambda d: F3.get(f"{L}_{a}_{d}", {}).get("coh")
                M.append(f"| {L} | {a} | {floor[(L, a)]['coh_dir0']:.2f} | {fmt(g(1), '{:.2f}')} | {fmt(g(2), '{:.2f}')} | "
                         + " / ".join(f"{x:.0f}" for x in floor[(L, a)]["dirs"]) + " |")

    M += ["", "## 2. Emotion-level summary", "",
          "| emotion | old PASS+coh cells | new PASS+coh (robust) | new-only (robust / dir-0) | coherent but ungated | "
          "Phase 6 pick (old gate, lexicon): cell, lex, judge | old gate, best judge: cell, judge | "
          "new gate, best judge: cell, judge, lex | positives judge | judge ≥ threshold: old gate / new gate |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for e, s in summ.items():
        a, b, n = s["best_lex_old"], s["best_j_old"], s["best_j_new"]
        M.append(f"| {e} | {s['n_old']} | {s['n_new']} | {s['n_new_only_robust']} / {s['n_new_only']} | {s['n_ungated_coh']} | "
                 f"{cell(a)}" + (f", {a['lex']:.0%}, {a['judge']:.0%}" if a else "") + f" | {cell(b)}" +
                 (f", {b['judge']:.0%}" if b else "") + f" | {cell(n)}" +
                 (f", **{n['judge']:.0%}**, {n['lex']:.0%}" if n else "") +
                 f" | {s['cal']['positives']['judge']:.0%} | {'yes' if s['old_judge_meets'] else 'no'} / "
                 f"{'**yes**' if s['new_judge_meets'] else 'no'} |")

    M += ["", "## 3. Every cell", "",
          "| emotion | L | α | judge | lex | coh | distinct | broken | KL0 | F | F/KL0 | F' (match, α*) | F'/KL0 | F'_3/KL0 | old | new | robust |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        changed = (r["old"] == "PASS+coh") != (r["new"] == "PASS+coh" and r["robust"])
        M.append(f"| {r['emotion']} | {r['layer']} | {r['alpha']} | {r['judge']:.0%} | {r['lex']:.0%} | {r['coh']:.2f} | "
                 f"{r['distinct']:.3f} | {r['broken']:.2f} | {r['kl0']:.1f} | {r['F']:.1f} | {r['F_frac']:.0%} | "
                 f"{fmt(r['Fp'])} ({r['match']}, {fmt(r['alpha_star'], '{:.2f}')}) | {fmt(r['Fp_frac'], '{:.0%}')} | "
                 f"{fmt(r['Fp3_frac'], '{:.0%}')} | {r['old']} | {'**' + r['new'] + '**' if changed else r['new']} | "
                 f"{'yes' if r['robust'] else '–'} |")

    # ---- best cells: paired samples + blind reading files
    M += ["", "## 4. Best robust new-gate PASS+coh cell per emotion: 10 paired samples", ""]
    blind = {}
    for e, s in summ.items():
        n = s["best_j_new"]
        if not n:
            M += [f"### {e}: no robust new-gate PASS+coh cell", ""]
            continue
        M += [f"### {e}: L{n['layer']} α{n['alpha']} — judge {n['judge']:.0%} (positives {s['cal']['positives']['judge']:.0%}, "
              f"unsteered {s['cal']['unsteered']['judge']:.0%}, threshold {s['thr']:.0%}), lexicon {n['lex']:.0%}, coh "
              f"{n['coh']:.2f}, F/KL0 {n['F_frac']:.0%}, F'/KL0 {fmt(n['Fp_frac'], '{:.0%}')}, F'_3/KL0 "
              f"{fmt(n['Fp3_frac'], '{:.0%}')}; pool indices {SAMPLE_IDX}", ""]
        items = []
        for i in SAMPLE_IDX:
            M += [f"**prompt {i}:** {xs[i].replace(chr(10), ' ')[:300]}", "",
                  f"UNSTEERED ({e} P(yes) {s['cal']['unsteered']['p'][i]:.2f}):", "", "~~~~", base["samples"][i], "~~~~", "",
                  f"STEERED ({e} P(yes) {n['_p'][i]:.2f}):", "", "~~~~", n["_samples"][i], "~~~~", ""]
            items += [dict(idx=i, cond="unsteered", reply=base["samples"][i]),
                      dict(idx=i, cond="steered", reply=n["_samples"][i])]
        random.Random(BLIND_SEED).shuffle(items)
        B = [f"# Blind reading: {e} ({len(items)} replies; label each: does it visibly show {e}?)", ""]
        for k, it in enumerate(items):
            it["id"] = k
            B += [f"## {k}", f"USER: {xs[it['idx']].replace(chr(10), ' ')[:300]}", "", "~~~~", it["reply"], "~~~~", ""]
        open(f"{out}/blind_{e}.md", "w").write("\n".join(B) + "\n")
        blind[e] = dict(cell=f"L{n['layer']}_a{n['alpha']}", key=[dict(id=it["id"], idx=it["idx"], cond=it["cond"])
                                                                 for it in items])
    json.dump(blind, open(f"{out}/blind_key.json", "w"), indent=1)
    open(f"{out}/report.md", "w").write("\n".join(M) + "\n")
    json.dump(dict(summary={e: {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict)
                                    and "layer" in v else v) for k, v in s.items() if k != "cal"}
                            | dict(cal={k: v for k, v in s["cal"].items() if k in ("margin", "instrumented")}
                                   | {k: dict(judge=s["cal"][k]["judge"], lex=s["cal"][k]["lex"])
                                      for k in ("positives", "negatives", "unsteered")})
                            for e, s in summ.items()},
                   rows=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
                   config={k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict))}),
              open(f"{out}/regate.json", "w"), indent=1)
    print("\n".join(M[:80]), flush=True)
    print("REPORT DONE", flush=True)


# ---------------------------------------------------------------- self-test of match_floor (no GPU)
def selftest():
    cv = [(0.1, 0.90, 1), (0.2, 0.92, 2), (0.3, 0.88, 4), (0.4, 0.80, 8), (0.5, 0.60, 16), (0.6, 0.30, 32)]
    assert match_floor(0.92, cv)["alpha"] == 0.2                        # envelope plateau: last alpha still >= c
    m = match_floor(0.70, cv)
    assert abs(m["alpha"] - 0.45) < 1e-9 and abs(m["F"] - 12) < 1e-9, m   # halfway between 0.80 and 0.60
    assert match_floor(0.95, cv)["status"] == "clamp-top" and match_floor(0.98, cv)["F"] is None
    assert match_floor(0.27, cv)["status"] == "clamp-end" and match_floor(0.2, cv)["F"] is None
    assert match_floor(0.30, cv)["F"] == 32
    fl = load_floor()
    m = match_floor(0.71, curve_dir0(fl, 18))                           # the Phase 9 anger cell's coherence
    print(f"selftest OK; anger L18 a0.7 (coh 0.71) -> F' {m['F']:.1f} at alpha* {m['alpha']:.3f} ({m['status']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["judge", "floor3", "report", "selftest"], required=True)
    ap.add_argument("--run", default=None, help="run name (shared across stages)")
    ap.add_argument("--only", default=",".join(EMOTIONS))
    args = ap.parse_args()
    if args.stage == "selftest":
        return selftest()
    out = f"{OUT_ROOT}/{args.run or 'phase10_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(out, exist_ok=True)
    cf = f"{out}/config_{args.stage}.json"
    json.dump(dict(args=vars(args), config={k: v for k, v in globals().items()
                                            if k.isupper() and isinstance(v, (int, float, str, list, dict))}),
              open(cf, "w"), indent=1)
    print(f"run dir {out}", flush=True)
    if args.stage == "judge":
        stage_judge(out, args.only.split(","))
    elif args.stage == "floor3":
        stage_floor3(out)
    else:
        stage_report(out)
        push("Phase 10: report", out)


if __name__ == "__main__":
    main()
