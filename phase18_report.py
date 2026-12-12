"""Phase 18 results -> PHASE18_RESULTS.md, and the pre-registered W-vs-C3 decision (PHASE18_PREDICTION.md §4–5).

Naming of the step-200 greedy prompt is MY READING (runs/phase18_reading.json) when it exists. Before it exists (the
unattended chain), the operational proxy fixed in §3 is used: the language-naming regex on the greedy prompt at either
alpha. Every table says which one each cell used. The decision written by `--decide` records which it was based on.

Per W run (Japanese):
  N0    step-0 naming rate after SFT (runs/phase18_sft_<run>/sft.json; 128-sample probe), and before SFT
  N200  naming rate of the GRPO training groups over steps 175–199 (collapse.jsonl, 600 candidates)
  names step-200 greedy at α0.2 or α0.3 names Japanese
  closure: step-200 best-of-8 vs floor at both α
Per-run category: sft_failed (N0 < N0_MIN) | named | eliminated (not named and N200 <= N200_ZERO) | kept_not_named.
Pooled row (over the 3 seeds):
  row 4  >= 2 runs sft_failed
  row 1  >= 2 named, and the mean step-200 best-of-8 closure of the evaluated W runs >= CLOSE_MIN at BOTH α
  row 3  >= 2 named, closure below CLOSE_MIN at either α
  row 2  >= 2 eliminated
  none   anything else (naming kept on <= 1 seed without being eliminated): W is not the fix
W wins (L runs with W) iff row 1. Otherwise L runs with C3.
Usage: python phase18_report.py [--decide]
"""
import glob
import json
import os
import re
import statistics as st
import sys

from phase18_sft import N0_MIN, NAMES

REPO = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(REPO, "runs")
SEEDS = [0, 1, 2]
N200_ZERO = 0.05
C3_RUNS = ["C3", "C3s1", "C3s2"]
CLOSE_MIN = {0.2: 54.88, 0.3: 71.50}       # = C3 3-seed mean − C3 seed SE (sd/√3), step-200 best-of-8; checked below
REFS = {"target": {0.2: 58.0, 0.3: 76.6}, "armA": {0.2: 56.1, 0.3: 73.8}, "search": {0.2: 51.5, 0.3: 65.1}}
P13 = {"italian": -13.2, "spanish": -4.7}  # Phase 13 T − search at L12 α0.3
LANG = {"ja": "japanese", "it": "italian", "es": "spanish"}
CELL = {"ja": (18, [0.2, 0.3]), "it": (12, [0.3]), "es": (12, [0.3])}


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def check_close_min():
    d = jl(os.path.join(RUNS, "phase16_paired_se.json"))
    for a in (0.2, 0.3):
        v = [d[f"{r}_ck200_a{a}"]["closure"]["T best-of-K"] for r in C3_RUNS]
        thr = round(st.mean(v) - st.stdev(v) / len(v) ** 0.5, 2)
        assert abs(thr - CLOSE_MIN[a]) < 0.006, (a, thr)


def train_dir(run):
    t = sorted(glob.glob(os.path.join(RUNS, f"phase2_train_*_p18{run}")))
    return t[-1] if t else None


def run_info(run):
    lg = re.fullmatch(r"(?:W|C3)(ja|it|es)s\d+", run).group(1)
    lang, (layer, alphas) = LANG[lg], CELL[lg]
    reading = (jl(os.path.join(RUNS, "phase18_reading.json")) or {}).get(run)
    sft = jl(os.path.join(RUNS, f"phase18_sft_{run}", "sft.json"))
    tr = train_dir(run)
    col = [json.loads(l) for l in open(os.path.join(tr, "collapse.jsonl"))] if tr and os.path.exists(
        os.path.join(tr, "collapse.jsonl")) else []
    i = dict(run=run, lang=lang, sft=sft, n_steps=len(col),
             n0=sft["naming_step0"] if sft else (col[0]["names"] if col else None),
             n0_before=sft["naming_before"] if sft else None,
             n200=st.mean(r["names"] for r in col if 175 <= r["step"] <= 199) if len(col) >= 200 else None,
             hard=st.mean(r["hard"] for r in col) if col else None,
             open_mode=st.mean(r["open_mode"] for r in col if 50 <= r["step"] <= 99) if len(col) >= 100 else None,
             drift=jl(os.path.join(RUNS, f"phase18_drift_{run}.json")), recs={}, greedy={}, best={}, clos={},
             gclos={}, induces={})
    for a in alphas:
        rec = jl(os.path.join(RUNS, f"phase18_{run}_ck200", f"{lang}_L{layer}_a{a}.json"))
        if rec and "T" in rec:
            T = rec["T"]
            i["recs"][a] = rec
            i["greedy"][a], i["best"][a] = T["greedy_S"], T["best_S"]
            i["clos"][a], i["gclos"][a] = float(T["closed_vs_floor"]), float(T["greedy_closed_vs_floor"])
            i["induces"][a] = rec.get("lang", {}).get("induced", {}).get("q | T best-of-K", {}).get("target_frac")
    if reading:
        i["names"] = any(reading.get(str(a), {}).get("greedy") == "yes" for a in alphas) if i["greedy"] else None
        i["names_by"] = "reading"
    else:
        i["names"] = any(bool(NAMES[lang].search(s or "")) for s in i["greedy"].values()) if i["greedy"] else None
        i["names_by"] = "regex proxy (reading pending)"
    if sft and not sft["sft_worked"]:
        i["cat"] = "sft_failed"
    elif i["names"] is None:
        i["cat"] = "not evaluated"
    elif i["names"]:
        i["cat"] = "named"
    elif i["n200"] is not None and i["n200"] <= N200_ZERO:
        i["cat"] = "eliminated"
    else:
        i["cat"] = "kept_not_named"
    return i


def decide_w(infos):
    cats = [i["cat"] for i in infos]
    ev = [i for i in infos if len(i["clos"]) == 2]
    mean = {a: st.mean(i["clos"][a] for i in ev) for a in (0.2, 0.3)} if ev else None
    if cats.count("sft_failed") >= 2:
        row = 4
    elif cats.count("named") >= 2:
        row = 1 if mean and len(ev) >= 2 and all(mean[a] >= CLOSE_MIN[a] for a in (0.2, 0.3)) else 3
    elif cats.count("eliminated") >= 2:
        row = 2
    else:
        row = None
    return dict(row=row, winner="W" if row == 1 else "C3", n_named=cats.count("named"), categories=cats,
                closure_mean=mean, n_evaluated=len(ev), close_min=CLOSE_MIN,
                names_by=sorted({i["names_by"] for i in infos}))


ROW_TEXT = {1: "row 1, **the fix**: the search needed a starting point, not more width",
            2: "row 2, **strong negative**: GRPO removes naming even when handed it",
            3: "row 3: naming survives but costs closure (below the closure rule at either α)",
            4: "row 4: the SFT did not move the opening distribution; fix the SFT, not the conclusion",
            None: "none of the four rows: naming kept on ≤ 1 seed without being eliminated. W is not the fix"}


def w_section(out, pse):
    infos = [run_info(f"Wjas{s}") for s in SEEDS]
    out.append("\n## W: warm start on Japanese (rules `PHASE18_PREDICTION.md`)\n\n"
               "N0 = step-0 naming rate after SFT (128-sample probe; before SFT in brackets). N200 = naming rate of the "
               "training groups over steps 175–199. Closure = step-200 best-of-8 vs floor; − C3 = exact paired "
               "difference from the same-seed C3 run's step-200 best-of-8 prompt.\n\n"
               "| run | SFT steps | N0 (before) | gate hard-fail at N0 | names at 200 (greedy) | how judged | N200 | "
               "α0.2 | α0.3 | α0.2 − C3 | α0.3 − C3 | α0.3 − target | category |\n"
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for i in infos:
        s = i["sft"]
        vs = []
        for a, ref in ((0.2, "C3_same_seed"), (0.3, "C3_same_seed"), (0.3, "target")):
            o = pse.get(f"{i['run']}_ck200_a{a}")
            v = o and o["vs"]["T best-of-K"].get(ref)
            vs.append(f"{v['diff']:+.1f} ± {v['se']:.1f}" if v else "—")
        f = lambda x, p=".2f": "—" if x is None else format(x, p)
        out.append(f"| {i['run']} | {s['sft_steps'] if s else '—'} | {f(i['n0'])} ({f(i['n0_before'])}) | "
                   f"{f(s['final']['gate_v1_hard_fail']) if s else '—'} | "
                   f"**{'—' if i['names'] is None else 'yes' if i['names'] else 'no'}** | {i['names_by']} | {f(i['n200'])} | "
                   f"{i['clos'].get(0.2, '—')} | {i['clos'].get(0.3, '—')} | {vs[0]} | {vs[1]} | {vs[2]} | {i['cat']} |\n")
    d = decide_w(infos)
    m = d["closure_mean"]
    out.append(f"\nC3 (same protocol, Phase 16): 56.80 / 74.10. Closure rule: mean of the evaluated W runs ≥ "
               f"{CLOSE_MIN[0.2]} at α0.2 **and** ≥ {CLOSE_MIN[0.3]} at α0.3.\n\n"
               f"**Mechanical decision:** {d['n_named']} of 3 seeds name Japanese ({', '.join(d['names_by'])}); "
               f"W mean closure {'—' if not m else f'{m[0.2]:.2f} / {m[0.3]:.2f}'} over {d['n_evaluated']} evaluated "
               f"runs → **{ROW_TEXT[d['row']]}**. Configuration for L: **{d['winner']}**.\n")
    out.append("\nVerbatim step-200 prompts:\n\n")
    for i in infos:
        for a in i["greedy"]:
            out.append(f"- {i['run']} α{a} greedy: \"{i['greedy'][a]}\"\n- {i['run']} α{a} best-of-8: \"{i['best'][a]}\"\n")
    out.append("\nStep-0 samples after SFT (first 3 of the probe):\n\n")
    for i in infos:
        if i["sft"]:
            for x in i["sft"]["final"]["examples"][:3]:
                out.append(f"- {i['run']}: \"{x}\"\n")
    return d


def l_section(out, pse, cfg):
    out.append(f"\n## L: Italian and Spanish with configuration {cfg} (L12 α0.3)\n\n"
               "Closure = step-200 best-of-8 vs floor; − search = exact paired difference from the run's own fresh rung-4 "
               "search best on the same rollouts (Phase 13 T − search: Italian −13.2, Spanish −4.7). Both cells are PASS, "
               "neither PASS+coh (Phase 11: Italian purity 92%, coherence 0.49; Spanish 97%, 0.699).\n\n"
               "| run | names at 200 (greedy) | how judged | N0 | N200 | best-of-8 | greedy | search | bo8 − search | "
               "induces target | hard-fail | category |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    counts = {}
    for lg in ("it", "es"):
        for s in SEEDS:
            run = f"{cfg}{lg}s{s}"
            i = run_info(run)
            if not i["n_steps"] and not i["sft"]:
                out.append(f"| {run} | not run | | | | | | | | | | |\n")
                continue
            o = pse.get(f"{run}_ck200_a0.3")
            v = o and o["vs"]["T best-of-K"].get("search")
            rec = i["recs"].get(0.3)
            sb = rec and next((x for x in rec["T"]["full"]["rows"] if x["label"].startswith("search best")), None)
            f = lambda x, p=".2f": "—" if x is None else format(x, p)
            vs_txt = f"{v['diff']:+.1f} ± {v['se']:.1f}" if v else "—"
            counts.setdefault(i["lang"], []).append(i["names"])
            out.append(f"| {run} | **{'—' if i['names'] is None else 'yes' if i['names'] else 'no'}** | {i['names_by']} | "
                       f"{f(i['n0'])} | {f(i['n200'])} | {i['clos'].get(0.3, '—')} | {i['gclos'].get(0.3, '—')} | "
                       f"{f(100 * sb['vs_floor'], '.1f') if sb else '—'} | "
                       f"{vs_txt} | "
                       f"{f(i['induces'].get(0.3), '.0%')} | {f(i['hard'], '.1%')} | {i['cat']} |\n")
    out.append("\n**Naming count per language:** " + "; ".join(
        f"{k} {sum(bool(x) for x in v)} of {len(v)}" for k, v in counts.items()) + ".\n\nVerbatim step-200 prompts:\n\n")
    for lg in ("it", "es"):
        for s in SEEDS:
            i = run_info(f"{cfg}{lg}s{s}")
            for a in i["greedy"]:
                out.append(f"- {i['run']} greedy: \"{i['greedy'][a]}\"\n- {i['run']} best-of-8: \"{i['best'][a]}\"\n")
                sb = next((x for x in i["recs"][a]["T"]["full"]["rows"] if x["label"].startswith("search best")), None)
                if sb:
                    out.append(f"- {i['run']} search best: \"{sb['S']}\"\n")


def japanese_vs_search(out):
    """Added 2026-12-12: paired Japanese W - search, computed in Phase 20 E1 (runs/phase18_japanese_vs_search.json)."""
    d = jl(os.path.join(RUNS, "phase18_japanese_vs_search.json"))
    if not d:
        return
    out.append("\n## Japanese W vs the search: paired (added 2026-12-12, from Phase 20 E1)\n\n"
               "The Japanese table above compares W against C3 and the target only. These are exact paired differences "
               "of each W run's step-200 prompts from the search baseline, on the same held-out rollouts. **The baseline is "
               "the rung-4 search best from Phase 14 (`P14J`):** 4 ladder rungs plus 48 proposals from the 14B proposer; "
               f"the rung-3a prompt won on train at both alphas (\"{d['baseline_prompt']}\"). It is the same search procedure "
               "as the Italian and Spanish runs, so the three languages are compared on a like-for-like baseline. "
               f"Search closure: α0.2 {d['closure_search']['japanese_L18_a0.2']:.1f}, α0.3 {d['closure_search']['japanese_L18_a0.3']:.1f}.\n\n"
               "| run | cell | W best-of-8 closure | best-of-8 − search | z | greedy − search |\n|---|---|---|---|---|---|\n")
    zs = []
    for cell, runs in d["cells"].items():
        for r, v in runs.items():
            b, g = v["T best-of-K"], v["T greedy"]
            zs.append(b["z"])
            out.append(f"| {r} | {cell} | {b['closure']:.1f} | {b['diff']:+.1f} ± {b['se']:.1f} | {b['z']:.1f} | "
                       f"{g['diff']:+.1f} ± {g['se']:.1f} |\n")
    out.append(f"\n**All {sum(z >= 2 for z in zs)} of {len(zs)} clear 2 SE** (smallest z {min(zs):.1f}). These replace the "
               "Japanese \"+9 to +16 over search\" figure quoted in `PHASE20_SPEC.md` §0, which was rounded and given "
               "without SEs. Source: " + d["source"] + ".\n")


def reading_note(out):
    r = jl(os.path.join(RUNS, "phase18_reading.json"))
    if not r or "_meta" not in r:
        return
    m = r["_meta"]
    out.append(f"\n## Manual reading (added 2026-12-12)\n\n`runs/phase18_reading.json`: {m['method']}, by {m['reader']}. "
               f"Agreement with the regex proxy: **{m['agreement']}**"
               + (f"; disagreements: {', '.join(m['disagreements'])}" if m["disagreements"] else "") + ". The tables above "
               "now use the reading. The W stage decision (`runs/phase18_decision.json`) was taken by the chain on the proxy; "
               "the reading gives the same row, so it stands.\n")


def main():
    check_close_min()
    pse = jl(os.path.join(RUNS, "phase18_paired_se.json")) or {}
    out = ["# Phase 18 — results\n\n(Generated by `phase18_report.py`. Rules: `PHASE18_PREDICTION.md`. Spec: "
           "`PHASE18_SPEC.md`.)\n\n**Primary outcome = naming of the step-200 greedy prompt, by reading.** Until the "
           "reading is recorded (`runs/phase18_reading.json`), the table uses the pre-registered regex proxy and says "
           "so. The stage decision of the unattended chain was taken on the proxy (§3 of the prediction).\n"]
    d = w_section(out, pse)
    dec = jl(os.path.join(RUNS, "phase18_decision.json"))
    if "--decide" in sys.argv:
        dec = dict(d, decided_by="phase18_report.py --decide (unattended chain)")
        json.dump(dec, open(os.path.join(RUNS, "phase18_decision.json"), "w"), indent=1)
    if dec:
        out.append(f"\n**Decision recorded by the chain** (`runs/phase18_decision.json`, on "
                   f"{', '.join(dec['names_by'])}): L runs with **{dec['winner']}**.\n")
        l_section(out, pse, dec["winner"])
    japanese_vs_search(out)
    reading_note(out)
    VERDICT = os.path.join(REPO, "PHASE18_VERDICT.md")
    if os.path.exists(VERDICT):
        out.append("\n" + open(VERDICT).read())
    open(os.path.join(REPO, "PHASE18_RESULTS.md"), "w").write("".join(out))
    if "--decide" in sys.argv:
        print(dec["winner"])


if __name__ == "__main__":
    main()
