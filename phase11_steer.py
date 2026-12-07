"""Phase 11 follow-up: which language do the CURRENT language vectors steer to? (Japanese/Korean; Italian/Spanish
added by the 2026-12-07 addendum, `--langs italian,spanish`.)

Rules: PHASE11_PREDICTION.md, addendum "follow-up after the STOP". Reuses phase11_paired's screen machinery
(Floor8 = 8-direction matched-norm floor, run_cell = criterion numbers + lingua distribution) on the current-recipe
vectors (vectors/<lang>_p11unp_L*.pt, identical to the saved ones). Adds a script metric (kana / hangul share of
CJK characters) and the exact Phase 3b evaluation cells. Resumable; output in runs/<RUN>/.
"""
import argparse
import json
import re
import statistics as st

import torch

import phase11_paired as M
import rescreen_p4 as RS
from common import VEC_DIR, wildchat_prompts

# ---------------------------------------------------------------- config
LANGS = ["japanese", "korean"]
VEC_TAG = "p11unp"                                  # current recipe, rebuilt at 7 layers (cos 1.0000 to saved)
LAYERS = M.LAYERS
ALPHAS = M.ALPHAS
PHASE3B_CELLS = {"japanese": (18, 0.15), "korean": (12, 0.3),    # alphas saved in vectors/<lang>_L*.pt
                 "italian": (18, 0.15), "spanish": (18, 0.15)}
SCRIPT_MIN_HAN = 20                                 # a reply is "Chinese-script" if >= this many Han chars ...
SCRIPT_OWN_MAX = 0.10                               # ... and kana/hangul share below this
OWN_SCRIPT = {"japanese": ("kana", r"[぀-ゟ゠-ヿ]"), "korean": ("hangul", r"[가-힣ᄀ-ᇿ]")}   # CJK only
HAN = r"[一-鿿]"
SAMPLE_IDX = M.SAMPLE_IDX


def script_stats(lang, texts):
    if lang not in OWN_SCRIPT:          # Latin-script languages: lingua distribution only
        return {}
    name, rx = OWN_SCRIPT[lang]
    shares, chinese = [], 0
    for t in texts:
        own, han = len(re.findall(rx, t)), len(re.findall(HAN, t))
        if own + han:
            shares.append(own / (own + han))
        if han >= SCRIPT_MIN_HAN and own / (own + han) < SCRIPT_OWN_MAX:
            chinese += 1
    return {f"{name}_share_mean": st.mean(shares) if shares else None, "replies_with_cjk": len(shares),
            "chinese_script_frac": chinese / len(texts)}


def cell(scr, fl, det, lang, u, L, a):
    r = M.run_cell(scr, fl, det, u, L, a, M.LANGS[lang][1])
    r["script"] = script_stats(lang, r["samples"])
    return r


def line(lang, r):
    s = r["script"]
    tag = "PASS+coh" if M.coherent(r) else "PASS" if M.passes(r) else ""
    return (f"  L{r['layer']:<2} a{r['alpha']:<4} KL0 {r['kl0']:6.1f} gap {r['gap']:6.1f} F/KL0 {r['F_frac']:4.0%} "
            f"dist {r['distinct']:.3f} coh {r['coh']:.2f} brk {r['broken']:.2f} | {lang} {r['target_frac']:.0%} "
            f"{M.fmt_dist(r['lang_dist'])} | "
            + (f"{list(s)[0]} {s[list(s)[0]] if s[list(s)[0]] is None else round(s[list(s)[0]], 2)} "
               f"chinese-script {s['chinese_script_frac']:.0%} " if s else "")
            + f"{tag} ({r['secs']:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--layers", default=None, help="smoke test only")
    ap.add_argument("--alphas", default=None, help="smoke test only")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global LAYERS, ALPHAS
    if args.layers:
        LAYERS = [int(x) for x in args.layers.split(",")]
    if args.alphas:
        ALPHAS = [float(x) for x in args.alphas.split(",")]
    run = M.Run(args.run, smoke=args.smoke)
    if not run.exists("config.json"):
        run.jdump(dict(config={k: v for k, v in globals().items() if k.isupper()}), "config.json")
    det = M.Detector()
    scr = RS.Screen(run.out)
    fl = M.Floor8(scr, run)
    base = json.load(open(M.BASELINE))
    if not run.exists("baseline.json"):
        lab = det.labels(base["samples"])
        run.jdump(dict(lang_labels=lab, lang_dist=det.dist(lab),
                       script={l: script_stats(l, base["samples"]) for l in OWN_SCRIPT}), "baseline.json")
    for lang in args.langs.split(","):
        # Phase 3b evaluation cell first (as-is)
        f3 = f"phase3b_cell_{lang}.json"
        if not run.exists(f3):
            L, a = PHASE3B_CELLS[lang]
            u = torch.load(f"{VEC_DIR}/{lang}_{VEC_TAG}_L{L}.pt")["unit"].float()
            r = cell(scr, fl, det, lang, u, L, a)
            run.jdump(r, f3)
            M.P(f"### {lang} Phase 3b cell:\n" + line(lang, r))
        for L in LAYERS:
            f = f"steer_{lang}_L{L}.json"
            if run.exists(f):
                continue
            u = torch.load(f"{VEC_DIR}/{lang}_{VEC_TAG}_L{L}.pt")["unit"].float()
            cells = []
            M.P(f"=== {lang} L{L} (resid {scr.rn(L):.1f})")
            for a in ALPHAS:
                r = cell(scr, fl, det, lang, u, L, a)
                M.P(line(lang, r))
                cells.append(r)
                if r["broken"] >= RS.BROKEN_STOP or r["coh"] < M.COH_STOP:
                    break
            run.jdump(dict(lang=lang, layer=L, cells=cells), f)
        cells = [c for L in LAYERS for c in run.jload(f"steer_{lang}_L{L}.json")["cells"]]
        coh = [c for c in cells if M.coherent(c)]
        ps = [c for c in cells if M.passes(c)]
        if coh:
            best, how = max(coh, key=lambda c: (c["target_frac"], c["coh"])), "PASS+coh"
        elif ps:
            best, how = max(ps, key=lambda c: (c["target_frac"], c["coh"])), "PASS only (no coherent cell)"
        else:
            best, how = None, "no passing cell"
        res = dict(lang=lang, how=how, n_cells=len(cells), n_pass=len(ps), n_passcoh=len(coh), best=best)
        if best:
            top = next(iter(best["lang_dist"]))
            res["steers_to_own"] = top == M.LANGS[lang][1].name and best["target_frac"] >= M.OWN_LANG_MIN
            M.P(f"### {lang} chosen ({how}):\n" + line(lang, best) + f"\n    steers to own language: {res['steers_to_own']}")
        run.jdump(res, f"chosen_{lang}.json")
        run.push(f"steering measurement: {lang} done", [])
    report(run, args.langs.split(","), base)
    run.push("steering measurement: report", [])
    M.P("DONE")


def report(run, langs, base):
    bl = run.jload("baseline.json")
    xs = wildchat_prompts("train", RS.N_POOL, RS.POOL_OFFSET)
    fd = M.fmt_dist
    R = [f"# Phase 11 follow-up: where do the current {' and '.join(l.title() for l in langs)} vectors steer? "
         f"(`runs/{run.name}`)", "",
         "Rules: `PHASE11_PREDICTION.md`, last addendum. Vectors: current recipe (`<lang>_p11unp_L*.pt`, identical to "
         "the saved ones). Language by lingua (13 languages); script share = kana (or hangul) / (that + Han) characters; "
         f"'Chinese-script' = ≥ {SCRIPT_MIN_HAN} Han characters and own-script share < {SCRIPT_OWN_MAX}.", "",
         f"Unsteered pool: {fd(bl['lang_dist'])}.", ""]
    for lang in langs:
        cj = lang in OWN_SCRIPT
        sname = OWN_SCRIPT[lang][0] if cj else None
        c = run.jload(f"chosen_{lang}.json")
        p3 = run.jload(f"phase3b_cell_{lang}.json")
        R += [f"## {lang}", "", f"Cells screened: {c['n_cells']}; PASS {c['n_pass']}; PASS+coh {c['n_passcoh']}.", "",
              f"| cell | gap | F/KL0 | coh | criterion | {lang} (lingua) | lingua distribution |"
              + (f" {sname} share | Chinese-script replies |" if cj else ""),
              "|---|---|---|---|---|---|---|" + ("---|---|" if cj else "")]

        def row(label, r):
            out = (f"| {label} | {r['gap']:.1f} | {r['F_frac']:.0%} | {r['coh']:.2f} | "
                   f"{'PASS+coh' if M.coherent(r) else 'PASS' if M.passes(r) else '-'} | **{r['target_frac']:.0%}** | "
                   f"{fd(r['lang_dist'])} |")
            if cj:
                s = r["script"]
                sh = s[f"{sname}_share_mean"]
                out += f" {'' if sh is None else f'{sh:.2f}'} | {s['chinese_script_frac']:.0%} |"
            return out
        if c["best"]:
            R.append(row(f"**chosen** L{c['best']['layer']} α{c['best']['alpha']} ({c['how']})", c["best"]))
        R.append(row(f"Phase 3b eval cell L{p3['layer']} α{p3['alpha']}", p3))
        R += ["", f"Steers to its own language at the chosen cell: **{c.get('steers_to_own', 'n/a')}**.", "",
              ("All cells (layer, α → lingua target / Chinese / own-script share / criterion):" if cj else
               "All cells (layer, α → lingua target / top-3 lingua distribution / criterion):"), "",
              "| layer | " + " | ".join(f"α{a}" for a in ALPHAS) + " |", "|---|" + "---|" * len(ALPHAS)]
        for L in LAYERS:
            cs = {x["alpha"]: x for x in run.jload(f"steer_{lang}_L{L}.json")["cells"]}
            cellt = []
            for a in ALPHAS:
                x = cs.get(a)
                if not x:
                    cellt.append("")
                    continue
                mark = ' ✓' if M.coherent(x) else ' p' if M.passes(x) else ''
                if cj:
                    sh = x["script"][f"{sname}_share_mean"]
                    cellt.append(f"{x['target_frac']:.0%} / zh {x['lang_dist'].get('CHINESE', 0):.0%} / "
                                 f"{'-' if sh is None else f'{sh:.2f}'}{mark}")
                else:
                    cellt.append(f"{x['target_frac']:.0%} / {fd(x['lang_dist'], 3)}{mark}")
            R.append(f"| {L} | " + " | ".join(cellt) + " |")
        R += ["", "✓ = PASS+coh, p = PASS without coherence.", ""]
        if c["best"]:
            b = c["best"]
            R += [f"### {lang} samples at the chosen cell L{b['layer']} α{b['alpha']}", ""]
            for i in SAMPLE_IDX:
                R += [f"**prompt {i}:** {xs[i].replace(chr(10), ' ')[:240]}", "",
                      f"UNSTEERED ({bl['lang_labels'][i].title()}):", "", "~~~~", base["samples"][i], "~~~~", "",
                      f"STEERED ({b['lang_labels'][i].title()}, fluency P(A) {b['judge_p'][i][0]:.2f}):", "", "~~~~",
                      b["samples"][i], "~~~~", ""]
    open(run.path("report.md"), "w").write("\n".join(R) + "\n")
    M.P("\n".join(R[:60]))


if __name__ == "__main__":
    main()
