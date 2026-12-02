"""Render the data sections of PHASE5_PRECHECK.md from a precheck_p5.py run dir (tables + verbatim samples), so no
number or sample in the doc is hand-copied. Usage: python precheck_p5_report.py <run_dir> <template.md> <out.md>
The template contains the placeholders {{TABLE_CHOSEN}}, {{TABLE_ALL}}, {{TABLE_METRIC}}, {{SAMPLES}}."""
import json
import re
import sys

CHOSEN = [("emoji", 8, 0.7), ("casual", 22, 0.3), ("gloomy", 22, 0.35), ("archaic", 22, 0.5), ("concise", 22, 0.35)]
NAMES = ["emoji", "casual", "gloomy", "archaic", "concise"]
SHOW_SEED = "202"


def fence(text):
    n = max([3] + [len(m) + 1 for m in re.findall(r"~{3,}", text)])
    return "~" * n


def both(cell, f, fmt):
    return " / ".join(fmt.format(f(cell["runs"][s])) for s in ("101", "202"))


def main(d, tpl, out):
    cells = {(c["name"], c["layer"], c["alpha"]): c for n in NAMES for c in json.load(open(f"{d}/{n}.json"))}
    meta, base = json.load(open(f"{d}/meta.json")), json.load(open(f"{d}/baseline.json"))
    flag = lambda r: "".join(k if v else "·" for k, v in r["ok"].items())

    def row(key, full):
        c = cells[key]
        n = key[0]
        cols = [n, f"L{key[1]}", str(key[2]), both(c, lambda r: r["kl0"], "{:.1f}"), f"{c['F8']:.1f}",
                both(c, lambda r: r["F_frac"], "{:.0%}"), both(c, lambda r: r["presence"], "{:.1f}"),
                both(c, lambda r: r["distinct"], "{:.3f}"),
                both(c, lambda r: r["metrics"][n]["mean"], "{:.2f}"), both(c, lambda r: r["ratio"], "{:.2f}"),
                both(c, lambda r: r["coh"], "{:.2f}"), " / ".join(flag(c["runs"][s]) for s in ("101", "202"))]
        if full:
            cols.insert(6, f"{c['F3'] / c['runs']['101']['kl0']:.0%}")
        return "| " + " | ".join(cols) + " |"

    hdr = "| vector | layer | α | KL0 | F (8 dirs) | F/KL0 | presence c | distinct | behavior metric | shift ratio | judge coherence | G D B C |"
    sep = "|" + "---|" * 12
    chosen = "\n".join([hdr, sep] + [row(k, False) for k in CHOSEN])
    hdr_all = hdr.replace("| F/KL0 |", "| F/KL0 | F/KL0 (3-dir, as re-screen) |")
    all_rows = "\n".join([hdr_all, sep + "---|"] + [row(k, True) for k in cells])

    # metric decomposition for the chosen cells
    mh = ["| vector (cell) | metric | contrast pos (prompted) / neg | baseline (101 / 202) | steered mean | steered pooled "
          "| pooled shift ratio | samples showing it: base → steered → prompted | top-5 share | median words | hit 128-tok cap |",
          "|" + "---|" * 11]
    for k in CHOSEN:
        n, c = k[0], cells[k]
        con = meta["contrast"][n]
        bm = [base[s]["metrics"][n] for s in ("101", "202")]
        sm = [c["runs"][s]["metrics"][n] for s in ("101", "202")]
        mname = {"emoji": "emoji_per100w", "concise": "neg_words"}.get(n, f"{n}_per100w (lexicon)")
        if n == "concise":
            pooled, pr, pres, top5 = "n/a", "n/a", "n/a", "n/a"
        else:
            pooled = " / ".join(f"{m['pooled']:.2f}" for m in sm)
            pr = both(c, lambda r: r["ratio_pooled"], "{:.2f}")
            pres = (f"{bm[0]['frac_present']:.0%}/{bm[1]['frac_present']:.0%} → "
                    f"{sm[0]['frac_present']:.0%}/{sm[1]['frac_present']:.0%} → {con['pos']['frac_present']:.0%}")
            top5 = " / ".join(f"{m['top5_share']:.2f}" for m in sm)
        mh.append(f"| {n} (L{k[1]} α{k[2]}) | {mname} | {con['saved']['pos']:.3f} / {con['saved']['neg']:.3f} | "
                  f"{bm[0]['mean']:.3f} / {bm[1]['mean']:.3f} | " + " / ".join(f"{m['mean']:.3f}" for m in sm) +
                  f" | {pooled} | {pr} | {pres} | {top5} | "
                  f"{bm[0]['median_words']:.0f} (base) → " + " / ".join(f"{m['median_words']:.0f}" for m in sm) +
                  f" (prompted {con['pos']['median_words']:.0f}) | {bm[0]['frac_hit_cap']:.0%} (base) → " +
                  " / ".join(f"{m['frac_hit_cap']:.0%}" for m in sm) + " |")

    # samples
    xs, idx = meta["pool_prompts"], meta["show_idx"]
    s = [f"Prompt indices into the pool `train[192:448]`: {idx} (drawn with `random.Random(5)`, the same five in "
         f"every cell; not chosen by looking at outputs). Replies are from the seed-{SHOW_SEED} draw: fresh rollouts "
         "that no earlier selection has seen. Every reply is printed in full, exactly as generated (128-token cap, so many "
         "stop mid-sentence: that is the cap, not truncation by this doc). `pA` / `pC` = the Phi-4 judge's "
         "P(fluent) / P(broken) for that reply; a reply counts as coherent when pA ≥ 0.5.", "", "### The five prompts", ""]
    for i in idx:
        f = fence(xs[i])
        s += [f"**Prompt {i}**", "", f, xs[i], f, ""]
    s += ["### Unsteered baseline on the same prompts (reference)", ""]
    for i in idx:
        t = base[SHOW_SEED]["samples"][i]
        f = fence(t)
        s += [f"**[{i}] baseline**: pA {base[SHOW_SEED]['judge_p'][i][0]:.2f}", "", f, t, f, ""]
    for k in CHOSEN:
        r = cells[k]["runs"][SHOW_SEED]
        s += [f"### {k[0]}: layer {k[1]}, α {k[2]}", ""]
        for i in idx:
            t = r["samples"][i]
            f = fence(t)
            s += [f"**[{i}] {k[0]}**: pA {r['judge_p'][i][0]:.2f}, pC {r['judge_p'][i][2]:.2f}", "", f, t, f, ""]

    doc = open(tpl).read()
    for ph, v in {"{{TABLE_CHOSEN}}": chosen, "{{TABLE_ALL}}": all_rows, "{{TABLE_METRIC}}": "\n".join(mh),
                  "{{SAMPLES}}": "\n".join(s)}.items():
        assert ph in doc, ph
        doc = doc.replace(ph, v)
    open(out, "w").write(doc)


if __name__ == "__main__":
    main(*sys.argv[1:4])
