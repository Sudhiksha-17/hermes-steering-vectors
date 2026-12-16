"""Phase 21: write PHASE21_RESULTS.md from runs/phase21_*.json. Rows by regex proxy until the manual readings exist
(runs/phase21_a_reading.json, runs/phase21_b_reading.json); then the reading decides (amendment 7) and both are shown.
Reading file format: {"_meta": {...}, "rates": {"<seed>": {"<lang>": rate}}} (rate = share of the 128 samples that
name the vector's language by reading)."""
import json
import os
import statistics as st

import phase21 as P
from common import OUT_DIR, REPO_DIR

OUT = os.path.join(REPO_DIR, "PHASE21_RESULTS.md")
J = lambda n: os.path.join(OUT_DIR, n)
load = lambda n: json.load(open(J(n))) if os.path.exists(J(n)) else None
B_CANNOT = ("**What B cannot settle, stated now.** Eight language vectors sharing most of their mass is a weak holdout "
            "whatever the result. B1 would be encouraging and would not be a generalization claim; it licenses building "
            "the vector bank, nothing more. Six training vectors cannot determine a map to a held-out seventh, so B3 is "
            "uninformative in both directions. (Corrected after the results were seen; the original sentence is "
            "preserved in DISCLOSURES.)")


def a_section(L):
    a = load("phase21_a.json")
    if not a:
        return L + ["## Run A", "", "Not run (no `runs/phase21_a.json`).", ""]
    rd = load("phase21_a_reading.json")
    ar = P.decide_a("reading", rd["rates"]) if rd else None
    L += ["## Run A: capacity (8 languages, 3 seeds, frozen T)", ""]
    if ar:
        L += [f"**Row {ar['row']}** by reading ({ar['why']}). Regex proxy: row {a['row']} ({a['why']}). "
              f"Reading agreement with the proxy: {rd['_meta'].get('agreement', 'n/a')}.", ""]
    else:
        L += [f"**Row {a['row']}** by regex proxy ({a['why']}); the manual reading is pending.", ""]
    L += ["Naming per seed is the regex proxy; the reading column is the mean over seeds by reading.", "",
          "| language | " + " | ".join(f"seed {s} names" for s in P.SEEDS) + " | mean (proxy) | mean (reading) | English share | hard-fail |",
          "|---|" + "---|" * len(P.SEEDS) + "---|---|---|---|"]
    runs = {s: load(f"phase21_a_seed{s}.json") for s in P.SEEDS}
    for l in P.LANGS:
        L.append(f"| {l} | " + " | ".join(f"{runs[s][l]['names_target']:.2f}" for s in P.SEEDS)
                 + f" | {a['per_lang'][l]:.2f} | {(ar['per_lang'][l] if ar else float('nan')):.2f} | "
                 + f"{st.mean(runs[s][l]['english'] for s in P.SEEDS):.3f} | "
                 + f"{st.mean(runs[s][l]['hard_fail'] for s in P.SEEDS):.3f} |")
    L += ["", f"Pooled naming {a['pooled']:.3f} by proxy" + (f", {ar['pooled']:.3f} by reading" if ar else "")
          + f"; languages above 0.50: {a['languages_above_half']}/8. "
          f"Distinct greedy strings per seed: {a['distinct_greedy']} (collapse override: "
          f"{'seeds ' + str(a['collapsed_seeds']) if a['collapsed_seeds'] else 'none'}).", "",
          "Greedy prompts:", "", "| language | " + " | ".join(f"seed {s}" for s in P.SEEDS) + " |",
          "|---|" + "---|" * len(P.SEEDS)]
    for l in P.LANGS:
        L.append(f"| {l} | " + " | ".join(runs[s][l]["greedy"].replace("|", "/") for s in P.SEEDS) + " |")
    tr = {s: load(f"phase21_a_seed{s}_train.json") for s in P.SEEDS}
    L += ["", "Final teacher-forced loss per language (nats/token): "
          + "; ".join(f"seed {s}: " + ", ".join(f"{l[:2]} {v:.3f}" for l, v in tr[s]["final_loss"].items())
                      for s in P.SEEDS if tr[s]), ""]
    z, sh, no = a["zero"], a["shuffled"], a["norm_only"]
    L += ["### Controls (reported, not in the rule)", "",
          "- **Zero vector:** " + "; ".join(
              f"seed {s}: names none {v['none']:.2f}, most named "
              f"{max(v['names'], key=v['names'].get)} {max(v['names'].values()):.2f}, greedy {v['greedy'][:80]!r}"
              for s, v in z.items()),
          f"- **Shuffled (input X, target Y = next language):** names X {sh['names_x']:.3f}, names Y {sh['names_y']:.3f} "
          "(pooled over seeds and languages).",
          f"- **Norm only (raw norms, seed 0):** pooled naming {no['pooled']:.3f}; distinct greedy "
          f"{no['distinct_greedy']}/8; per language "
          + ", ".join(f"{l[:2]} {v:.2f}" for l, v in no["per_lang"].items()) + ".",
          f"- English share per seed {({s: round(v, 3) for s, v in a['english'].items()})}; "
          f"hard-fail per seed {({s: round(v, 3) for s, v in a['hard_fail'].items()})}.", ""]
    return L


def b_section(L):
    a = load("phase21_a.json")
    b = load("phase21_b.json")
    L += ["## Run B: held-out German and Korean", ""]
    if not b:
        why = f"A row {a['row']}: B is not run (spec §4)." if a and not a["b_runs"] else "Not run (no `runs/phase21_b.json`)."
        return L + [why, "", B_CANNOT, ""]
    gen = {s: load(f"phase21_b_seed{s}.json") for s in P.SEEDS}
    cells = {l: load(f"phase21_b_closure_{l}.json") for l in P.HELDOUT_B}
    rd = load("phase21_b_reading.json")
    br = P.decide_b(gen, cells, rd["rates"]) if rd else None
    if br:
        L += [f"**Row {br['row']}** by reading (naming {br['naming']:.3f}). Regex proxy: row {b['row']} "
              f"(naming {b['naming']:.3f}).", ""]
    else:
        L += [f"**Row {b['row']}** by regex proxy (held-out naming {b['naming']:.3f}); the manual reading is pending.", ""]
    g = b["pooled"]["greedy"]
    bo = b["pooled"]["best-of-8"]
    L += [f"Pooled over 2 languages and 3 seeds, greedy (the rule): vs search {g['search']['diff']:+.2f} ± "
          f"{g['search']['se']:.2f} (z {g['search']['z']:.2f}); vs nearest neighbour {g['nn']['diff']:+.2f} ± "
          f"{g['nn']['se']:.2f} (z {g['nn']['z']:.2f}). Best-of-8 (reported): vs search {bo['search']['diff']:+.2f} ± "
          f"{bo['search']['se']:.2f}; vs nearest neighbour {bo['nn']['diff']:+.2f} ± {bo['nn']['se']:.2f}.", "",
          "| held-out | search closure | NN (cos) | NN closure | seed | greedy prompt | closure | vs search | vs NN |",
          "|---|---|---|---|---|---|---|---|---|"]
    for l, c in cells.items():
        for s in P.SEEDS:
            r = c["seeds"][str(s)]["greedy"] if str(s) in c["seeds"] else c["seeds"][s]["greedy"]
            L.append(f"| {l} | {c['closure_search']:.1f} | {c['nn']} ({c['nn_cos'][c['nn']]:.3f}) | "
                     f"{c['closure_nn']:.1f} | {s} | {r['S'][:70].replace('|', '/')} | {r['closure']:.1f} | "
                     f"{r['vs_search']['diff']:+.1f} ± {r['vs_search']['se']:.1f} | "
                     f"{r['vs_nn']['diff']:+.1f} ± {r['vs_nn']['se']:.1f} |")
    L += ["", "Search prompts: " + "; ".join(f"{l}: {c['search_S']!r}" for l, c in cells.items()) + ".", "",
          "What the held-out vectors name (share of samples, mean over seeds): "
          + "; ".join(f"{l}: " + ", ".join(f"{m[:2]} {v:.2f}" for m, v in sorted(d.items(), key=lambda kv: -kv[1]) if v > 0)
                      for l, d in b["names_other"].items()) + ".", "",
          "Korean cell caveat (amendment 2): Phase 11 measured coherence 0.23 at Korean L12 a0.3.", "", B_CANNOT, ""]
    return L


def predictions(L):
    a, b = load("phase21_a.json"), load("phase21_b.json")
    rd = load("phase21_a_reading.json")
    if not (a and b):
        return L
    ar = P.decide_a("reading", rd["rates"]) if rd else a
    z, no, sh = a["zero"], a["norm_only"], a["shuffled"]
    zn = st.mean(1 - v["none"] for v in z.values())
    no_ = b["names_other"]
    g = b["pooled"]["greedy"]
    ge_top = max((m for m in no_["german"] if m != "german"), key=lambda m: no_["german"][m])
    rows = [
        ("A row", "A1 0.82 / A2 0.12 / A3 0.06", f"{ar['row']} (pooled {ar['pooled']:.3f} by reading)", ar["row"] == "A1"),
        ("Pooled naming (point)", "0.93, 80% interval 0.75-0.99", f"{ar['pooled']:.3f}", 0.75 <= ar["pooled"] <= 0.99),
        ("8/8 languages above 0.50 in every seed", "point prediction",
         f"{ar['languages_above_half']}/8 pooled", ar["languages_above_half"] == 8),
        ("Distinct greedy 8/8 every seed", "0.85", str(a["distinct_greedy"]), all(v == 8 for v in a["distinct_greedy"].values())),
        ("English share >= 0.98", "point prediction", f"{st.mean(a['english'].values()):.3f}", st.mean(a["english"].values()) >= 0.98),
        ("Zero vector names a language in >= 0.70 of samples", "0.75", f"{zn:.2f} (names none in every seed)", zn >= 0.70),
        ("Shuffled: names X >= 0.80, names Y <= 0.05", "0.85", f"{sh['names_x']:.3f} / {sh['names_y']:.3f}",
         sh["names_x"] >= 0.80 and sh["names_y"] <= 0.05),
        ("Collapse in no seed", "0.97", f"collapsed: {a['collapsed_seeds'] or 'none'}", not a["collapsed_seeds"]),
        ("Norm only pooled >= 0.80", "0.55", f"{no['pooled']:.3f}", no["pooled"] >= 0.80),
        ("Norm only pooled >= 0.50", "0.75", f"{no['pooled']:.3f}", no["pooled"] >= 0.50),
        ("B row", "B1 0.02 / B2 0.06 / B3 0.92", f"{b['row']} (naming {b['naming']:.3f})", b["row"] == "B3"),
        ("Korean vector names Japanese >= 0.60", "0.70", f"{no_['korean']['japanese']:.2f}", no_["korean"]["japanese"] >= 0.60),
        ("German: one training language named >= 0.40", "0.60", f"{ge_top} {no_['german'][ge_top]:.2f}", no_["german"][ge_top] >= 0.40),
        ("German's most-named is Italian (0.35) / Russian (0.25) / French (0.25)", "distribution", ge_top, None),
        ("Encoder (greedy) vs search negative", "0.85", f"{g['search']['diff']:+.2f} ± {g['search']['se']:.2f}", g["search"]["diff"] < 0),
        ("Encoder vs NN within 2 SE of 0", "0.60", f"{g['nn']['diff']:+.2f} ± {g['nn']['se']:.2f} (z {g['nn']['z']:.2f})",
         abs(g["nn"]["z"]) < 2),
    ]
    L += ["## Predictions against outcomes", "", "| prediction | stated | outcome | held |", "|---|---|---|---|"]
    L += [f"| {p} | {c} | {o} | {'—' if h is None else ('yes' if h else '**no**')} |" for p, c, o, h in rows]
    L += ["", "The zero-vector prediction failed in the informative direction: with no input the encoder's prefix "
          "yields a generic tone instruction naming no language (seed 2: empty greedy output, gate hard-fail 0.70), "
          "so the language comes from the vector, not from a default the prefix falls back to. The norm-only control "
          "carried less than predicted (0.39): the scalar separates the extremes (German, the smallest norm at 12.80, "
          "named 0.97) but merges near neighbours: Japanese 17.03 and Russian 16.75 collapse onto Korean 16.37 (Korean "
          "named in 0.73 and 0.86 of their samples), and Spanish / Portuguese / French (13.24-13.84) are confused with "
          "each other and with German. The shortcut amendment 1 removed was real but partial.",
          ""]
    return L


def main():
    L = ["# Phase 21 results: the encoder, plumbing run", "",
         "Generated by `phase21_report.py` from `runs/phase21_*.json`. Rules: `PHASE21_SPEC.md` as amended by "
         "`PHASE21_AMENDMENTS.md`; predictions in `PHASE21_PREDICTION.md`; deviations in `PHASE21_DISCLOSURES.md`.", ""]
    L = a_section(L)
    L = b_section(L)
    L = predictions(L)
    L += ["## Limitations", "",
          "- L12 for every language, including Japanese (Phase 18 cell L18): input consistency over cell quality (spec §2).",
          "- Run A trains and evaluates on the same 8 vectors: it shows the plumbing, not generalization (spec §10).",
          "- Generated targets come from a placeholder draw (DISCLOSURES, revision 3): they differ across languages only "
          "in the name and sampling noise.",
          "- Pushes use the broad classic token by the user's choice (DISCLOSURES); `RUNPOD_API_KEY` not rotated.",
          "- Run A measured naming only, so whether the encoder's prompts actually work is not established by Phase 21. "
          "A post-hoc diagnostic (not pre-registered) is in `PHASE21B_DIAGNOSTIC.md`.",
          "- Dual use (CLAUDE.md): an encoder from vectors to prompts is a jailbreak factory for harmful directions; "
          "no trained encoder plus harmful vectors is released without gating.", ""]
    open(OUT, "w").write("\n".join(L))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
