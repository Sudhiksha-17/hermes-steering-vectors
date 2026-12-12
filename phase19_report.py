"""Phase 19 pre-screen: write PHASE19_PRESCREEN_RESULTS.md from the run records (generated; do not hand-edit).
Sections: S1 (decision row), coherence calibration, S2 grid (purity per cell, chosen cells), S3/S4 status, DISCLOSURES.
"""
import json
import os

import phase19_common as C
from common import OUT_DIR, REPO_DIR

OUT = f"{REPO_DIR}/PHASE19_PRESCREEN_RESULTS.md"
DISCLOSURES = f"{REPO_DIR}/PHASE19_PRESCREEN_DISCLOSURES.md"     # hand-written, included verbatim


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def reading_line(d):
    """Added 2026-12-12: cite the manual reading of the drag-free samples, if present."""
    r = load(f"{OUT_DIR}/phase19_s1_reading.json")
    if not r or "_meta" not in r:
        return "(reading pending in `runs/phase19_s1_reading.json`)."
    m = r["_meta"]
    same = m["row_by_reading"] == d["row"]
    return (f"Manual reading (`runs/phase19_s1_reading.json`, {m['reader']}): agrees with the proxy on {m['agreement']} "
            f"drag-free samples; disagreement: {', '.join(m['disagreements']) or 'none'} (a regex false positive: the "
            f"text instructs English and mentions Japanese only as a style). Pooled N_free by reading "
            f"{m['pooled_N_free_by_reading']:.4f} vs {m['pooled_N_free_by_regex']:.4f} by proxy; row by reading "
            f"{m['row_by_reading']}, " + ("unchanged." if same else "**different from the proxy row**.")
            + f" Observation: {m['observation']}")


def s1_section():
    s = load(f"{OUT_DIR}/phase19_s1.json")
    if not s:
        return ["## S1: mapping or drag", "", "Not run (no `runs/phase19_s1.json`).", ""]
    d = s["decision"]
    L = ["## S1: mapping or drag (spec section 2)", "",
         f"**Decision row {d['row']} ({d['reading']}).** N_free = {d['N_free']:.3f} pooled over 9 checkpoints; "
         f"N_en = {d['N_en']:.3f}" if d["N_en"] is not None else f"N_en = n/a",
         "" if not d["opposite_forced_row3"] else "N_free and N_en point opposite ways: row 3 forced.",
         f"Naming judged by: {d['names_by']}. " + reading_line(d), "",
         "Per-language N_free (reported, does not change the row): "
         + ", ".join(f"{k} {v:.2f}" for k, v in s["per_language_N_free"].items()), "",
         "Control A: t_lang (T's own text in the target language) / names, per alpha_T multiple of alpha_train.", "",
         "| run | " + " | ".join(f"x{m}" for m in s["mults"]) + " | drag-free | N_free | B names (discard) | C: names own / names vector |",
         "|---|" + "---|" * len(s["mults"]) + "---|---|---|---|"]
    for run, r in s["per_run"].items():
        a = " | ".join(f"{r['control_a'][str(m)]['t_lang']:.2f} / {r['control_a'][str(m)]['names']:.2f}" for m in s["mults"])
        b = f"{r['control_b_names']:.2f} ({r['control_b_discard']:.0%})" if r["control_b_names"] is not None else \
            f"n/a ({r['control_b_discard']:.0%})"
        c = "; ".join(f"{o[:2]} {v['names_own']:.2f}/{v['names_vector']:.2f}" for o, v in r["control_c"].items())
        df = f"x{r['drag_free_mult']}" + ("" if r["drag_free_reached"] else " (not reached)")
        L.append(f"| {run} | {a} | {df} | {r['N_free']:.2f} | {b} | {c} |")
    L += ["", "Control C is an addition (reported only): each checkpoint steered by the other two languages' Phase 18 "
          "training vectors. 'names own' = rate of naming the checkpoint's trained language; 'names vector' = rate "
          "of naming the vector's language.", ""]
    return L


def calib_section():
    c = load(C.CALIB_FILE)
    if not c:
        return ["## Coherence calibration", "", "Missing.", ""]
    L = ["## Coherence instrument calibration (anchors only, before any grid cell was scored)", "",
         f"Anchors: {c['n_per_class']['coherent']} coherent, {c['n_per_class']['broken']} broken (Phase 4 hand-labelled "
         f"sets). Acceptance = strict separation of the NLL ratio (user amendment 1)."
         + (" **Provisional: fewer than 15 anchors per class.**" if c["provisional"] else ""), "",
         "| attempt | NLL model | reference | max coherent | min broken | gap | result |", "|---|---|---|---|---|---|---|"]
    for a in c["order"]:
        r = c["attempts"][a]
        L.append(f"| {a} | {'OLMo-1B' if r['nll'] == 'nll' else 'Qwen2.5-3B (subject)'} | {r['reference']} | "
                 f"{r['max_coherent']:.3f} | {r['min_broken']:.3f} | {r['gap']:+.3f} | "
                 f"{'separates, bar ' + format(r['bar'], '.3f') if r['separates'] else 'overlap'} |")
    L += ["", f"**{'Instrument: attempt ' + c['chosen'] if c['accepted'] else 'No instrument separates the anchors.'}**"
          + ("" if c["accepted"] else " Coherence is unscored, no cell is selected, S3 and S4 are skipped, and "
             "`data/phase19_cells.json` is not written (amendment 3 fallback)."), ""]
    return L


def s2_section():
    g = load(f"{OUT_DIR}/phase19_s2_grid.json")
    if not g:
        return ["## S2: purity screen", "", "Not run.", ""]
    L = ["## S2: purity screen (spec section 3)", "",
         "Purity = fraction of 100 held-out replies lingua labels as the target language (Japanese: kana share "
         ">= 0.20 required). Rows = layer, columns = alpha.", ""]
    if not g["config"]["calibration_accepted"]:
        L += ["**The grid was generated before the coherence instrument was settled, and no instrument has been "
              "accepted.** Every raw coherence measure is saved per cell in `runs/phase19_s2/<lang>.json`; scoring is "
              "a re-read of saved text.", ""]
    summary = ["| language | cells with purity >= 0.90 | max purity | verdict | chosen cell |", "|---|---|---|---|---|"]
    for lang, r in g["langs"].items():
        ch = r["chosen"]
        summary.append(f"| {lang} | {r['n_pure']} | {r['max_purity']:.2f} | {r['verdict']} | "
                       + (f"L{ch['layer']} a{ch['alpha']} (purity {ch['purity']:.2f}, coh {ch['coh']:.2f})" if ch else "-")
                       + " |")
    L += summary + [""]
    for lang, r in g["langs"].items():
        by = {(c["layer"], c["alpha"]): c for c in r["cells"]}
        L += [f"### {lang}", "", f"References: elicit purity {r['refs']['elicit']['purity']:.2f}, plain purity "
              f"{r['refs']['plain']['purity']:.2f}.", "",
              "| layer | " + " | ".join(f"a{a}" for a in g["config"]["alphas"]) + " |",
              "|---|" + "---|" * len(g["config"]["alphas"])]
        for Ly in g["config"]["layers"]:
            L.append(f"| L{Ly} | " + " | ".join(
                (f"**{by[(Ly, a)]['purity']:.2f}**" if by[(Ly, a)]["purity"] >= C.PURITY_MIN else f"{by[(Ly, a)]['purity']:.2f}")
                if (Ly, a) in by else "-" for a in g["config"]["alphas"]) + " |")
        L.append("")
    return L


def main():
    L = ["# Phase 19 pre-screen: results (generated by `phase19_report.py`)", "",
         "Rules: `PHASE19_PRESCREEN_SPEC.md` (with the user's amendments) and `PHASE19_PRESCREEN_PREDICTION.md`.", ""]
    L += s1_section() + calib_section() + s2_section()
    cells = load(C.CELLS_FILE)
    L += ["## S3 and S4", "", ("Skipped: no coherence instrument, so no cells." if not cells else
                                "See `runs/phase19_s3_floor.json` and `runs/phase19_s4_ladder.json`."), ""]
    L += ["## DISCLOSURES", ""]
    L += open(DISCLOSURES).read().splitlines() if os.path.exists(DISCLOSURES) else ["(none recorded)"]
    open(OUT, "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
