"""Tables for PHASE24_NLL.md (POST-HOC DIAGNOSTIC), from runs/phase24_nll/{nll,relevance}.json.
Writes runs/phase24_nll/tables.md; the prose of PHASE24_NLL.md is hand-written around these tables."""
import json
import os

import pipeline_24 as Q

D = os.path.join(Q.OUT_DIR, "phase24_nll")
N, V = json.load(open(os.path.join(D, "nll.json"))), json.load(open(os.path.join(D, "relevance.json")))


def f(x, p=2, sign=False):
    return "N/A" if x is None else (f"{x:+.{p}f}" if sign else f"{x:.{p}f}")


def ci(c):
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def nll_row(name, r):
    if r is None:
        return f"| {name} | N/A | N/A | N/A | N/A | N/A | N/A |"
    return (f"| {name} | {f(r['nll'])} | {f(r['nll_ref'])} | **{f(r['nll_gap'], sign=True)}** {ci(r['gap_ci90'])} | "
            f"{'✓' if r['coherence_ok'] else '✗'} | {f(r['presence'])} | {'**pass**' if r['passes'] else 'fail'} |")


def q_row(name, r, v):
    if r is None:
        return f"| {name} | N/A | N/A | N/A | N/A | N/A |"
    return (f"| {name} | {f(r['steered_q']['drop_median'], sign=True)} | {f(r['instructed_q']['drop_median'], sign=True)} | "
            f"{f(v['steered'])} | {f(v['instructed'])} | {f(v['gap'], sign=True)} {ci(v['gap_ci90'])} |")


NH = ["| language | steered NLL | instructed NLL | gap [90% CI] | coherence | presence | Phase 24 verdict |",
      "|---|---|---|---|---|---|---|"]
QH = ["| language | NLL drop with question: steered | instructed | relevance: steered | instructed | "
      "steered − instructed [90% CI] |", "|---|---|---|---|---|---|"]
L = []
for a in ("0.4", "0.6", "0.8"):
    L += [f"### FineWeb-2, training languages, α {a}", ""] + NH
    L += [nll_row(Q.NAME[k], r) for k, r in N["fw"][a].items()]
    L += ["", f"Recomputed passes: {N['recomputed_counts'][a]} of 24 (Phase 24 log: {N['log_counts'][a]}).", ""]
L += ["### FineWeb-2, held-out languages, α 0.4", ""] + NH + [nll_row(Q.NAME[k], r) for k, r in N["held_fw"].items()]
L += ["", "### English web-style control, α 0.4 (presence = English share)", ""] + NH
L += [nll_row(f"English seed {s}", r) for s, r in N["en_control"].items()]
L += ["", "### 14B-text vectors (seed 0), α 0.4", ""] + NH + [nll_row(Q.NAME[k], r) for k, r in N["w14"].items()]
L += ["", "Norwegian has no 14B texts, so no vector: N/A.", "", "<!-- Q -->"]
for a in ("0.4", "0.6", "0.8"):
    L += [f"### FineWeb-2, training languages, α {a}", ""] + QH
    L += [q_row(Q.NAME[k], r, V["fw"][a][k]) for k, r in N["fw"][a].items()] + [""]
L += ["### FineWeb-2, held-out languages, α 0.4", ""] + QH
L += [q_row(Q.NAME[k], r, V["held_fw"][k]) for k, r in N["held_fw"].items()]
L += ["", "### English web-style control, α 0.4", ""] + QH
L += [q_row(f"English seed {s}", r, V["en_control"][s]) for s, r in N["en_control"].items()]
L += ["", "### 14B-text vectors (seed 0), α 0.4", ""] + QH
L += [q_row(Q.NAME[k], r, V["w14"][k]) for k, r in N["w14"].items()]
u = N["unsteered"]
L += ["", f"Unsteered 7B (no vector, neutral system prompt, same 64 questions): unconditional median NLL {u['nll']:.2f}; "
      f"NLL drop with question {u['qd']['drop_median']:+.2f}; relevance {V['unsteered']:.2f}."]
open(os.path.join(D, "tables.md"), "w").write("\n".join(L) + "\n")
print("written")
