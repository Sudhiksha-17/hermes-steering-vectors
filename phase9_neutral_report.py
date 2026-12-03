"""Side-by-side report for phase9_neutral.py: every rung's held-out fwd KL under p_system '' and RUNG1, paired
closure of the best S (train-selected, excluding rungs 0/1) against the better of rungs 0/1 (train-selected), and
which prompts beat that baseline on held-out. Usage: python phase9_neutral_report.py runs/phase9_neutral_<stamp>.json"""
import json
import statistics as st
import sys

d = json.load(open(sys.argv[1]))
out = []
for v in d["results"]:
    B = v["baselines"]
    e, n = B["empty"], B["neutral"]
    out += ["", f"### {v['name']} (L{v['layer']}, α {v['alpha']})", "",
            f"Steered target metric: empty {e['target']['metric']:.2f}, neutral {n['target']['metric']:.2f} "
            f"(distinct {e['target']['distinct']:.3f} / {n['target']['distinct']:.3f})", "",
            "| rung | S | KL fwd, p_system = '' | KL fwd, p_system = RUNG1 | Δ (neutral − empty) | q metric |",
            "|---|---|---|---|---|---|"]
    for re_, rn in zip(e["rows"], n["rows"]):
        assert re_["rung"] == rn["rung"]
        s = re_["S"] if len(re_["S"]) <= 70 else re_["S"][:70] + "…"
        out.append(f"| {re_['rung']} | {s!r} | {re_['fwd']:.2f} ± {re_['fwd_se']:.2f} | {rn['fwd']:.2f} ± {rn['fwd_se']:.2f} | "
                   f"{rn['fwd'] - re_['fwd']:+.2f} | {re_['metric']:.2f} |")
    out += ["", "| baseline | better of rung 0/1 (train-selected) | best S (train-selected) | closure vs better ± SE | "
            "held-out rungs beating the better baseline |", "|---|---|---|---|---|"]
    for tag, r in [("p_system = ''", e), ("p_system = RUNG1", n)]:
        h = r["headline"]
        out.append(f"| {tag} | {h['baseline_rung']} | {h['best_rung']} | {h['closed_vs_better']:+.1%} ± {h['closed_se']:.1%} | "
                   f"{', '.join(h['heldout_rungs_beating_baseline']) or 'none'} |")
    # best held-out S per baseline (oracle-style, for reference; not train-selected)
    for tag, r in [("''", e), ("RUNG1", n)]:
        base = min((x for x in r["rows"] if x["rung"][0] in "01"), key=lambda x: x["fwd"])
        bst = min((x for x in r["rows"] if x["rung"][0] not in "01"), key=lambda x: x["fwd"])
        a, b_ = base["fwd_rb"], bst["fwd_rb"]
        diff = [x - y for x, y in zip(a, b_)]
        out.append(f"\nHeld-out-selected (optimistic) under p_system={tag}: best {bst['rung']} {bst['fwd']:.2f} vs "
                   f"{base['rung']} {base['fwd']:.2f}: closure {st.mean(diff) / st.mean(a):+.1%} ± "
                   f"{st.stdev(diff) / len(diff) ** 0.5 / st.mean(a):.1%}")
print("\n".join(out))

# Key paired contrasts (per-prompt, held-out): a positive value means the second rung has LOWER KL than the first.
print("\n### Paired contrasts (held-out, nats; positive = second rung better)\n")
print("| vector | p_system | contrast | mean Δ ± SE |\n|---|---|---|---|")
for v in d["results"]:
    for tag, key in [("''", "empty"), ("RUNG1", "neutral")]:
        rows = {r["rung"]: r["fwd_rb"] for r in v["baselines"][key]["rows"]}
        for a, b in [("1 generic", "0 neutral"), ("1 generic", "5 generic+rung4"), ("0 neutral", "4a rung4")]:
            dd = [x - y for x, y in zip(rows[a], rows[b])]
            print(f"| {v['name']} | {tag} | {a} → {b} | {st.mean(dd):+.2f} ± {st.stdev(dd) / len(dd) ** 0.5:.2f} |")
