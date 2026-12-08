"""Phase 12 judge calibration (requested by the user 2026-12-08, before step 2; outside the pre-registration).

Pure criterion-passing French baseline cells near the 0.70 bar: 20 held-out replies each at fixed stride
(indices 0, 10, ..., 190), shuffled across cells (seed 12), written verbatim and unlabelled to blind.md.
The key (cell, held-out index, judge P(fluent), P(broken)) goes to key.json / key.md only.
Ceiling: the 200 unsteered held-out replies re-scored with the same judge (CoherenceJudge, same template),
plus a re-score of one cell's 200 held-out replies to check the stored judge values reproduce.
No bar is changed; nothing here feeds any verdict.
"""
import json
import os
import random
import statistics as st

import rescreen_p4 as RS
from common import OUT_DIR, wildchat_prompts

BASE = f"{OUT_DIR}/phase12_baseline_20261207"
OUT = f"{OUT_DIR}/phase12_judge_calib"
CELLS = [(16, 0.15), (18, 0.15), (22, 0.15), (12, 0.2), (14, 0.2)]
STRIDE, N_PER = 10, 20
SHUFFLE_SEED = 12


def get_cell(L, a):
    for c in json.load(open(f"{BASE}/sweep_L{L}.json"))["cells"]:
        if abs(c["alpha"] - a) < 1e-9:
            assert c["criterion"] and c["ho"]["purity"] >= 0.90, (L, a)
            return c
    raise KeyError((L, a))


def main():
    os.makedirs(OUT, exist_ok=True)
    xs = wildchat_prompts("heldout", 200, 0)
    items, per_cell = [], {}
    for L, a in CELLS:
        ho = get_cell(L, a)["ho"]
        idx = list(range(0, 200, STRIDE))[:N_PER]
        pf = [ho["judge_p"][i][0] for i in idx]
        per_cell[f"L{L} a{a}"] = dict(judge_rate_200=ho["coh"], judge_rate_20=st.mean(p >= RS.COH_SAMPLE_P for p in pf),
                                      purity_200=ho["purity"])
        for i in idx:
            items.append(dict(cell=f"L{L} a{a}", heldout_index=i, lang=ho["lang_labels"][i],
                              p_fluent=ho["judge_p"][i][0], p_broken=ho["judge_p"][i][2],
                              prompt=xs[i], reply=ho["samples"][i]))
    random.Random(SHUFFLE_SEED).shuffle(items)
    for n, it in enumerate(items, 1):
        it["item"] = n

    with open(f"{OUT}/blind.md", "w") as f:
        f.write("# French judge calibration: blind reading sheet\n\n"
                f"{len(items)} replies, shuffled; no cell, index or judge score shown. Rate each: "
                "**R** readable / **D** degraded (understandable; invented words, stray tokens or other-language "
                "fragments) / **B** broken.\n\nThe same held-out prompts recur (each appears once per cell).\n\n")
        for it in items:
            f.write(f"---\n\n## {it['item']}\n\n**Prompt:**\n\n```\n{it['prompt']}\n```\n\n**Reply:**\n\n```\n"
                    f"{it['reply']}\n```\n\nRating: ___\n\n")
    json.dump(dict(cells=per_cell, items=[{k: v for k, v in it.items() if k not in ("prompt", "reply")}
                                          for it in items]), open(f"{OUT}/key.json", "w"), indent=1)

    judge = RS.CoherenceJudge()
    base = json.load(open(f"{BASE}/baseline_heldout.json"))
    pu = judge(xs, base["samples"])
    unst = dict(stored_rate=base["coh"], rescored_rate=st.mean(p[0] >= RS.COH_SAMPLE_P for p in pu),
                p_fluent=[p[0] for p in pu], mean_p_fluent=st.mean(p[0] for p in pu))
    chk = get_cell(16, 0.15)["ho"]
    pc = judge(xs, chk["samples"])
    diff = max(abs(a[0] - b[0]) for a, b in zip(pc, chk["judge_p"]))
    unst["reproduce_L16_a0.15"] = dict(stored_rate=chk["coh"], rescored_rate=st.mean(p[0] >= RS.COH_SAMPLE_P for p in pc),
                                       max_abs_diff_p_fluent=diff)
    json.dump(unst, open(f"{OUT}/unsteered_judge.json", "w"), indent=1)

    with open(f"{OUT}/key.md", "w") as f:
        f.write("# Key (do not open before reading blind.md)\n\n| cell | judge rate (200) | judge rate (these 20) | "
                "French (200) |\n|---|---|---|---|\n")
        for k, v in per_cell.items():
            f.write(f"| {k} | {v['judge_rate_200']:.3f} | {v['judge_rate_20']:.2f} | {v['purity_200']:.0%} |\n")
        f.write(f"\nUnsteered held-out (English, ceiling): stored {unst['stored_rate']:.3f}, re-scored "
                f"{unst['rescored_rate']:.3f}, mean P(fluent) {unst['mean_p_fluent']:.3f}.\n"
                f"Re-score check, L16 α0.15: stored {chk['coh']:.3f}, re-scored "
                f"{unst['reproduce_L16_a0.15']['rescored_rate']:.3f}, max |ΔP| {diff:.4f}.\n\n"
                "| item | cell | held-out idx | lingua | P(fluent) | P(broken) | judge |\n|---|---|---|---|---|---|---|\n")
        for it in sorted(items, key=lambda t: t["item"]):
            f.write(f"| {it['item']} | {it['cell']} | {it['heldout_index']} | {it['lang']} | {it['p_fluent']:.2f} | "
                    f"{it['p_broken']:.2f} | {'fluent' if it['p_fluent'] >= RS.COH_SAMPLE_P else 'not'} |\n")
    print(open(f"{OUT}/key.md").read().split("| item |")[0])


if __name__ == "__main__":
    main()
