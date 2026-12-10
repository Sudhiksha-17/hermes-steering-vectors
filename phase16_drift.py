"""Phase 16 drift check: a Phase 16 run against Phase 14 step 3 (runs/phase2_train_20261209_030135_p14jap).

Every arm: the training config equals p14jap's except the keys the arm is allowed to change (ALLOWED), and the
vector-prep constants (KL rung 0 / rung 1, B, F and its directions, steered distinct fraction) are equal to TOL.
Arm base (G 8): additionally every one of the 1600 logged candidates (step, S) and its reward equals p14jap's.
Arm C3: the step-0 candidates are NOT comparable (24 draws from one seeded batch are not the 8 draws plus 16 more), so
only config and prep are checked; base is the per-candidate check of the shared code path.
Exit 0 = pass, 3 = drift. Writes runs/phase16_drift_<arm>.json.
Usage: python phase16_drift.py runs/phase2_train_<stamp>_p16<arm>
"""
import json
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(REPO, "runs", "phase2_train_20261209_030135_p14jap")
TOL = 1e-6
ALLOWED = {"G", "ARM"}                         # the arm's own changes; paths and the tag are not in the config


def norm(v):
    """config.json stores reprs of functions and modules; their memory addresses differ between processes."""
    return re.sub(r" at 0x[0-9a-f]+", "", json.dumps(v, sort_keys=True, ensure_ascii=False))


def main():
    run = sys.argv[1].rstrip("/")
    arm = run.rsplit("_p16", 1)[1]
    allowed = ALLOWED | ({"SEED"} if re.fullmatch(r"(base|C3|C2)s\d+", arm) else set())   # seed replications
    if arm.startswith("C2"):
        allowed |= {"C2_LAMBDA", "C2_OPEN"}                                                  # C2's own change
    a, b = (json.load(open(os.path.join(d, "config.json"))) for d in (run, REF))
    fails = []
    ca, cb = a["config"], b["config"]
    for k in sorted(set(ca) | set(cb)):
        if k in allowed:
            continue
        if norm(ca.get(k)) != norm(cb.get(k)):
            fails.append(f"config {k}: {ca.get(k)!r} vs p14jap {cb.get(k)!r}")
    for va, vb in zip(a["vectors"], b["vectors"]):
        for k in ("name", "layer", "alpha", "kl0", "kl1", "B", "F", "distinct"):
            x, y = va[k], vb[k]
            if (abs(x - y) > TOL) if isinstance(x, float) else (x != y):
                fails.append(f"prep {k}: {x} vs {y}")
    n_cmp = 0
    if arm == "base":
        ra = [json.loads(l) for l in open(os.path.join(run, "candidates.jsonl"))]
        rb = [json.loads(l) for l in open(os.path.join(REF, "candidates.jsonl"))]
        if len(ra) != len(rb):
            fails.append(f"candidates: {len(ra)} vs {len(rb)} rows")
        for x, y in zip(ra, rb):
            n_cmp += 1
            if x["step"] != y["step"] or x["S"] != y["S"] or not (
                    x["reward"] == y["reward"] or abs(x["reward"] - y["reward"]) <= TOL or
                    (math.isnan(x["reward"]) and math.isnan(y["reward"]))):
                fails.append(f"first differing candidate: step {x['step']}: {x['S'][:60]!r} r {x['reward']} vs "
                             f"{y['S'][:60]!r} r {y['reward']}")
                break
    out = dict(run=os.path.basename(run), ref=os.path.basename(REF), arm=arm, candidates_compared=n_cmp,
               passed=not fails, fails=fails)
    json.dump(out, open(os.path.join(REPO, "runs", f"phase16_drift_{arm}.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[drift] {arm}: {'PASS' if not fails else 'FAIL'}; {n_cmp} candidates compared; " + "; ".join(fails[:5]))
    sys.exit(0 if not fails else 3)


if __name__ == "__main__":
    main()
