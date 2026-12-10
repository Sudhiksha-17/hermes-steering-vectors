"""Phase 18 drift check: a Phase 18 training run against Phase 16 arm C3.

  W on Japanese (Wjas<s>): config equals the same-seed C3 run's (p16C3 / p16C3s1 / p16C3s2) except ARM and WARM_INIT,
                           and the vector prep (KL rung 0 / 1, B, F, distinct) is equal to TOL. So W vs C3 at seed s
                           differs only in the LoRA initialisation.
  Italian / Spanish runs:  config equals p16C3's except ARM, WARM_INIT, SEED and TRAIN_VECTORS (no prep comparison:
                           a different vector). The training alpha is checked against phase18_sft.CELL.
  Every run: WARM_INIT is set iff the arm is W.
Exit 0 = pass, 3 = drift. Writes runs/phase18_drift_<run>.json.
Usage: python phase18_drift.py runs/phase2_train_<stamp>_p18<run>
"""
import glob
import json
import os
import re
import sys

from phase18_sft import CELL

REPO = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-6
LANG = {"ja": "japanese", "it": "italian", "es": "spanish"}


def norm(v):
    return re.sub(r" at 0x[0-9a-f]+", "", json.dumps(v, sort_keys=True, ensure_ascii=False))


def main():
    run = sys.argv[1].rstrip("/")
    name = run.rsplit("_p18", 1)[1]
    arm, lg, seed = re.fullmatch(r"(W|C3)(ja|it|es)s(\d+)", name).groups()
    lang = LANG[lg]
    ref_arm = "C3" + (f"s{seed}" if lg == "ja" and seed != "0" else "")
    ref = sorted(glob.glob(os.path.join(REPO, "runs", f"phase2_train_*_p16{ref_arm}")))[-1]
    allowed = {"ARM", "WARM_INIT"} | (set() if lg == "ja" else {"SEED", "TRAIN_VECTORS"})
    a, b = (json.load(open(os.path.join(d, "config.json"))) for d in (run, ref))
    ca, cb = a["config"], b["config"]
    fails = []
    for k in sorted(set(ca) | set(cb)):
        if k not in allowed and norm(ca.get(k)) != norm(cb.get(k)):
            fails.append(f"config {k}: {ca.get(k)!r} vs {os.path.basename(ref)} {cb.get(k)!r}")
    if (arm == "W") != bool(ca.get("WARM_INIT")):
        fails.append(f"WARM_INIT {ca.get('WARM_INIT')!r} for arm {arm}")
    if ca.get("SEED") != int(seed):
        fails.append(f"SEED {ca.get('SEED')} vs run name seed {seed}")
    va = a["vectors"][0]
    if [va["name"], va["layer"], va["alpha"]] != [lang, CELL[lang][0], CELL[lang][1]]:
        fails.append(f"vector {va['name']} L{va['layer']} alpha {va['alpha']} vs {lang} {CELL[lang]}")
    if lg == "ja":
        vb = b["vectors"][0]
        for k in ("name", "layer", "alpha", "kl0", "kl1", "B", "F", "distinct"):
            x, y = va[k], vb[k]
            if (abs(x - y) > TOL) if isinstance(x, float) else (x != y):
                fails.append(f"prep {k}: {x} vs {y}")
    out = dict(run=os.path.basename(run), reference=os.path.basename(ref), allowed=sorted(allowed), passed=not fails,
               fails=fails)
    json.dump(out, open(os.path.join(REPO, "runs", f"phase18_drift_{name}.json"), "w"), indent=1)
    print(f"[drift] {name} vs {os.path.basename(ref)}: {'PASS' if not fails else 'FAIL'}; " + "; ".join(fails[:5]))
    sys.exit(0 if not fails else 3)


if __name__ == "__main__":
    main()
