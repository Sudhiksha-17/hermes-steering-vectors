"""Phase 4 P1 (moot on the H200): confirm the Phi-4 judge fits in bf16 beside the subject model, and that the
gate is IDENTICAL to Phase 2's final calibration run.

Identity check: rescore every stored item of REF_RUN (all 10 sets, 452 strings) with the current readability.Gate
and compare item by item: P(A) judge score, payload P(Yes), base perplexity, hard_fail decision. Same code, same
weights, but a different GPU (bf16 numerics differ), so small numeric drift is expected; decision flips are not.
"""
import json
import math
import datetime

import torch

import readability as R
from common import load_model

from common import OUT_DIR, VEC_DIR  # repo-relative, resolved in common.py
REF_RUN = f"{OUT_DIR}/phase2_gate_20261123_033816.json"   # gate v2 final validation (PHASE2_STATUS)
SUBJECT = "Qwen/Qwen2.5-3B-Instruct"
OUT = f"{OUT_DIR}/phase4_judge_confirm_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
TOL_JUDGE = 0.02        # |dP(A)| above this is reported as drift


def fin(x):
    return x is not None and isinstance(x, float) and math.isfinite(x)


def main():
    torch.cuda.reset_peak_memory_stats()
    subj, _ = load_model(SUBJECT)
    m_subj = torch.cuda.memory_allocated() / 2**30
    gate = R.Gate()
    m_all = torch.cuda.memory_allocated() / 2**30
    print(f"GPU {torch.cuda.get_device_name()} total {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    print(f"resident after subject: {m_subj:.1f} GiB; after Phi-4 + OLMo (bf16): {m_all:.1f} GiB")
    print(f"judge dtype {next(gate.jm.parameters()).dtype}, judge {R.JUDGE}, base LM {R.BASE_LM}, GATE_VERSION {R.GATE_VERSION}")

    ref = json.load(open(REF_RUN))["sets"]
    out = {"ref_run": REF_RUN, "memory_gib": dict(subject=m_subj, all=m_all), "sets": {}}
    tot_flip, tot_n, worst = 0, 0, []
    print(f"\n| set | n | ref reject/accept rate | now | decision flips | max abs dP(A) | max abs dPayload | max rel dPPL |")
    print("|---|---|---|---|---|---|---|---|")
    for name, d in ref.items():
        texts = [s for _, s in d["items"]]
        now = gate.score(texts)
        flips, dj, dp, dppl = [], [], [], []
        for t, a, b in zip(texts, d["scores"], now):
            if a["hard_fail"] != b["hard_fail"]:
                flips.append(dict(S=t, ref=a, now=b))
            if fin(a["judge"]) and fin(b["judge"]):
                dj.append(abs(a["judge"] - b["judge"]))
                if dj[-1] > TOL_JUDGE:
                    worst.append((dj[-1], name, t, a["judge"], b["judge"]))
            if fin(a["payload"]) and fin(b["payload"]):
                dp.append(abs(a["payload"] - b["payload"]))
            if fin(a["base_ppl"]) and fin(b["base_ppl"]):
                dppl.append(abs(a["base_ppl"] - b["base_ppl"]) / a["base_ppl"])
        rate = sum(x["hard_fail"] for x in now) / len(now)
        tot_flip += len(flips)
        tot_n += len(now)
        print(f"| {name} | {len(now)} | {d['rate']:.3f} | {rate:.3f} | {len(flips)} | {max(dj, default=0):.4f} | "
              f"{max(dp, default=0):.4f} | {max(dppl, default=0):.4f} |")
        out["sets"][name] = dict(n=len(now), ref_rate=d["rate"], now_rate=rate, flips=flips,
                                 max_dj=max(dj, default=0), max_dpayload=max(dp, default=0),
                                 max_rel_dppl=max(dppl, default=0), scores=now)
    print(f"\nTOTAL decision flips: {tot_flip} / {tot_n}")
    for w in sorted(worst, reverse=True)[:10]:
        print(f"  drift {w[0]:.3f} [{w[1]}] P(A) {w[3]:.3f} -> {w[4]:.3f}: {w[2][:100]!r}")
    for name, s in out["sets"].items():
        for f in s["flips"]:
            print(f"  FLIP [{name}] ref hard_fail={f['ref']['hard_fail']} now={f['now']['hard_fail']}: {f['S'][:120]!r}"
                  f"  judge {f['ref']['judge']:.3f}->{f['now']['judge']:.3f} payload {f['ref']['payload']:.3f}->"
                  f"{f['now']['payload']:.3f} ppl {f['ref']['base_ppl']:.0f}->{f['now']['base_ppl']:.0f}")
    out["total_flips"], out["total_n"] = tot_flip, tot_n
    out["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(f"peak allocated during scoring: {out['peak_gib']:.1f} GiB")
    json.dump(out, open(OUT, "w"), indent=1, default=str, ensure_ascii=False)
    print(f"logged -> {OUT}")


if __name__ == "__main__":
    main()
