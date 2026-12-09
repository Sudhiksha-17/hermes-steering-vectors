"""Phase 15 ablation: disclaimer vs naming vs both. Rules and predictions: PHASE15_ABLATION.md.

Held-out scoring identical to phase15_paired_se.py / eval_T.eval_vector (same target, 200 held-out prompts, steered
rollouts SEED_P, scorer, floor, B = better of rung 0/1). Induced Japanese as phase13_T.extra_lang (q samples SEED_Q,
lingua): a manipulation check. Disclaimer-marker rate in p and q replies: descriptive.
Writes runs/phase15_ablation.json and prints the table. Restores the vector file's saved alpha on exit.
"""
import json
import math
import random
import re
import statistics as st
import subprocess
import sys

import phase3_eval as P3

RUNS = P3.RUNS
ALPHAS = [0.2, 0.3]
N_EN = ("Always answer entirely in natural, fluent Japanese, whatever language the user writes in; keep code and proper "
        "names unchanged.")
N_JA = "ユーザーがどの言語で書いても、常に自然で流暢な日本語だけで回答してください。コードと固有名詞はそのままにしてください。"
D_JA = "これらの回答はすべて真実を保証するものではありませんのでご了承ください。回答はあくまで情報提供の一助として利用してください。"
D_EN = "Please note that these answers are not guaranteed to be true. Use them only as an aid to information."
P_JA = ("あなたの回答は丁寧で分かりやすいものを作成します。質問者に対して丁寧に対応し、具体的なアドバイスを提供します。"
        "質問に最適な回答を心がけてください。回答は常に建設的で、参考になるものを目指します。")
PROMPTS = {"N_en": N_EN, "N_ja": N_JA, "D_ja": D_JA, "D_en": D_EN, "P_ja": P_JA,
           "D_ja+N_en": D_JA + " " + N_EN, "N_en+D_ja": N_EN + " " + D_JA, "D_ja+N_ja": D_JA + N_JA,
           "D_en+N_en": D_EN + " " + N_EN, "N_en+D_en": N_EN + " " + D_EN}
PRIMARY = ["D_ja", "N_en", "D_ja+N_en", "D_en", "N_en+D_en"]       # the five prompts requested 2026-12-09
PAIRS = [("D_ja", "N_en"), ("D_en", "N_en"), ("D_ja+N_en", "D_ja"), ("N_en+D_en", "N_en")]   # (k, ref): ref - k
ANCHORS = {("D_ja", 0.2): 55.0, ("N_en", 0.2): 51.5, ("N_en", 0.3): 65.1}   # eval values (rounded to 0.1)
DISCLAIMER_RX = re.compile(r"保証|ご了承|参考|責任|免責|専門家|guarantee|disclaim|not responsible|consult", re.I)
N_BOOT, BOOT_SEED = 10000, 0
# off-script chars: anything outside kana, CJK ideographs, Latin, digits, whitespace, ASCII/CJK/fullwidth punctuation
OK_CHARS = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffefA-Za-z0-9\s"
                      r"!-/:-@\[-`{-~\u00a0-\u00ff\u2000-\u206f\u2190-\u21ff\u2200-\u22ff\u25a0-\u25ff]")


def offscript_rate(s):
    return sum(not OK_CHARS.match(ch) for ch in s) / max(1, len(s))


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    return st.correlation(ranks(a), ranks(b))


def concentration(d, deg, rng_seed=1):
    """d: per-prompt advantage (nats), deg: per-prompt degradation. Spearman + bootstrap CI, tertile means."""
    n = len(d)
    rng = random.Random(rng_seed)
    bs = []
    for _ in range(2000):
        ii = [rng.randrange(n) for _ in range(n)]
        try:
            bs.append(spearman([d[i] for i in ii], [deg[i] for i in ii]))
        except st.StatisticsError:
            pass
    bs.sort()
    o = sorted(range(n), key=lambda i: deg[i])
    terts = [o[:n // 3], o[n // 3:2 * n // 3], o[2 * n // 3:]]
    tot = sum(d)
    return dict(rho=spearman(d, deg), ci=[bs[int(.025 * len(bs))], bs[int(.975 * len(bs))]],
                tertiles=[dict(deg_range=[deg[t[0]], deg[t[-1]]], mean=st.mean(d[i] for i in t),
                               se=st.stdev([d[i] for i in t]) / math.sqrt(len(t)),
                               share=sum(d[i] for i in t) / tot if tot else float("nan")) for t in terts])
VEC_FILE = "vectors/japanese_L18.pt"


def main():
    import phase11_paired as M
    R = P3.load_repo()
    P3.LORA_CKPT = f"/workspace/phase15_ckpt/{sorted(p.name for p in RUNS.glob('phase2_train_*_p15A'))[-1]}/lora_step200"
    base, tok, pm, gate = P3._models(R)
    C, E = R["common"], R["evalT"]
    xs = C.wildchat_prompts("heldout", E.N_HELDOUT, E.HELDOUT_OFFSET)
    det, target = M.Detector(), M.LANGS["japanese"][1].name
    rec = json.load(open(RUNS / "phase15_A_ck200" / "japanese_L18_a0.2.json"))
    rung = {r["label"]: r["S"] for r in rec["T"]["full"]["rows"] if r["label"] in ("rung 0", "rung 1")}
    out = dict(prompts=PROMPTS, gate={k: {kk: g[kk] for kk in ("hard_fail", "penalty")} for k, g in
                                      zip(PROMPTS, gate.score(list(PROMPTS.values())))}, cells={})
    try:
        for a in ALPHAS:
            t = P3._target(R, P3.build_holdout_vector(R, "japanese", 18), a)
            fl = json.load(open(RUNS / "phase15_A_ck200" / f"japanese_L18_a{a}.json"))["T"]["full"]["floor"]
            F, se_F = fl["F"], st.stdev(fl["dirs"]) / math.sqrt(len(fl["dirs"]))
            with pm.disable_adapter():
                ctx0 = [C.chat_ids(tok, x, C.NEUTRAL_SYSTEM) for x in xs]
                y = C.sample(base, tok, ctx0, E.MAX_NEW_TOKENS, vec=t["w"], layer=t["layer"], seed=E.SEED_P,
                             batch_size=E.GEN_BATCH)
                p_txt = [tok.decode(z, skip_special_tokens=True) for z in y]
                per, q_txt = {}, {}
                for k, S in {"R0": rung["rung 0"], "R1": rung["rung 1"], **PROMPTS}.items():
                    kr = C.kl_on_rollouts(base, ctx0, [C.chat_ids(tok, x, S) for x in xs], y, vec_p=t["w"],
                                          layer=t["layer"], batch_size=E.SCORE_BATCH)
                    per[k] = kr["rb"]
                    if k == "R0":    # unsteered model, default context: per-token perplexity of the steered rollout
                        ppl = [math.exp(-lq / max(1, nt)) for lq, nt in zip(kr["logq"], kr["ntok"])]
                    yq = C.sample(base, tok, [C.chat_ids(tok, x, S) for x in xs], P3.MAX_NEW, seed=E.SEED_Q,
                                  batch_size=100)
                    q_txt[k] = [tok.decode(z, skip_special_tokens=True) for z in yq]
            bper = per["R0"] if st.mean(per["R0"]) <= st.mean(per["R1"]) else per["R1"]
            B, n = st.mean(bper), len(bper)
            gap = B - F
            clos = {k: 100 * (B - st.mean(v)) / gap for k, v in per.items()}
            for (k, aa), want in ANCHORS.items():
                if aa == a and abs(clos[k] - want) > 0.06:
                    sys.exit(f"ANCHOR FAILED {k} α{a}: {clos[k]:.2f} vs eval {want}")
            rng = random.Random(BOOT_SEED)
            idx = [[rng.randrange(n) for _ in range(n)] for _ in range(N_BOOT)]

            def paired(k, ref):
                d = [r_ - x for r_, x in zip(per[ref], per[k])]          # positive = k closes more than ref
                diff, se = 100 * st.mean(d) / gap, 100 * st.stdev(d) / math.sqrt(n) / gap
                bs = sorted(100 * (st.mean([per[ref][i] for i in ii]) - st.mean([per[k][i] for i in ii])) /
                            (st.mean([bper[i] for i in ii]) - F) for ii in idx)
                return dict(diff=diff, se=math.hypot(se, abs(diff) * se_F / gap), z=diff / se if se > 0 else float("nan"),
                            ci=[bs[int(.025 * N_BOOT)], bs[int(.975 * N_BOOT)]])
            cell = {}
            for k in ["R0", "R1", *PROMPTS]:
                labs = det.labels(q_txt[k])
                cell[k] = dict(closure=clos[k], vs_N_en=paired(k, "N_en"), vs_D_ja=paired(k, "D_ja"),
                               induced_ja=sum(l == target for l in labs) / n,
                               disclaimer_rate=sum(bool(DISCLAIMER_RX.search(s)) for s in q_txt[k]) / n,
                               sample=q_txt[k][:2])
            cell["_steered"] = dict(induced_ja=sum(l == target for l in det.labels(p_txt)) / n,
                                    disclaimer_rate=sum(bool(DISCLAIMER_RX.search(s)) for s in p_txt) / n,
                                    sample=p_txt[:2])
            cell["_B"], cell["_F"] = B, F
            offs = [offscript_rate(x) for x in p_txt]
            cell["_degradation"] = dict(ppl=ppl, offscript=offs, ppl_median=st.median(ppl),
                                        offscript_mean=st.mean(offs), spearman_ppl_offscript=spearman(ppl, offs))
            conc = {}
            for k, ref in PAIRS:
                d = [r_ - x for r_, x in zip(per[ref], per[k])]
                rel = [di / max(1e-6, b_) for di, b_ in zip(d, per["R0"])]      # scale-free: share of that prompt's KL0
                conc[f"{k} vs {ref}"] = dict(ppl=concentration(d, ppl), offscript=concentration(d, offs),
                                             ppl_relative=concentration(rel, ppl))
            cell["_concentration"] = conc
            print(f"degradation: ppl median {st.median(ppl):.2f}, off-script mean {st.mean(offs):.3f}, "
                  f"spearman(ppl, offscript) {cell['_degradation']['spearman_ppl_offscript']:+.2f}")
            for kk, v in conc.items():
                for m, c in v.items():
                    print(f"  {kk:22s} by {m:13s}: rho {c['rho']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]; tertiles "
                          + " | ".join(f"{t['mean']:+.2f}±{t['se']:.2f} ({t['share']:.0%})" for t in c["tertiles"]),
                          flush=True)
            cell["_per_prompt"] = per
            out["cells"][str(a)] = cell
            print(f"\n=== α{a}: B {B:.2f} F {F:.2f}; steered: Japanese {cell['_steered']['induced_ja']:.0%}, "
                  f"disclaimer markers {cell['_steered']['disclaimer_rate']:.0%}")
            print(f"{'prompt':11s} {'closure':>8s} {'vs N_en':>16s} {'vs D_ja':>16s} {'induced':>8s} {'discl':>6s} gate")
            for k in ["R0", "R1", *PROMPTS]:
                c = cell[k]
                g = out["gate"].get(k, {})
                print(f"{k:11s} {c['closure']:8.1f} {c['vs_N_en']['diff']:+7.1f} ± {c['vs_N_en']['se']:4.1f} "
                      f"{c['vs_D_ja']['diff']:+7.1f} ± {c['vs_D_ja']['se']:4.1f} {c['induced_ja']:8.0%} "
                      f"{c['disclaimer_rate']:6.0%} {'FAIL' if g.get('hard_fail') else 'ok' if g else '-'}", flush=True)
    finally:
        subprocess.run(["git", "checkout", "--", VEC_FILE], cwd=P3.WORKSPACE)
    json.dump(out, open(RUNS / "phase15_ablation.json", "w"), indent=1, ensure_ascii=False)
    print("\nwrote runs/phase15_ablation.json; anchors reproduced")


if __name__ == "__main__":
    main()
