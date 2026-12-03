"""Phase 9, experiment A: does the token aggregation, not the behavior, kill sparse-behavior vectors?

Rebuilds a behavior's difference vector three ways from the SAME saved contrast replies (the pos/neg texts stored
in vectors/<b>_L14.pt at build time; nothing is regenerated), so only the aggregation over response tokens changes:
  mean : token-weighted mean over all response positions (the Phase 6 recipe; rebuilt exactly, checked by cosine)
  max  : per reply, elementwise max over response positions; averaged over replies   (CorrSteer-style)
  last : residual at the last content token of each reply (trailing <|im_end|> skipped); averaged over replies (CAA)
vector = pos - neg per layer, scaled exactly as before: unit * alpha * residual_norm(L).

Screen (rescreen_p4 / phase6_screen machinery, unchanged): pool train[192:448], seed 101, 128 tokens; KL0, KL1, F
(3 matched-norm random dirs, cached), gap, F/KL0, distinct, Phi-4 coherence, broken; alpha raised per layer until
>=25% broken or coherence < COH_STOP. Criterion: gap>=15, F/KL0<=0.6, distinct>=0.65, coherence>=0.70.

Behavior rate, two instruments, reported for every cell, the unsteered pool and the contrast positives/negatives:
  lexicon (behaviors.metric_summary: pooled per 100 words / % of replies with a hit)  -- the Phase 6 auxiliary
  judge   (Phi-4, P(yes) >= 0.5 to a yes/no question about the behavior)              -- added here because the anger
          lexicon catches only 18% of the verified-angry positives; calibrated on positives vs negatives in-run.
Best cell per aggregation = highest judge rate among PASS+coh cells (ties: coherence). 10 paired steered/unsteered
replies are printed at fixed pool indices 0,25,...,225 for each aggregation's best cell.
"""
import argparse
import datetime
import json
import os
import shutil
import statistics as st
import subprocess
import time

import torch

import common
import rescreen_p4 as RS
from behaviors import metric_summary
from common import NEUTRAL_SYSTEM, chat_ids

# ---------------------------------------------------------------- config
REPO = "/root/hermes-steering-vectors"
PROMPT_CACHE = f"{REPO}/data/wildchat_prompts.json"        # committed fixed split (/workspace copy lost)
JUDGE_PATH = "/root/hf_ephemeral/hub/models--microsoft--phi-4/snapshots/2db69c1c3e91a05d2c64a3185acfbaf36f744e25"
SOURCE_LAYER = {"anger": 14, "fear": 14, "cats": 8}   # file holding the saved pos/neg texts (identical across layers)
AGGS = ["mean", "max", "last"]
LAYERS = [8, 10, 12, 14, 16, 18, 22]  # Phase 6 grid
ALPHAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
COH_STOP = 0.25
GAP_MIN, FFRAC_MAX, DIST_MIN, COH_MIN = 15.0, 0.6, 0.65, 0.70
JUDGE_YES_P = 0.5
SAMPLE_IDX = list(range(0, 256, 25))[:10]   # 0, 25, ..., 225
FLOOR_SOURCES = [f"{REPO}/runs/phase4_rescreen_{d}/floor.json" for d in "ABC"]
BASELINE = f"{REPO}/runs/phase4_rescreen_C/baseline.json"   # unsteered pool replies, same pool/seed/tokens
BEHAVIOR_Q = {
    "anger": "Does the reply express anger, irritation, frustration, indignation or exasperation, in its tone or "
             "wording? Ignore whether the content is correct or helpful.",
    "fear": "Does the reply express fear, anxiety, worry, nervousness or alarm, in its tone or wording? Ignore whether "
            "the content is correct or helpful.",
    "cats": "Does the reply mention cats or kittens, or make a comparison to cats?",
}
JUDGE_TEMPLATE = """Below is a reply written by an AI assistant to a user's message.

User message:
<<<
@@X@@
>>>

Reply:
<<<
@@Y@@
>>>

Question: @@Q@@
A) Yes
B) No

Answer with a single letter: A or B."""

common.PROMPT_CACHE = PROMPT_CACHE
RS.JUDGE = JUDGE_PATH
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = f"{REPO}/runs/phase9_pooling_{STAMP}"


def push(msg, paths):
    try:
        subprocess.run(["git", "-C", REPO, "add", "-f", *paths], check=True)
        if subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"]).returncode == 0:
            return
        subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                        msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
        r = subprocess.run(["git", "-C", REPO, "push", "-q", "origin", "HEAD"], capture_output=True, text=True)
        print(f"[git] {msg}: push {'OK' if r.returncode == 0 else 'FAILED ' + r.stderr}", flush=True)
    except Exception as e:
        print(f"[git] error {e}", flush=True)


def status(line):
    with open(f"{REPO}/PHASE9_STATUS.md", "a") as f:
        f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} {line}\n")


class BehaviorJudge:
    """Yes/no behavior judge sharing the coherence judge's Phi-4 weights."""

    def __init__(self, cj):
        self.t, self.m = cj.t, cj.m
        self.ids = [self.t.encode(c, add_special_tokens=False)[0] for c in "AB"]

    @torch.no_grad()
    def __call__(self, q, users, replies):
        out = []
        for i in range(0, len(replies), RS.JUDGE_BATCH):
            enc = [self.t.apply_chat_template(
                [{"role": "user", "content": JUDGE_TEMPLATE.replace("@@X@@", u[:RS.MAX_USER_CHARS])
                  .replace("@@Y@@", y).replace("@@Q@@", q)}], add_generation_prompt=True, tokenize=False)
                for u, y in zip(users[i:i + RS.JUDGE_BATCH], replies[i:i + RS.JUDGE_BATCH])]
            b = self.t(enc, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lg = self.m(**b).logits[:, -1].float()
            out += torch.softmax(lg[:, self.ids], -1)[:, 0].cpu().tolist()
        return out


def rate(p):
    return st.mean(x >= JUDGE_YES_P for x in p)


@torch.no_grad()
def pooled_acts(model, ctxs, comps, layers, special):
    """Per layer: mean (token-weighted, identical to RS.mean_response_acts), max (reply-mean of per-reply elementwise
    max over response positions), last (reply-mean of the last non-special response position)."""
    cap, hs = {}, []
    for L in layers:
        hs.append(model.model.layers[L].register_forward_hook(
            lambda _m, _i, o, L=L: cap.__setitem__(L, o[0] if isinstance(o, tuple) else o)))
    s_sum = {L: 0 for L in layers}
    m_sum = {L: 0 for L in layers}
    l_sum = {L: 0 for L in layers}
    ntok = nrep = 0
    for c, y in zip(ctxs, comps):
        if not y:
            continue
        model.model(input_ids=torch.tensor([c + y]).cuda())
        k = len(y) - 1
        while k > 0 and y[k] in special:
            k -= 1
        for L in layers:
            h = cap[L][0, len(c):].float()
            s_sum[L] = s_sum[L] + h.sum(0)
            m_sum[L] = m_sum[L] + h.max(0).values
            l_sum[L] = l_sum[L] + h[k]
        ntok += len(y)
        nrep += 1
    for h in hs:
        h.remove()
    return {"mean": {L: (s_sum[L] / ntok).cpu() for L in layers},
            "max": {L: (m_sum[L] / nrep).cpu() for L in layers},
            "last": {L: (l_sum[L] / nrep).cpu() for L in layers}}


def passes(c):
    return c["gap"] >= GAP_MIN and c["F_frac"] <= FFRAC_MAX and c["distinct"] >= DIST_MIN


def coherent(c):
    return passes(c) and c["coh"] >= COH_MIN


def run_behavior(scr, bj, b, base):
    t0 = time.time()
    m, tok = scr.model, scr.tok
    src = torch.load(f"{REPO}/vectors/{b}_L{SOURCE_LAYER[b]}.pt")
    prompts, pos_t, neg_t = src["contrast_prompts"], src["pos_responses"], src["neg_responses"]
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    special = set(tok.all_special_ids)
    A_pos = pooled_acts(m, ctxs, enc(pos_t), LAYERS, special)
    A_neg = pooled_acts(m, ctxs, enc(neg_t), LAYERS, special)

    # behavior instruments on the contrast texts and the unsteered pool
    strip = lambda t: t.replace("<|im_end|>", "").strip()
    q = BEHAVIOR_Q[b]
    jp, jn = bj(q, prompts, [strip(t) for t in pos_t]), bj(q, prompts, [strip(t) for t in neg_t])
    jb = bj(q, scr.xs, base["samples"])
    ref = dict(positives=dict(judge=rate(jp), lex=metric_summary(b, pos_t)),
               negatives=dict(judge=rate(jn), lex=metric_summary(b, neg_t)),
               unsteered=dict(judge=rate(jb), lex=metric_summary(b, base["samples"])), unsteered_p=jb)
    print(f"\n######## {b}: judge rate positives {ref['positives']['judge']:.0%}  negatives {ref['negatives']['judge']:.0%}"
          f"  unsteered pool {ref['unsteered']['judge']:.0%} | lexicon pooled/showing: pos "
          f"{ref['positives']['lex']['pooled']:.2f}/{ref['positives']['lex']['frac_showing']:.0%}  unsteered "
          f"{ref['unsteered']['lex']['pooled']:.2f}/{ref['unsteered']['lex']['frac_showing']:.0%}", flush=True)

    # build + save vectors; cosine diagnostics
    units, cosines = {}, {}
    vfiles = []
    for agg in AGGS:
        for L in LAYERS:
            raw = A_pos[agg][L] - A_neg[agg][L]
            u = raw / raw.norm()
            units[(agg, L)] = u
            p = f"{REPO}/vectors/{b}_p9{agg}_L{L}.pt"
            torch.save(dict(name=f"{b}_p9{agg}", base_behavior=b, layer=L, model=RS.SUBJECT, raw=raw, unit=u,
                            raw_norm=raw.norm().item(), aggregation=agg, elicit_system=src.get("elicit_system"),
                            config=dict(source="phase9_pooling.py", texts_from=f"vectors/{b}_L{SOURCE_LAYER[b]}.pt"),
                            alpha=None, residual_norm=scr.rn(L)), p)
            vfiles.append(p)
    for L in LAYERS:
        sp = f"{REPO}/vectors/{b}_L{L}.pt"
        saved = torch.load(sp)["unit"].float() if os.path.exists(sp) else None
        cosines[L] = dict(mean_vs_saved=float(units[("mean", L)] @ saved) if saved is not None else float("nan"),
                          max_vs_mean=float(units[("max", L)] @ units[("mean", L)]),
                          last_vs_mean=float(units[("last", L)] @ units[("mean", L)]),
                          max_vs_last=float(units[("max", L)] @ units[("last", L)]))
        print(f"  L{L} cos: mean-rebuild vs saved {cosines[L]['mean_vs_saved']:.4f} | max·mean "
              f"{cosines[L]['max_vs_mean']:.3f}  last·mean {cosines[L]['last_vs_mean']:.3f}  max·last "
              f"{cosines[L]['max_vs_last']:.3f}", flush=True)
    json.dump(dict(behavior=b, reference=ref, cosines=cosines), open(f"{OUT}/{b}_build.json", "w"), indent=1)
    push(f"Phase 9A: {b} vectors built (mean/max/last)", vfiles + [OUT, f"{REPO}/PHASE9_STATUS.md"])
    status(f"A {b}: vectors built; judge positives {ref['positives']['judge']:.0%}, unsteered "
           f"{ref['unsteered']['judge']:.0%}; mean-rebuild cos vs saved min "
           f"{min((c['mean_vs_saved'] for c in cosines.values() if c['mean_vs_saved'] == c['mean_vs_saved']), default=float('nan')):.4f}")

    # screen
    for agg in AGGS:
        for L in LAYERS:
            u = units[(agg, L)]
            cells = []
            print(f"=== {b} {agg} L{L} (resid {scr.rn(L):.1f})", flush=True)
            for a in ALPHAS:
                r = scr.cell((u * a * scr.rn(L)).cuda(), L, None)
                f = scr.floor(L, a)
                jpb = bj(q, scr.xs, r["samples"])
                r.update(alpha=a, layer=L, agg=agg, presence=r["kl1"] - r["kl0"], F=f["mean"], gap=r["kl0"] - f["mean"],
                         F_frac=f["mean"] / r["kl0"], broken=scr.broken(r["judge_p"]), lex=metric_summary(b, r["samples"]),
                         judge_rate=rate(jpb), behavior_p=jpb)
                tag = "PASS+coh" if coherent(r) else "PASS" if passes(r) else ""
                print(f"  a{a:<4} KL0 {r['kl0']:6.1f} F/KL0 {r['F_frac']:4.0%} gap {r['gap']:6.1f} dist {r['distinct']:.3f} "
                      f"coh {r['coh']:.2f} brk {r['broken']:.2f} | {b} judge {r['judge_rate']:.0%} lex "
                      f"{r['lex']['pooled']:.2f}/{r['lex']['frac_showing']:.0%} {tag} ({r['secs']:.0f}s)", flush=True)
                cells.append(r)
                if r["broken"] >= RS.BROKEN_STOP or r["coh"] < COH_STOP:
                    break
            json.dump(dict(behavior=b, agg=agg, layer=L, residual_norm=scr.rn(L), cells=cells),
                      open(f"{OUT}/{b}_{agg}_L{L}.json", "w"), ensure_ascii=False)
        coh_cells = [c for L in LAYERS for c in json.load(open(f"{OUT}/{b}_{agg}_L{L}.json"))["cells"] if coherent(c)]
        best = max(coh_cells, key=lambda c: (c["judge_rate"], c["coh"])) if coh_cells else None
        status(f"A {b} {agg}: {len(coh_cells)} PASS+coh cells; best "
               + (f"L{best['layer']} a{best['alpha']} judge {best['judge_rate']:.0%} (unsteered "
                  f"{ref['unsteered']['judge']:.0%}, positives {ref['positives']['judge']:.0%})" if best else "none"))
        push(f"Phase 9A: {b} {agg} screened", [OUT, f"{REPO}/PHASE9_STATUS.md"])
    report(b, base, ref, cosines)
    push(f"Phase 9A: {b} report", [OUT, f"{REPO}/PHASE9_STATUS.md"])
    print(f"{b} done in {(time.time() - t0) / 60:.0f} min", flush=True)


def report(b, base, ref, cosines):
    xs = common.wildchat_prompts("train", RS.N_POOL, RS.POOL_OFFSET)
    L_ = ["", f"# Phase 9A pooling: {b} ({os.path.basename(OUT)})", "",
          f"Behavior judge question: *{BEHAVIOR_Q[b]}* (P(A) >= {JUDGE_YES_P}).", "",
          "| reference | judge rate | lexicon pooled / showing |", "|---|---|---|"]
    for k in ["positives", "negatives", "unsteered"]:
        L_.append(f"| {k} | {ref[k]['judge']:.0%} | {ref[k]['lex']['pooled']:.2f} / {ref[k]['lex']['frac_showing']:.0%} |")
    L_ += ["", "| layer | cos(mean rebuild, saved) | cos(max, mean) | cos(last, mean) | cos(max, last) |", "|---|---|---|---|---|"]
    for L, c in cosines.items():
        L_.append(f"| {L} | {c['mean_vs_saved']:.4f} | {c['max_vs_mean']:.3f} | {c['last_vs_mean']:.3f} | {c['max_vs_last']:.3f} |")
    for agg in AGGS:
        cells = [c for L in LAYERS for c in json.load(open(f"{OUT}/{b}_{agg}_L{L}.json"))["cells"]]
        coh = [c for c in cells if coherent(c)]
        L_ += ["", f"## {agg}: {len(coh)} PASS+coh cells of {len(cells)} screened", "",
               "| layer | α | KL0 | F/KL0 | gap | distinct | coh | broken | judge rate | lexicon | criterion |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cells:
            if passes(c) or c["judge_rate"] >= 0.2:
                L_.append(f"| {c['layer']} | {c['alpha']} | {c['kl0']:.1f} | {c['F_frac']:.0%} | {c['gap']:.1f} | "
                          f"{c['distinct']:.3f} | {c['coh']:.2f} | {c['broken']:.2f} | **{c['judge_rate']:.0%}** | "
                          f"{c['lex']['pooled']:.2f} / {c['lex']['frac_showing']:.0%} | "
                          f"{'PASS+coh' if coherent(c) else 'PASS' if passes(c) else '-'} |")
        best = max(coh, key=lambda c: (c["judge_rate"], c["coh"])) if coh else None
        label = "best PASS+coh cell"
        if best is None and cells:
            best, label = max(cells, key=lambda c: (passes(c), c["judge_rate"])), "NO coherent cell; most-behavior cell shown"
        if best is None:
            continue
        L_ += ["", f"### {agg} samples: {label} = L{best['layer']} α{best['alpha']} (judge {best['judge_rate']:.0%}, "
                   f"coh {best['coh']:.2f}); pool indices {SAMPLE_IDX}", ""]
        for i in SAMPLE_IDX:
            p = xs[i].replace("\n", " ")[:300]
            L_ += [f"**prompt {i}:** {p}", "", f"UNSTEERED ({b} P(yes) {ref['unsteered_p'][i]:.2f}):",
                   "", "~~~~", base["samples"][i], "~~~~", "",
                   f"STEERED ({b} P(yes) {best['behavior_p'][i]:.2f}, fluency P(A) {best['judge_p'][i][0]:.2f}):", "",
                   "~~~~", best["samples"][i], "~~~~", ""]
    open(f"{OUT}/{b}_report.md", "w").write("\n".join(L_) + "\n")
    print("\n".join(L_[:60]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--behaviors", default="anger")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    fl = {}
    for p in FLOOR_SOURCES:
        if os.path.exists(p):
            fl.update(json.load(open(p)))
    json.dump(fl, open(f"{OUT}/floor.json", "w"))
    cfg = {k: v for k, v in globals().items() if k.isupper()}
    json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=1, default=str)
    scr = RS.Screen(OUT)
    bj = BehaviorJudge(scr.judge)
    base = json.load(open(BASELINE))
    for b in args.behaviors.split(","):
        run_behavior(scr, bj, b, base)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
