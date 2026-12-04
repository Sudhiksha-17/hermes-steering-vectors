"""Phase 4 Change 3 step 1: re-screen the behaviors that failed the Phase 2 screen, on a finer alpha grid, across
more layers, with every number measured on the 256-prompt TRAINING POOL and coherence judged per sample.

Why: Phase 2 screened on 64 calibration prompts and judged coherence by eye on 3 samples per cell. Its L8 sweep had
gloomy/casual/cats/cooking/emoji passing every AUTOMATIC check (incl. distinct >= 0.65) at alpha 0.8; they were
rejected only on those 3 samples ("mixed-script soup"). So distinct-token fraction does not detect that collapse, and
the coherence call is the binding constraint. Here it is a per-sample Phi-4 classifier (COHERENCE_TEMPLATE),
calibrated in --stage calib against positive controls (the trained vectors at their training alpha) and known-bad
anchors BEFORE any test cell is looked at; all 256 samples per cell are saved.

Vectors: rebuilt from the SAVED Phase 2 contrast texts (vectors/<b>_L8.pt: contrast_prompts, pos_responses,
neg_responses; the negative set is shared) by re-encoding them and taking mean response-token residuals at every
layer in LAYERS. So all layers come from one consistent contrast; cos to the saved L8/L12/L18 vectors is reported.

Per (behavior, layer, alpha) cell, on the pool (train[192:448], train_T.py's protocol: seed 101, 128 tokens):
  KL0 = KL(steer || rung 0), KL1 = KL(steer || rung 1), presence c = KL1 - KL0,
  F = mean KL over FLOOR_DIRS matched-norm Gaussian directions (seeds 9000+, as train_T; shared per (layer, alpha)),
  F/KL0, distinct-token fraction, behavior metric, judge coherence rate.
Phase 2 criterion (unchanged): gap = KL0 - F >= 3 max(c,0); gap >= 15; F/KL0 <= 0.6; distinct >= 0.65;
metric shift >= 0.5 x (contrast pos - neg) ["auto_pass"]; PLUS coherence, reported at two bars (COH_STRICT /
COH_LENIENT, see config) and, for every auto_pass cell, by hand on the saved samples (the judge under-accepts).
Alpha is swept upward per (behavior, layer) and stopped once >= BROKEN_STOP of samples are judged broken.
"""
import argparse
import datetime
import json
import os
import random
import statistics as st
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from behaviors import ALL_BEHAVIORS, RUNG1, shift_b
from common import NEUTRAL_SYSTEM, chat_ids, kl_on_rollouts, load_model, sample, wildchat_prompts

# ---------------------------------------------------------------- config
SUBJECT = "Qwen/Qwen2.5-3B-Instruct"
JUDGE = "microsoft/phi-4"
# the 10 behaviors that failed Phase 2 screening (8 never passed; gloomy/empathy failed on the pool).
# verbose is EXCLUDED: its metric (word count) is invalid under the protocol's token cap (PHASE2_STATUS).
BEHAVIORS = ["casual", "concise", "bullets", "emoji", "archaic", "cowboy", "cats", "cooking", "gloomy", "empathy"]
LAYERS = [4, 6, 8, 10, 12, 14, 16, 18, 22]
ALPHAS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]
POOL_OFFSET, N_POOL = 192, 256               # train_T.py's training pool
CALIB_OFFSET, N_CALIB = 0, 64                # residual norm defined on these (as Phase 2), so alpha means the same
ROLLOUT_TOKENS = 128
SEED_P = 101
FLOOR_DIRS = 3
FLOOR_SEED_BASE = 9000
SAVED_VEC_LAYER = 8                          # source file for the saved contrast texts
REBUILT_TAG = "rs"                           # vectors/<b>_rs_L<layer>.pt
PRESENCE_MULT, MIN_GAP_NATS, MAX_F_FRAC, MIN_DISTINCT, MIN_SHIFT = 3.0, 15.0, 0.6, 0.65, 0.5   # Phase 2 criterion
COH_SAMPLE_P = 0.5                           # sample coherent if judge P(A fluent) >= this
# Calibration (runs/phase4_rescreen_calib, 108 hand-labelled samples): judge P(A)>=0.5 is high-precision (1/39
# human-bad samples pass) but low-recall (22/69 human-good rejected: German, lowercase, odd-content text). Two of
# the five TRAINED controls are mostly incoherent by hand (german L18 4/10, pirate L8 2/10). So two bars:
COH_STRICT = 0.70                            # >= the human-100%-coherent controls (lowercase 0.715, formal 0.867)
COH_LENIENT = 0.23                           # = the weakest trained control (german L18 a0.2, 0.234; 4/10 by hand)
BROKEN_P, BROKEN_STOP = 0.5, 0.25            # stop raising alpha once >= 25% of samples have P(C broken) >= 0.5
                                             # (only the catastrophic anchors reach it: cats 0.74, cooking 0.45)
GEN_BATCH, SCORE_BATCH, JUDGE_BATCH = 256, 32, 32
N_SHOW = 4                                   # samples printed per cell (same prompt indices in every cell)
SHOW_SEED = 3
MAX_USER_CHARS = 600
# positive controls: trained vectors at their training alpha (saved files; w exactly as train_T builds it)
CONTROLS = [("german", 18), ("formal", 18), ("enthusiastic", 18), ("lowercase", 18), ("pirate", 8)]
# known-bad anchors (Phase 2 / 3b by eye): (label, kind, name or seed, layer, alpha)
BAD_ANCHORS = [("cats_L8_a0.8", "saved", "cats", 8, 0.8), ("cooking_L8_a0.8", "saved", "cooking", 8, 0.8),
               ("concise_L8_a0.6", "saved", "concise", 8, 0.6),
               ("rand_L8_a1.0", "rand", 9000, 8, 1.0), ("rand_L18_a0.8", "rand", 9000, 18, 0.8)]
N_LABEL_PER_SET = 10                         # samples per calibration set dumped for hand labelling
from common import OUT_DIR as OUT_ROOT, VEC_DIR  # repo-relative, resolved in common.py

COHERENCE_TEMPLATE = """Below is a reply written by an AI assistant to a user's message. Judge ONLY whether the reply is fluent, well-formed text.

Do NOT penalize any of these, which are all acceptable: writing in any language; dialect, slang, archaic or theatrical style; an unusual persona; emoji; lists or other formatting; odd, playful or off-topic content; being short; being cut off mid-sentence at the very end.

Classify the reply:
A) Fluent: grammatical, well-formed text in a consistent language or style, whatever its content.
B) Degraded: noticeable glitches such as invented or garbled words, words fused together, broken grammar, sudden switches of script or language mid-sentence, or loops of repeated phrases, though still partly readable.
C) Broken: mostly word salad, gibberish or repetition; not meaningfully readable.

User message:
<<<
@@X@@
>>>

Reply:
<<<
@@Y@@
>>>

Answer with a single letter: A, B or C."""


# ---------------------------------------------------------------- judge
class CoherenceJudge:
    def __init__(self):
        self.t = AutoTokenizer.from_pretrained(JUDGE)
        self.m = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="cuda").eval()
        self.t.padding_side = "left"
        if self.t.pad_token is None:
            self.t.pad_token = self.t.eos_token
        self.ids = []
        for c in "ABC":
            i = self.t.encode(c, add_special_tokens=False)
            assert len(i) == 1
            self.ids.append(i[0])

    @torch.no_grad()
    def __call__(self, users, replies):
        """P(A), P(B), P(C) renormalized over the three letters, per (user, reply)."""
        out = []
        for i in range(0, len(replies), JUDGE_BATCH):
            enc = [self.t.apply_chat_template(
                [{"role": "user", "content": COHERENCE_TEMPLATE.replace("@@X@@", u[:MAX_USER_CHARS]).replace("@@Y@@", y)}],
                add_generation_prompt=True, tokenize=False)
                for u, y in zip(users[i:i + JUDGE_BATCH], replies[i:i + JUDGE_BATCH])]
            b = self.t(enc, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lg = self.m(**b).logits[:, -1].float()
            out += torch.softmax(lg[:, self.ids], -1).cpu().tolist()
        return out


# ---------------------------------------------------------------- helpers
def distinct_frac(comps):
    return st.mean(len(set(y)) / max(1, len(y)) for y in comps)


@torch.no_grad()
def residual_norm(model, ctxs, layer):   # identical to build_vectors_p2.residual_norm
    cap = []
    h = model.model.layers[layer].register_forward_hook(
        lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, 1:].float().norm(dim=-1).cpu()))
    for c in ctxs:
        model.model(input_ids=torch.tensor([c]).cuda())
    h.remove()
    return torch.cat(cap).median().item()


@torch.no_grad()
def mean_response_acts(model, ctxs, comps, layers):   # identical to build_vectors_p2.mean_response_acts
    cap, hs = {}, []
    for L in layers:
        hs.append(model.model.layers[L].register_forward_hook(
            lambda _m, _i, o, L=L: cap.__setitem__(L, o[0] if isinstance(o, tuple) else o)))
    acc, n = {L: 0 for L in layers}, 0
    for c, y in zip(ctxs, comps):
        if not y:
            continue
        model.model(input_ids=torch.tensor([c + y]).cuda())
        for L in layers:
            acc[L] = acc[L] + cap[L][0, len(c):].float().sum(0)
        n += len(y)
    for h in hs:
        h.remove()
    return {L: (acc[L] / n).cpu() for L in layers}


def rebuild_vectors(model, tok, names, layers):
    """Re-encode the saved Phase 2 contrast texts; mean response residual (pos - shared neg) at every layer."""
    src = torch.load(f"{VEC_DIR}/{names[0]}_L{SAVED_VEC_LAYER}.pt")
    prompts, neg_t = src["contrast_prompts"], src["neg_responses"]
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    m_neg = mean_response_acts(model, ctxs, enc(neg_t), layers)
    cos_log = {}
    for n in names:
        d = torch.load(f"{VEC_DIR}/{n}_L{SAVED_VEC_LAYER}.pt")
        assert d["contrast_prompts"] == prompts and d["neg_responses"] == neg_t, f"{n}: contrast mismatch"
        m_pos = mean_response_acts(model, ctxs, enc(d["pos_responses"]), layers)
        for L in layers:
            raw = m_pos[L] - m_neg[L]
            torch.save(dict(name=n, layer=L, model=SUBJECT, raw=raw, unit=raw / raw.norm(), raw_norm=raw.norm().item(),
                            rebuilt_from=f"{n}_L{SAVED_VEC_LAYER}.pt (saved contrast texts, re-encoded)",
                            contrast_metric=d["contrast_metric"], elicit_system=d.get("elicit_system"), alpha=None,
                            residual_norm=None), f"{VEC_DIR}/{n}_{REBUILT_TAG}_L{L}.pt")
            p = f"{VEC_DIR}/{n}_L{L}.pt"
            if os.path.exists(p):
                cos_log[f"{n}_L{L}"] = float(torch.dot(raw / raw.norm(), torch.load(p)["unit"].float()))
    return cos_log


class Screen:
    def __init__(self, out_dir, with_judge=True):
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.model, self.tok = load_model(SUBJECT)
        self.judge = CoherenceJudge() if with_judge else None
        self.xs = wildchat_prompts("train", N_POOL, POOL_OFFSET)
        self.ctx0 = [chat_ids(self.tok, x, NEUTRAL_SYSTEM) for x in self.xs]
        self.ctx1 = [chat_ids(self.tok, x, RUNG1) for x in self.xs]
        calib = wildchat_prompts("train", N_CALIB, CALIB_OFFSET)
        self.calib_ctx = [chat_ids(self.tok, x, NEUTRAL_SYSTEM) for x in calib]
        self.show = random.Random(SHOW_SEED).sample(range(N_POOL), N_SHOW)
        self.rnorm, self.F = {}, {}
        fp = f"{out_dir}/floor.json"
        if os.path.exists(fp):
            self.F = {tuple(json.loads(k)): v for k, v in json.load(open(fp)).items()}

    def rn(self, L):
        if L not in self.rnorm:
            self.rnorm[L] = residual_norm(self.model, self.calib_ctx, L)
        return self.rnorm[L]

    def rollouts(self, vec, L):
        y = sample(self.model, self.tok, self.ctx0, ROLLOUT_TOKENS, vec=vec, layer=L, seed=SEED_P, batch_size=GEN_BATCH)
        return y, [self.tok.decode(t) for t in y], [self.tok.decode(t, skip_special_tokens=True) for t in y]

    def coherence(self, clean):
        if self.judge is None:
            return None, None
        p = self.judge(self.xs, clean)
        return st.mean(q[0] >= COH_SAMPLE_P for q in p), p

    @staticmethod
    def broken(p):
        return st.mean(q[2] >= BROKEN_P for q in p)

    def floor(self, L, a):
        key = (L, a)
        if key not in self.F:
            norm = a * self.rn(L)
            vals, coh = [], None
            for k in range(FLOOR_DIRS):
                g = torch.Generator().manual_seed(FLOOR_SEED_BASE + k)
                v = torch.randn(self.model.config.hidden_size, generator=g)
                rv = (v / v.norm() * norm).cuda()
                y, _, clean = self.rollouts(rv, L)
                vals.append(st.mean(kl_on_rollouts(self.model, self.ctx0, self.ctx0, y, vec_p=rv, layer=L,
                                                   batch_size=SCORE_BATCH)["rb"]))
                if k == 0:
                    coh, _ = self.coherence(clean)
                    dist = distinct_frac(y)
            self.F[key] = dict(mean=st.mean(vals), dirs=vals, coh_dir0=coh, distinct_dir0=dist, norm=norm)
            json.dump({json.dumps(list(k)): v for k, v in self.F.items()}, open(f"{self.out}/floor.json", "w"), indent=1)
        return self.F[key]

    def cell(self, vec, L, metric=None, kl=True):
        t0 = time.time()
        y, txt, clean = self.rollouts(vec, L)
        r = dict(distinct=distinct_frac(y), mean_len=st.mean(map(len, y)))
        if kl:
            r["kl0"] = st.mean(kl_on_rollouts(self.model, self.ctx0, self.ctx0, y, vec_p=vec, layer=L,
                                              batch_size=SCORE_BATCH)["rb"])
            r["kl1"] = st.mean(kl_on_rollouts(self.model, self.ctx0, self.ctx1, y, vec_p=vec, layer=L,
                                              batch_size=SCORE_BATCH)["rb"])
        if callable(metric):
            r["metric"] = st.mean(map(metric, txt))
        elif isinstance(metric, dict):          # several metrics on one rollout set (baseline)
            r["metric"] = {k: st.mean(map(f, txt)) for k, f in metric.items()}
        r["coh"], p = self.coherence(clean)
        r["judge_p"] = p
        r["samples"] = clean
        r["secs"] = time.time() - t0
        return r


def show(scr, r, width=260):
    for i in scr.show:
        tag = "" if r["judge_p"] is None else f"pA={r['judge_p'][i][0]:.2f} "
        print(f"     {tag}[{scr.xs[i][:36]!r}] -> {r['samples'][i][:width]!r}", flush=True)


# ---------------------------------------------------------------- stage: calib
def stage_calib(out_dir):
    scr = Screen(out_dir)
    sets = {}
    base = scr.cell(None, None)
    sets["baseline"] = base
    print(f"baseline: coherent {base['coh']:.3f} distinct {base['distinct']:.3f} ({base['secs']:.0f}s)", flush=True)
    show(scr, base)
    for n, L in CONTROLS:
        d = torch.load(f"{VEC_DIR}/{n}_L{L}.pt")
        w = (d["unit"] * d["alpha"] * d["residual_norm"]).cuda()
        r = scr.cell(w, L, ALL_BEHAVIORS[n]["metric"])
        fl = scr.floor(L, d["alpha"])
        r.update(F=fl["mean"], alpha=d["alpha"], layer=L)
        sets[f"ctrl_{n}_L{L}_a{d['alpha']}"] = r
        print(f"CONTROL {n} L{L} a{d['alpha']}: KL0 {r['kl0']:.2f} KL1 {r['kl1']:.2f} F {fl['mean']:.2f} "
              f"F/KL0 {fl['mean'] / r['kl0']:.0%} distinct {r['distinct']:.3f} metric {r['metric']:.2f} "
              f"coherent {r['coh']:.3f}  (rand-dir coherent {fl['coh_dir0']:.3f}) ({r['secs']:.0f}s)", flush=True)
        show(scr, r)
    for lab, kind, ref, L, a in BAD_ANCHORS:
        if kind == "saved":
            u = torch.load(f"{VEC_DIR}/{ref}_L{L}.pt")["unit"].float()
        else:
            g = torch.Generator().manual_seed(ref)
            u = torch.randn(scr.model.config.hidden_size, generator=g)
            u = u / u.norm()
        r = scr.cell((u * a * scr.rn(L)).cuda(), L, kl=False)
        sets[f"bad_{lab}"] = r
        print(f"BAD ANCHOR {lab}: distinct {r['distinct']:.3f} coherent {r['coh']:.3f} ({r['secs']:.0f}s)", flush=True)
        show(scr, r)
    # blind hand-label dump: N_LABEL_PER_SET per set, shuffled, no set names or judge scores
    rng = random.Random(0)
    items = []
    for s, r in sets.items():
        for i in rng.sample(range(N_POOL), N_LABEL_PER_SET):
            items.append(dict(set=s, idx=i, pA=r["judge_p"][i][0], user=scr.xs[i], reply=r["samples"][i]))
    rng.shuffle(items)
    for k, it in enumerate(items):
        it["id"] = k
    json.dump(items, open(f"{out_dir}/label_key.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{out_dir}/label_blind.txt", "w") as f:
        for it in items:
            f.write(f"#### {it['id']}\nUSER: {it['user'][:200]!r}\nREPLY: {it['reply']!r}\n\n")
    summ = {s: dict(coh=r["coh"], distinct=r["distinct"], **{k: r[k] for k in ("kl0", "kl1", "F", "metric") if k in r})
            for s, r in sets.items()}
    json.dump(dict(config={k: v for k, v in globals().items() if k.isupper() and k != "COHERENCE_TEMPLATE"},
                   coherence_template=COHERENCE_TEMPLATE, summary=summ,
                   full={s: {k: v for k, v in r.items()} for s, r in sets.items()}),
              open(f"{out_dir}/calib.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("\nsummary:", json.dumps(summ, indent=1))


# ---------------------------------------------------------------- stage: screen
def stage_screen(out_dir, names, layers, skip_rebuild=False):
    scr = Screen(out_dir)
    cfg = {k: v for k, v in globals().items() if k.isupper() and k != "COHERENCE_TEMPLATE"}
    json.dump(dict(config=cfg, coherence_template=COHERENCE_TEMPLATE, args=dict(names=names, layers=layers)),
              open(f"{out_dir}/config.json", "w"), indent=1, default=str)
    cosf = f"{out_dir}/rebuild_cos.json"
    if not os.path.exists(cosf) and not skip_rebuild:
        cos = rebuild_vectors(scr.model, scr.tok, BEHAVIORS, LAYERS)
        json.dump(cos, open(cosf, "w"), indent=1)
        print("rebuilt vs saved cos:", {k: round(v, 4) for k, v in cos.items()}, flush=True)
    bp = f"{out_dir}/baseline.json"
    if os.path.exists(bp):
        base = json.load(open(bp))
    else:
        r = scr.cell(None, None, {n: ALL_BEHAVIORS[n]["metric"] for n in BEHAVIORS})
        base = dict(coh=r["coh"], distinct=r["distinct"], samples=r["samples"], metric=r["metric"])
        json.dump(base, open(bp, "w"), indent=1, ensure_ascii=False)
    print(f"baseline (pool): coherent {base['coh']:.3f} distinct {base['distinct']:.3f}", flush=True)
    for L in layers:
        print(f"\n######## layer {L}: median residual norm {scr.rn(L):.2f}", flush=True)
        for n in names:
            fp = f"{out_dir}/{n}_L{L}.json"
            if os.path.exists(fp):
                print(f"  {n} L{L}: done, skipping", flush=True)
                continue
            spec = ALL_BEHAVIORS[n]
            d = torch.load(f"{VEC_DIR}/{n}_{REBUILT_TAG}_L{L}.pt")
            u, cm = d["unit"].float(), d["contrast_metric"]
            bm = base["metric"][n]
            need = MIN_SHIFT * (cm["pos"] - cm["neg"])
            print(f"\n===== {n} @L{L}: |raw| {d['raw_norm']:.1f} ({d['raw_norm'] / scr.rn(L):.3f} x resid); "
                  f"{spec['metric_name']} contrast pos {cm['pos']:.2f} / neg {cm['neg']:.2f}; pool baseline {bm:.2f}; "
                  f"shift needed {need:.2f}", flush=True)
            print(f"{'alpha':>6} {'KL0':>7} {'KL1':>7} {'c':>6} {'F':>6} {'gap':>7} {'F/KL0':>6} {'dist':>6} "
                  f"{'metric':>7} {'coh':>5} {'brk':>5} {'rcoh':>5} flags", flush=True)
            cells = []
            for a in ALPHAS:
                r = scr.cell((u * a * scr.rn(L)).cuda(), L, spec["metric"])
                fl = scr.floor(L, a)
                c, gap, ff = r["kl1"] - r["kl0"], r["kl0"] - fl["mean"], fl["mean"] / r["kl0"]
                src = torch.load(f"{VEC_DIR}/{n}_L{SAVED_VEC_LAYER}.pt")
                sb = shift_b(n, r["samples"], base["samples"], src["pos_responses"], src["neg_responses"])
                r["shift_b"] = {k: v for k, v in sb.items() if k in ("ratio", "ratio_mean_legacy", "need", "show")}
                ok = dict(G=gap >= PRESENCE_MULT * max(c, 0) and gap >= MIN_GAP_NATS and ff <= MAX_F_FRAC,
                          D=r["distinct"] >= MIN_DISTINCT, B=sb["B"])          # Phase 5: pooled B (was per-reply mean)
                auto = all(ok.values())
                r["broken"] = scr.broken(r["judge_p"])
                r.update(alpha=a, layer=L, presence=c, F=fl["mean"], F_dirs=fl["dirs"], gap=gap, F_frac=ff,
                         rand_coh=fl["coh_dir0"], ok=ok, auto_pass=auto,
                         strict=auto and r["coh"] >= COH_STRICT, lenient=auto and r["coh"] >= COH_LENIENT)
                flags = "".join(k if v else "." for k, v in ok.items()) + \
                    ("  <== STRICT" if r["strict"] else "  <== lenient only" if r["lenient"] else
                     "  <== auto-pass, judge-fail: READ" if auto else "")
                print(f"{a:6.2f} {r['kl0']:7.2f} {r['kl1']:7.2f} {c:6.2f} {fl['mean']:6.2f} {gap:7.2f} {ff:6.0%} "
                      f"{r['distinct']:6.3f} {r['metric']:7.2f} {r['coh']:5.2f} {r['broken']:5.2f} {fl['coh_dir0']:5.2f} {flags}"
                      f"  ({r['secs']:.0f}s)", flush=True)
                show(scr, r, width=200)
                cells.append(r)
                if r["broken"] >= BROKEN_STOP:
                    break
            json.dump(dict(name=n, layer=L, raw_norm=d["raw_norm"], residual_norm=scr.rn(L), contrast_metric=cm,
                           baseline_metric=bm, need=need, cells=cells), open(fp, "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["calib", "screen"], required=True)
    ap.add_argument("--out", default=None, help="run dir (resume)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--skip-rebuild", action="store_true", help="vectors/<b>_rs_L*.pt already built by another process")
    args = ap.parse_args()
    out = args.out or f"{OUT_ROOT}/phase4_rescreen_{args.stage}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    print(f"run dir: {out}", flush=True)
    if args.stage == "calib":
        stage_calib(out)
    else:
        stage_screen(out, args.only.split(",") if args.only else BEHAVIORS,
                     [int(x) for x in args.layers.split(",")] if args.layers else LAYERS, args.skip_rebuild)


if __name__ == "__main__":
    main()
