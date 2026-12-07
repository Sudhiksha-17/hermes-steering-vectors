"""Phase 12 step 1: the French baseline sweep (the control for every arm). Rules: PHASE12_PREDICTION.md.

Unmodified current-recipe French vector, plain addition at one layer (common.steering: every position, prompt
included), L in LAYERS x ALPHAS, raised per layer until >= 25% broken or pool coherence < 0.25.
Per cell:
  pool train[192:448] (seed 101, 128 tok): KL0, KL1, 8-direction matched-norm floor F, gap, F/KL0, distinct,
      Phi-4 coherence, broken, lingua distribution  -> the standing criterion (gap >= 15, F/KL0 <= 0.6, distinct >= 0.65)
  held-out heldout[0:200] (seed 101, 128 tok): lingua distribution, Phi-4 coherence, distinct
      -> the primary metric: purity = French fraction >= 0.90 AND coherence >= 0.70 (both held-out), plus the criterion.
Vectors: vectors/french_p11unp_L{8..22}.pt (current recipe, cos 1.0000 to saved); L4 is rebuilt from the saved
contrast texts by the same code (vectors/french_p12unp_L4.pt), after checking that the rebuild reproduces
french_L18.pt. Resumable; output in runs/<RUN>/; commits + pushes after each layer.
"""
import argparse
import copy
import json
import os
import statistics as st
import subprocess

import torch

import phase11_paired as M
import rescreen_p4 as RS
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, wildchat_prompts

# ---------------------------------------------------------------- config (fixed by PHASE12_PREDICTION.md)
LANG = "french"
LAYERS = [4, 8, 10, 12, 14, 16, 18, 22]
ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
HELDOUT = (0, 200)
PURITY_MIN, COH_MIN = 0.90, 0.70
GAP_MIN, FFRAC_MAX, DIST_MIN = 15.0, 0.6, 0.65
REBUILD_MIN_COS = 0.999
SAMPLE_STRIDE = 20                                   # 10 held-out samples at indices 0, 20, ..., 180


def P(*a):
    print(*a, flush=True)


class Run(M.Run):
    def push(self, msg, extra=()):
        if self.smoke:
            return
        subprocess.run(["git", "-C", REPO_DIR, "add", "-f", self.out, *extra], check=True)
        if subprocess.run(["git", "-C", REPO_DIR, "diff", "--cached", "--quiet"]).returncode == 0:
            return
        subprocess.run(["git", "-C", REPO_DIR, "commit", "-q", "-m",
                        f"Phase 12: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
        r = subprocess.run(["git", "-C", REPO_DIR, "push", "-q", "origin", "HEAD"], capture_output=True, text=True,
                           env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=300)
        if r.returncode != 0:           # the spec: a run that cannot push must not continue
            raise SystemExit(f"[git] push FAILED after '{msg}': {r.stderr.strip()[:200]}")
        P(f"[git] {msg}: pushed")


def rebuild_unit(scr, L):
    """Current recipe at layer L from the saved French contrast texts (phase11_paired step 6, same code)."""
    s = torch.load(f"{VEC_DIR}/french_L18.pt")
    tok, model = scr.tok, scr.model
    ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in s["contrast_prompts"]]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    Ps, Pn = M.reply_sums(model, ctx, enc(s["pos_responses"]), [L])
    Ns, Nn = M.reply_sums(model, ctx, enc(s["neg_responses"]), [L])
    idx = list(range(len(ctx)))
    raw = (M.subset_mean(Ps, Pn, idx) - M.subset_mean(Ns, Nn, idx))[0]
    return raw


def unit_for(scr, run, L):
    p = f"{VEC_DIR}/french_p11unp_L{L}.pt"
    if os.path.exists(p):
        return torch.load(p)["unit"].float(), p
    p = f"{VEC_DIR}/french_p12unp_L{L}.pt"
    if not os.path.exists(p):
        chk = rebuild_unit(scr, 18)
        c = M.cos(chk, torch.load(f"{VEC_DIR}/french_L18.pt")["unit"].float())
        P(f"rebuild check at L18: cos {c:.5f} to french_L18.pt")
        if c < REBUILD_MIN_COS:
            raise SystemExit(f"rebuild check failed ({c:.5f} < {REBUILD_MIN_COS}); refusing to build L{L}")
        raw = rebuild_unit(scr, L)
        torch.save(dict(name="french_p12unp", base_behavior="french", layer=L, model=M.SUBJECT, raw=raw,
                        unit=raw / raw.norm(), raw_norm=raw.norm().item(), residual_norm=scr.rn(L), alpha=None,
                        construction="current unpaired recipe, rebuilt from saved contrast texts (phase12_baseline)",
                        rebuild_check_L18=c), p)
        if not run.smoke:
            run.push(f"french L{L} vector rebuilt (current recipe; L18 rebuild check {c:.5f})", [p])
    return torch.load(p)["unit"].float(), p


def heldout_cell(scr_h, det, vec, L):
    r = scr_h.cell(vec, L, kl=False)
    lab = det.labels(r["samples"])
    return dict(lang_labels=lab, lang_dist=det.dist(lab), purity=st.mean(l == "FRENCH" for l in lab), coh=r["coh"],
                judge_p=r["judge_p"], distinct=r["distinct"], samples=r["samples"], secs=r["secs"])


def criterion(c):
    return c["gap"] >= GAP_MIN and c["F_frac"] <= FFRAC_MAX and c["distinct"] >= DIST_MIN


def primary(c):
    return criterion(c) and c["ho"]["purity"] >= PURITY_MIN and c["ho"]["coh"] >= COH_MIN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--layers", default=None, help="smoke only")
    ap.add_argument("--alphas", default=None, help="smoke only")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")] if args.layers else LAYERS
    alphas = [float(x) for x in args.alphas.split(",")] if args.alphas else ALPHAS
    run = Run(args.run, smoke=args.smoke)
    if not run.exists("config.json"):
        run.jdump(dict(config={k: v for k, v in globals().items() if k.isupper()}, layers=layers, alphas=alphas),
                  "config.json")
    det = M.Detector()
    scr = RS.Screen(run.out)
    fl = M.Floor8(scr, run)
    scr_h = copy.copy(scr)
    scr_h.xs = wildchat_prompts("heldout", HELDOUT[1] - HELDOUT[0], HELDOUT[0])
    scr_h.ctx0 = [chat_ids(scr.tok, x, NEUTRAL_SYSTEM) for x in scr_h.xs]
    if not run.exists("baseline_heldout.json"):
        r = scr_h.cell(None, None, kl=False)
        lab = det.labels(r["samples"])
        run.jdump(dict(lang_dist=det.dist(lab), coh=r["coh"], distinct=r["distinct"], samples=r["samples"]),
                  "baseline_heldout.json")
        P(f"unsteered held-out: {M.fmt_dist(det.dist(lab))}, coherence {r['coh']:.2f}")
    for L in layers:
        f = f"sweep_L{L}.json"
        if run.exists(f):
            continue
        u, src = unit_for(scr, run, L)
        cells = []
        P(f"=== french L{L} (resid {scr.rn(L):.1f}, {os.path.basename(src)})")
        for a in alphas:
            c = M.run_cell(scr, fl, det, u, L, a, M.LANGS[LANG][1])
            c["ho"] = heldout_cell(scr_h, det, (u * a * scr.rn(L)).cuda(), L)
            c["criterion"], c["primary"] = criterion(c), primary(c)
            c.pop("samples")            # pool samples are not needed downstream; held-out samples are kept
            P(f"  L{L:<2} a{a:<4} KL0 {c['kl0']:6.1f} gap {c['gap']:6.1f} F/KL0 {c['F_frac']:4.0%} dist {c['distinct']:.3f} "
              f"| pool fr {c['target_frac']:.0%} coh {c['coh']:.2f} | held-out fr {c['ho']['purity']:.0%} "
              f"coh {c['ho']['coh']:.2f} {M.fmt_dist(c['ho']['lang_dist'], 3)} "
              f"{'PRIMARY' if c['primary'] else 'crit' if c['criterion'] else ''}")
            cells.append(c)
            if c["broken"] >= RS.BROKEN_STOP or c["coh"] < M.COH_STOP:
                break
        run.jdump(dict(lang=LANG, layer=L, vector=src, cells=cells), f)
        run.push(f"french baseline sweep L{L}")
    P("DONE")


if __name__ == "__main__":
    main()
