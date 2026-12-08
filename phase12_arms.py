"""Phase 12 step 2: arms A1 (shared-component subtraction) and A2 (multi-layer injection). Rules: PHASE12_PREDICTION.md.

Every cell is measured exactly as in phase12_baseline.py: pool train[192:448] (KL0, KL1, 8-direction matched-norm
floor, gap, F/KL0, distinct, Phi-4 coherence, broken, lingua) for the standing criterion, and held-out heldout[0:200]
(lingua, Phi-4 coherence, distinct, samples) for the primary metric. Prompt steered (D1). Alpha grid and break rule
as the baseline. Resumable; one JSON per sweep in runs/<RUN>/; commit + push after each sweep (a failed push stops it).

Sweeps, in this order:
  A1 french   L in {8, 12, 18} x {matched, natural}
  baseline italian  L in {8, 12, 18}       (the control for A1-it under D2; same code as the French baseline)
  A1 italian  L in {8, 12, 18} x {matched, natural}
  A2 french   sets {8,12}, {12,18}, {8,12,18}, {8,12,16,22} x {total_ref<L> for each constituent L, perlayer}

A1: m = mean of the six current-recipe unit vectors (p11unp) at L, m^ = m/|m|; r = u - (u.m^)m^ for the target unit u.
    matched: r^ * a * rn(L)  (same norm as the baseline cell, so the same floor)
    natural: r  * a * rn(L)  = r^ * (a|r|) * rn(L)  (floor at effective alpha a|r|)
A2: per-layer unit u_Li (current recipe at that layer).
    total_ref<Lr>: every layer gets norm a*rn(Lr)/m
    perlayer:      layer Li gets norm a*rn(Li)
    floor: the same Gaussian direction (seeds 9000-9007) at every layer of the set, with the same per-layer norms.
"""
import argparse
import copy
import json
import os
import statistics as st
import subprocess

import torch

import common
import phase11_paired as M
import rescreen_p4 as RS
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, wildchat_prompts
from phase12_baseline import (ALPHAS, COH_MIN, DIST_MIN, FFRAC_MAX, GAP_MIN, HELDOUT, PURITY_MIN)

SIX = ["french", "german", "spanish", "japanese", "korean", "italian"]
A1_LAYERS = [8, 12, 18]
A2_SETS = [(8, 12), (12, 18), (8, 12, 18), (8, 12, 16, 22)]
BASELINE_RUN = f"{OUT_DIR}/phase12_baseline_20261207"     # its floor8.json is reused (same protocol, same keys)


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
        if r.returncode != 0:
            raise SystemExit(f"[git] push FAILED after '{msg}': {r.stderr.strip()[:200]}")
        P(f"[git] {msg}: pushed")


def unit(lang, L):
    return torch.load(f"{VEC_DIR}/{lang}_p11unp_L{L}.pt")["unit"].float()


def a1_residual(lang, L):
    U = torch.stack([unit(l, L) for l in SIX])
    m = U.mean(0)
    mh = m / m.norm()
    u = unit(lang, L)
    r = u - (u @ mh) * mh
    return r, dict(shared_sq_frac=(u @ mh).item() ** 2, r_norm=r.norm().item(),
                   six_mean_sq_frac=st.mean(((U @ mh) ** 2).tolist()))


class MultiFloor:
    """8-direction floor for multi-layer injection: one Gaussian direction per seed, the same at every layer."""

    def __init__(self, scr, run):
        self.scr, self.run = scr, run
        self.F = run.jload("floor_multi.json") if run.exists("floor_multi.json") else {}

    def __call__(self, layers, norms):
        key = json.dumps([list(layers), [round(n, 6) for n in norms]])
        dirs = self.F.get(key, [])
        m, scr = self.scr.model, self.scr
        for k in range(len(dirs), M.FLOOR_N):
            g = torch.Generator().manual_seed(M.FLOOR_SEED_BASE + k)
            v = torch.randn(m.config.hidden_size, generator=g)
            v = v / v.norm()
            vecs = [(v * n).cuda() for n in norms]
            y, _, _ = scr.rollouts(vecs, tuple(layers))
            dirs.append(st.mean(common.kl_on_rollouts(m, scr.ctx0, scr.ctx0, y, vec_p=vecs, layer=tuple(layers),
                                                      batch_size=RS.SCORE_BATCH)["rb"]))
            self.F[key] = dirs
            self.run.jdump(self.F, "floor_multi.json")
        return st.mean(dirs[:M.FLOOR_N]), dirs[:M.FLOOR_N]


class Ctx:
    def __init__(self, run):
        self.run = run
        self.det = M.Detector()
        self.scr = RS.Screen(run.out)
        self.fl = M.Floor8(self.scr, run)
        bf = f"{BASELINE_RUN}/floor8.json"
        if os.path.exists(bf):
            for k, v in json.load(open(bf)).items():
                if len(v) >= len(self.fl.F.get(k, [])):
                    self.fl.F[k] = list(v)
        self.mfl = MultiFloor(self.scr, run)
        h = copy.copy(self.scr)
        h.xs = wildchat_prompts("heldout", HELDOUT[1] - HELDOUT[0], HELDOUT[0])
        h.ctx0 = [chat_ids(self.scr.tok, x, NEUTRAL_SYSTEM) for x in h.xs]
        self.scr_h = h

    def cell(self, vec, L, floor, lang):
        """vec: tensor (single layer) or list of tensors (L a tuple). floor: () -> (F, dirs)."""
        scr, det = self.scr, self.det
        target = M.LANGS[lang][1].name
        r = scr.cell(vec, L, None)
        F, dirs = floor()
        lab = det.labels(r["samples"])
        r.update(presence=r["kl1"] - r["kl0"], F=F, F_dirs=dirs, gap=r["kl0"] - F, F_frac=F / r["kl0"],
                 broken=scr.broken(r["judge_p"]), lang_labels=lab, lang_dist=det.dist(lab),
                 target_frac=st.mean(l == target for l in lab))
        r.pop("samples")
        h = self.scr_h.cell(vec, L, kl=False)
        hl = det.labels(h["samples"])
        r["ho"] = dict(lang_labels=hl, lang_dist=det.dist(hl), purity=st.mean(l == target for l in hl), coh=h["coh"],
                       judge_p=h["judge_p"], distinct=h["distinct"], samples=h["samples"], secs=h["secs"])
        r["criterion"] = r["gap"] >= GAP_MIN and r["F_frac"] <= FFRAC_MAX and r["distinct"] >= DIST_MIN
        r["primary"] = r["criterion"] and r["ho"]["purity"] >= PURITY_MIN and r["ho"]["coh"] >= COH_MIN
        return r

    def sweep(self, fname, title, lang, make, alphas, meta):
        """make(a) -> (vec, L, floor_fn, extra dict). Stops on the Phase 11 break rule."""
        if self.run.exists(fname):
            return
        P(f"=== {title}")
        cells = []
        for a in alphas:
            vec, L, floor, extra = make(a)
            c = self.cell(vec, L, floor, lang)
            c.update(alpha=a, layer=L, **extra)
            P(f"  a{a:<4} KL0 {c['kl0']:6.1f} gap {c['gap']:6.1f} F/KL0 {c['F_frac']:4.0%} dist {c['distinct']:.3f} "
              f"| pool {lang[:2]} {c['target_frac']:.0%} coh {c['coh']:.2f} | held-out {lang[:2]} {c['ho']['purity']:.0%} "
              f"coh {c['ho']['coh']:.2f} {M.fmt_dist(c['ho']['lang_dist'], 3)} "
              f"{'PRIMARY' if c['primary'] else 'crit' if c['criterion'] else ''}")
            cells.append(c)
            if c["broken"] >= RS.BROKEN_STOP or c["coh"] < M.COH_STOP:
                break
        self.run.jdump(dict(lang=lang, title=title, **meta, cells=cells), fname)
        self.run.push(title)


def single(ctx, u, L, a_eff):
    def make(a):
        ae = a_eff(a)
        return (u * ae * ctx.scr.rn(L)).cuda(), L, (lambda: ctx.fl(L, ae)), dict(alpha_eff=ae)
    return make


def stage_a1(ctx, lang, layers, alphas):
    for L in layers:
        r, info = a1_residual(lang, L)
        rh = r / r.norm()
        P(f"A1 {lang} L{L}: shared sq frac {info['shared_sq_frac']:.3f}, |r|/|v| {info['r_norm']:.3f}")
        meta = dict(arm="A1", layer=L, **info)
        ctx.sweep(f"a1_{lang}_L{L}_matched.json", f"A1 {lang} L{L} matched norm", lang,
                  single(ctx, rh, L, lambda a: a), alphas, dict(meta, mode="matched"))
        ctx.sweep(f"a1_{lang}_L{L}_natural.json", f"A1 {lang} L{L} natural size (|r|/|v| {info['r_norm']:.3f})",
                  lang, single(ctx, rh, L, lambda a, k=info["r_norm"]: a * k), alphas, dict(meta, mode="natural"))


def stage_baseline(ctx, lang, layers, alphas):
    for L in layers:
        ctx.sweep(f"baseline_{lang}_L{L}.json", f"baseline {lang} L{L}", lang,
                  single(ctx, unit(lang, L), L, lambda a: a), alphas, dict(arm="baseline", layer=L))


def stage_a2(ctx, lang, sets, alphas):
    for S in sets:
        us = [unit(lang, L) for L in S]
        tag = "-".join(map(str, S))
        modes = [(f"total_ref{Lr}", lambda a, Lr=Lr: [a * ctx.scr.rn(Lr) / len(S)] * len(S)) for Lr in S]
        modes.append(("perlayer", lambda a: [a * ctx.scr.rn(L) for L in S]))
        for mode, norms_of in modes:
            def make(a, norms_of=norms_of):
                norms = norms_of(a)
                vecs = [(u * n).cuda() for u, n in zip(us, norms)]
                return vecs, tuple(S), (lambda: ctx.mfl(S, norms)), dict(norms=norms)
            ctx.sweep(f"a2_{lang}_L{tag}_{mode}.json", f"A2 {lang} L{{{tag}}} {mode}", lang, make, alphas,
                      dict(arm="A2", layers=list(S), mode=mode))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--smoke", action="store_true", help="one A1 cell and one A2 cell, no push")
    args = ap.parse_args()
    run = Run(args.run, smoke=args.smoke)
    if not run.exists("config.json"):
        run.jdump(dict(SIX=SIX, A1_LAYERS=A1_LAYERS, A2_SETS=A2_SETS, ALPHAS=ALPHAS, HELDOUT=HELDOUT,
                       BASELINE_RUN=BASELINE_RUN, smoke=args.smoke), "config.json")
    ctx = Ctx(run)
    if args.smoke:
        stage_a1(ctx, "french", [18], [0.05])
        stage_a2(ctx, "french", [(8, 12)], [0.05])
        P("SMOKE DONE")
        return
    stage_a1(ctx, "french", A1_LAYERS, ALPHAS)
    stage_baseline(ctx, "italian", A1_LAYERS, ALPHAS)
    stage_a1(ctx, "italian", A1_LAYERS, ALPHAS)
    stage_a2(ctx, "french", A2_SETS, ALPHAS)
    P("DONE")


if __name__ == "__main__":
    main()
