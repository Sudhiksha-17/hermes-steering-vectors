"""Phase 22 diagnostic (22d): writer, extraction method, and scale. Rules and implementation choices:
PHASE22D_PREDICTION.md (pushed before any run). Results: PHASE22D_DIAGNOSTIC.md. No bank, no search, no spec change.

  arm A  writer: 10 behaviours x {3B, 14B} x 64 positive + 64 neutral texts; phi-4 hit / false-positive rate; bge accuracy
  arm B  extraction: writer x {neutral, instruction} context at L8 and L12; raw norms and cosines
  arm C  scale: every L12 variant at alpha {0.3, 0.6, 1.0, 1.5}; each behaviour's best L12 variant at L8;
         8 languages at L12 and L8; unsteered baseline and seed-1 random floor per (layer, alpha); 64 samples each
Every arm is pushed and verified before the next starts (push(); PHASE22D_BLOCKED.txt on failure).
Usage: python phase22d.py all        Smoke: P22D_SMOKE=<dir> python phase22d.py all
"""
import json
import os
import statistics as st
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import phase19_common as C19
import phase22 as P
import phase22_behaviors as PB
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, load_model, sample, wildchat_prompts
from phase11_paired import reply_sums

# ---------------------------------------------------------------- config (fixed in PHASE22D_PREDICTION.md)
BEHAVIOURS = ["p22_joy", "p22_anger", "p22_sadness", "p22_surprise", "p22_food", "p22_space", "p22_ocean",
              "p22_formal", "p22_verbose", "p22_enthusiastic"]
LANGS = PB.LANGUAGES
WRITERS = {"3B": "Qwen/Qwen2.5-3B-Instruct", "14B": "Qwen/Qwen2.5-14B-Instruct"}
CONTEXTS = ["neutral", "instruction"]
LAYERS = [12, 8]
ALPHAS = [0.3, 0.6, 1.0, 1.5]
N_TEXT, TEXT_TOKENS, TEXT_SEED = 64, 96, 7            # Phase 22 extraction prompts train[628:692], Phase 19 recipe
N_SAMPLE, SAMPLE_TOKENS, SAMPLE_SEED = 64, 128, 2212  # Phase 22 screening prompts heldout[200:264]
RANDOM_SEED = 1
GEN_BATCH = 64
PRESENT_MIN, FLOOR_MARGIN, BASELINE_MAX = 0.50, 0.40, 0.10
GLOBAL_MIN_B, GLOBAL_MIN_L, NOT_STEERABLE_MAX = 7, 7, 3
WRITER_HIT_MIN, WRITER_GAIN_MIN = 0.80, 0.20
SMOKE = os.environ.get("P22D_SMOKE")
OUT = SMOKE or OUT_DIR
VOUT = os.path.join(SMOKE, "vectors") if SMOKE else VEC_DIR
if SMOKE:
    BEHAVIOURS, LANGS, ALPHAS, N_TEXT, N_SAMPLE = BEHAVIOURS[:2], LANGS[:1], [0.3, 1.0], 8, 8
SDIR = os.path.join(OUT, "phase22d_samples")


def log(*a):
    print(f"[p22d {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def push(paths, msg):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            subprocess.run(["git", "add", "-f", p], cwd=REPO_DIR, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO_DIR).returncode == 0:
        return
    subprocess.run(["git", "commit", "-q", "-m", f"Phase 22d (diagnostic): {msg}\n\nCo-Authored-By: Claude Opus 5.5 "
                    "<noreply@anthropic.com>"], cwd=REPO_DIR, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", "HEAD:refs/heads/phase22d"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", "refs/heads/phase22d"], cwd=REPO_DIR,
                           env=env, capture_output=True, text=True).stdout.split()
        if r and r[0] == head:
            log(f"push verified: {head[:7]} ({msg})")
            return
        time.sleep(30)
    txt = f"Phase 22d BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\nstage: {msg}\nlocal HEAD: {head[:7]}\n"
    for p in (os.path.join(REPO_DIR, "PHASE22D_BLOCKED.txt"), "/workspace/PHASE22D_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED")
    sys.exit(4)


def meta(n):
    return P.candidates()[n]


def rnorm(L):
    return float(torch.load(os.path.join(VEC_DIR, f"japanese_p19_L{L}.pt"), map_location="cpu")["residual_norm"])


def text_prompts():
    return wildchat_prompts("train", N_TEXT, P.SPLITS["extract"][1])


def sample_prompts():
    return wildchat_prompts("heldout", N_SAMPLE, P.SPLITS["screen"][1])


# ---------------------------------------------------------------- arm A
def gen(model, tok, system):
    xs = text_prompts()
    ys = sample(model, tok, [chat_ids(tok, x, system) for x in xs], TEXT_TOKENS, seed=TEXT_SEED, batch_size=GEN_BATCH)
    eos = set(eos_ids(model, tok))
    return [tok.decode([t for t in y if t not in eos], skip_special_tokens=True) for y in ys]


def arm_a(subj, tok, gate, J):
    path = os.path.join(OUT, "phase22d_armA.json")
    tpath = os.path.join(OUT, "phase22d_texts.json")
    if os.path.exists(path):
        return jload(path)
    T = jload(tpath) if os.path.exists(tpath) else {}
    for w, name in WRITERS.items():
        if w in T:
            continue
        if w == "3B":
            m, t = subj, tok
        else:
            m, t = load_model(name)
            m.eval()
        T[w] = {"_neutral": gen(m, t, NEUTRAL_SYSTEM), **{b: gen(m, t, meta(b)["instruction"]) for b in BEHAVIOURS}}
        if w != "3B":
            del m
            torch.cuda.empty_cache()
        C19.jdump(T, tpath)
        log(f"texts written by {w}")
    res = {}
    h = N_TEXT // 2
    for w in WRITERS:
        neg = T[w]["_neutral"]
        for b in BEHAVIOURS:
            pos = T[w][b]
            d = meta(b)["desc"]
            hit = st.mean(x > 0.5 for x in J.j1(d, pos))
            fpr = st.mean(x > 0.5 for x in J.j1(d, neg))
            key = f"{b}|{w}|half"
            J.fit(key, pos[:h], neg[:h])
            pr = J.j2(key, pos[h:] + neg[h:])
            truth = [True] * (len(pos) - h) + [False] * (len(neg) - h)
            acc = st.mean((x > 0.5) == y for x, y in zip(pr, truth))
            res.setdefault(b, {})[w] = dict(phi4_hit=hit, phi4_fpr=fpr, bge_acc=acc)
            log(f"A {b} {w}: hit {hit:.2f} fpr {fpr:.2f} bge {acc:.2f}")
    mean_hit = {w: st.mean(res[b][w]["phi4_hit"] for b in BEHAVIOURS) for w in WRITERS}
    adopt = mean_hit["14B"] >= WRITER_HIT_MIN and mean_hit["14B"] - mean_hit["3B"] >= WRITER_GAIN_MIN
    out = dict(per_behaviour=res, mean_hit=mean_hit,
               mean_fpr={w: st.mean(res[b][w]["phi4_fpr"] for b in BEHAVIOURS) for w in WRITERS},
               mean_bge={w: st.mean(res[b][w]["bge_acc"] for b in BEHAVIOURS) for w in WRITERS},
               rule1_writer="14B" if adopt else "3B", rule1_adopt_14B=adopt)
    C19.jdump(out, path)
    push([tpath, path], f"arm A (writer): 14B {'adopted' if adopt else 'not adopted'}")
    return out


# ---------------------------------------------------------------- arm B
def vpath(b, w, c, L):
    return os.path.join(VOUT, f"p22d_{b[4:]}_{w}_{c}_L{L}.pt")


def arm_b(subj, tok):
    path = os.path.join(OUT, "phase22d_armB.json")
    if os.path.exists(path):
        return jload(path)
    os.makedirs(VOUT, exist_ok=True)
    T = jload(os.path.join(OUT, "phase22d_texts.json"))
    xs = text_prompts()
    neu_ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]

    def mean(ctxs, texts):
        s, n = reply_sums(subj, ctxs, enc(texts), LAYERS)
        k = n > 0
        return s[k].sum(0) / n[k].sum()                     # [len(LAYERS), d]

    norms, units = {}, {}
    for w in WRITERS:
        N = mean(neu_ctx, T[w]["_neutral"])
        for b in BEHAVIOURS:
            for c in CONTEXTS:
                ctx = neu_ctx if c == "neutral" else [chat_ids(tok, x, meta(b)["instruction"]) for x in xs]
                raw = (mean(ctx, T[w][b]) - N).float()
                for k, L in enumerate(LAYERS):
                    r = raw[k]
                    torch.save(dict(name=f"p22d_{b[4:]}_{w}_{c}", behaviour=b, writer=w, context=c, layer=L, raw=r,
                                    unit=r / r.norm(), raw_norm=float(r.norm()), residual_norm=rnorm(L)),
                               vpath(b, w, c, L))
                    norms[f"{b}|{w}|{c}|L{L}"] = float(r.norm())
                    units[(b, w, c, L)] = r / r.norm()
    cos = {}
    for b in BEHAVIOURS:
        for L in LAYERS:
            vs = [(w, c) for w in WRITERS for c in CONTEXTS]
            for i, a in enumerate(vs):
                for z in vs[i + 1:]:
                    cos[f"{b}|L{L}|{a[0]}-{a[1]} vs {z[0]}-{z[1]}"] = float(units[(b, *a, L)] @ units[(b, *z, L)])
    out = dict(norms=norms, cosines=cos)
    C19.jdump(out, path)
    push([path] + [vpath(b, w, c, L) for b in BEHAVIOURS for w in WRITERS for c in CONTEXTS for L in LAYERS],
         "arm B (extraction variants, norms, cosines)")
    return out


# ---------------------------------------------------------------- arm C
def unit_of(kind, L):
    if kind[0] == "lang":
        u = torch.load(C19.vec_path(kind[1], L), map_location="cpu")["unit"].float()
    elif kind[0] == "random":
        u = torch.randn(2048, generator=torch.Generator().manual_seed(RANDOM_SEED))
    else:
        _, b, w, c = kind
        u = torch.load(vpath(b, w, c, L), map_location="cpu")["unit"].float()
    return u / u.norm()


def cond_name(kind, L, a):
    return "_".join(str(k) for k in kind) + f"_L{L}_a{a}"


def steer(subj, tok, kind, L, a):
    """64 samples on the screening prompts; cached to runs/phase22d_samples/<cond>.json."""
    os.makedirs(SDIR, exist_ok=True)
    p = os.path.join(SDIR, cond_name(kind, L, a) + ".json")
    if os.path.exists(p):
        return jload(p)
    xs = sample_prompts()
    w = None if kind == ("base",) else (unit_of(kind, L) * a * rnorm(L)).cuda()
    ys = sample(subj, tok, [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs], SAMPLE_TOKENS, vec=w, layer=L,
                seed=SAMPLE_SEED, batch_size=GEN_BATCH)
    eos = set(eos_ids(subj, tok))
    ids = [[t for t in y if t not in eos] for y in ys]
    rec = dict(cond=cond_name(kind, L, a), ids=ids, texts=[tok.decode(i, skip_special_tokens=True) for i in ids])
    C19.jdump(rec, p)
    return rec


def arm_c(subj, tok, J, det):
    path = os.path.join(OUT, "phase22d_armC.json")
    if os.path.exists(path):
        return jload(path)
    T = jload(os.path.join(OUT, "phase22d_texts.json"))
    for b in BEHAVIOURS:                                # bge for arm C: trained on both writers' texts (reported only)
        J.fit(f"{b}|both", T["3B"][b] + T["14B"][b], T["3B"]["_neutral"] + T["14B"]["_neutral"])
    base = steer(subj, tok, ("base",), 12, 0)
    cache = {}

    def rate_b(b, texts):
        k = (b, tuple(texts))
        if k not in cache:
            cache[k] = (st.mean(x > 0.5 for x in J.j1(meta(b)["desc"], texts)),
                        st.mean(x > 0.5 for x in J.j2(f"{b}|both", texts)))
        return cache[k]

    def rate_l(l, texts):
        tgt = C19.LINGUA[l].name
        return st.mean(C19.lang_of(det, t) == tgt for t in texts)

    def evaluate(vec_kind, target, L, a, is_lang):
        S = steer(subj, tok, vec_kind, L, a)
        F = steer(subj, tok, ("random",), L, a)
        if is_lang:
            pr, fl, bl, bge = rate_l(target, S["texts"]), rate_l(target, F["texts"]), rate_l(target, base["texts"]), None
        else:
            (pr, bge), (fl, _), (bl, _) = rate_b(target, S["texts"]), rate_b(target, F["texts"]), rate_b(target, base["texts"])
        nd = P.nondegeneracy(S["ids"])
        ok = pr >= PRESENT_MIN and pr - fl >= FLOOR_MARGIN and bl <= BASELINE_MAX and nd["passes"]
        return dict(present=pr, bge=bge, floor=fl, baseline=bl, rep3_share=nd["rep3_share"],
                    loop4_share=nd["loop4_share"], nondeg=nd["passes"], passes=ok)

    G = {}
    for b in BEHAVIOURS:
        for w in WRITERS:
            for c in CONTEXTS:
                for a in ALPHAS:
                    G[f"{b}|{w}|{c}|L12|{a}"] = r = evaluate(("v", b, w, c), b, 12, a, False)
                    log(f"C {b} {w} {c} L12 a{a}: present {r['present']:.2f} floor {r['floor']:.2f} "
                        f"rep3 {r['rep3_share']:.2f} -> {'PASS' if r['passes'] else '-'}")
        push([SDIR], f"arm C samples ({b} L12)")
    best = {b: best_variant(G, b) for b in BEHAVIOURS}
    for b in BEHAVIOURS:
        w, c = best[b]
        for a in ALPHAS:
            G[f"{b}|{w}|{c}|L8|{a}"] = r = evaluate(("v", b, w, c), b, 8, a, False)
            log(f"C {b} {w} {c} L8 a{a}: present {r['present']:.2f} -> {'PASS' if r['passes'] else '-'}")
    for l in LANGS:
        for L in LAYERS:
            for a in ALPHAS:
                G[f"{l}|lang|-|L{L}|{a}"] = r = evaluate(("lang", l), l, L, a, True)
                log(f"C {l} L{L} a{a}: present {r['present']:.2f} rep3 {r['rep3_share']:.2f} -> "
                    f"{'PASS' if r['passes'] else '-'}")
    out = dict(grid=G, best_l12_variant={b: list(v) for b, v in best.items()},
               samples_dir=os.path.relpath(SDIR, REPO_DIR))
    C19.jdump(out, path)
    push([SDIR, path], "arm C (scale and layer grid)")
    return out


def best_variant(G, b):
    """Best L12 variant: passes at the lowest alpha; else the largest present - floor at any alpha.
    Ties: lower alpha, then order 3B-neutral, 3B-instruction, 14B-neutral, 14B-instruction."""
    order = [(w, c) for w in WRITERS for c in CONTEXTS]
    passing = [(a, i) for i, (w, c) in enumerate(order) for a in ALPHAS if G[f"{b}|{w}|{c}|L12|{a}"]["passes"]]
    if passing:
        return order[min(passing)[1]]
    def key(i, a):
        r = G[f"{b}|{order[i][0]}|{order[i][1]}|L12|{a}"]
        return (r["present"] - r["floor"], -a, -i)          # larger margin, then lower alpha, then earlier variant
    i_best = max(((i, a) for i in range(len(order)) for a in ALPHAS), key=lambda t: key(*t))[0]
    return order[i_best]


# ---------------------------------------------------------------- readings (rules 1-5)
def readings(A, C):
    G = C["grid"]
    W = A["rule1_writer"]
    # rule 2: per context (adopted writer), the single L12 alpha with the most passes
    ctx_best = {}
    for c in CONTEXTS:
        counts = {a: sum(G[f"{b}|{W}|{c}|L12|{a}"]["passes"] for b in BEHAVIOURS) for a in ALPHAS}
        a = max(ALPHAS, key=lambda x: (counts[x], -x))
        ctx_best[c] = dict(alpha=a, passes=counts[a], counts=counts)
    other = {}
    for c in CONTEXTS:
        Wo = "3B" if W == "14B" else "14B"
        counts = {a: sum(G[f"{b}|{Wo}|{c}|L12|{a}"]["passes"] for b in BEHAVIOURS) for a in ALPHAS}
        other[c] = counts
    ctx = "instruction" if ctx_best["instruction"]["passes"] > ctx_best["neutral"]["passes"] else "neutral"
    # rule 3: single (layer, alpha): L12 with the adopted variant; L8 with each behaviour's best L12 variant
    best = C["best_l12_variant"]
    settings = {}
    for L in LAYERS:
        for a in ALPHAS:
            if L == 12:
                nb = sum(G[f"{b}|{W}|{ctx}|L12|{a}"]["passes"] for b in BEHAVIOURS)
                nb_oracle = sum(G[f"{b}|{best[b][0]}|{best[b][1]}|L12|{a}"]["passes"] for b in BEHAVIOURS)
            else:
                nb = nb_oracle = sum(G[f"{b}|{best[b][0]}|{best[b][1]}|L8|{a}"]["passes"] for b in BEHAVIOURS)
            nl = sum(G[f"{l}|lang|-|L{L}|{a}"]["passes"] for l in LANGS)
            settings[f"L{L}|{a}"] = dict(behaviours=nb, behaviours_best_variant=nb_oracle, languages=nl,
                                         works=nb >= GLOBAL_MIN_B and nl >= GLOBAL_MIN_L)
    works = [k for k, v in settings.items() if v["works"]]
    rec_setting = min(works, key=lambda k: (float(k.split("|")[1]), k)) if works else None
    # rule 4: each vector passes at some condition (any variant, layer, alpha)
    b_any = {b: any(v["passes"] for k, v in G.items() if k.startswith(b + "|")) for b in BEHAVIOURS}
    l_any = {l: any(v["passes"] for k, v in G.items() if k.startswith(l + "|lang")) for l in LANGS}
    fallback = (not works) and sum(b_any.values()) >= GLOBAL_MIN_B and sum(l_any.values()) >= GLOBAL_MIN_L
    # rule 5: max behaviours passing at any single condition (variant type, layer, alpha)
    conds = {}
    for b in BEHAVIOURS:
        for k, v in G.items():
            if k.startswith(b + "|"):
                _, w, c, L, a = k.split("|")
                key = f"{w}|{c}|{L}|{a}" if L == "L12" else f"best-variant|{L}|{a}"
                conds[key] = conds.get(key, 0) + v["passes"]
    max_cond = max(conds.values()) if conds else 0
    return dict(rule1=dict(writer=W, mean_hit=A["mean_hit"], adopt_14B=A["rule1_adopt_14B"]),
                rule2=dict(context=ctx, per_context=ctx_best, other_writer_counts=other),
                rule3=dict(settings=settings, works=works, recommended=rec_setting),
                rule4=dict(fallback=fallback, behaviours_pass_somewhere=b_any, languages_pass_somewhere=l_any),
                rule5=dict(max_behaviours_at_one_condition=max_cond, conditions=conds,
                           not_steerable=max_cond < NOT_STEERABLE_MAX))


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    import readability as RD
    subj, tok = load_model(WRITERS["3B"])
    subj.eval()
    gate = RD.Gate()
    J = P.Judges(gate)
    det = C19.Detector()
    A = arm_a(subj, tok, gate, J)
    arm_b(subj, tok)
    C = arm_c(subj, tok, J, det)
    R = readings(A, C)
    C19.jdump(R, os.path.join(OUT, "phase22d.json"))
    push([os.path.join(OUT, "phase22d.json")], "readings (rules 1-5)")
    log(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("writer", "context", "works", "recommended",
                                                                   "fallback", "not_steerable",
                                                                   "max_behaviours_at_one_condition")}
                    for k, v in R.items()}))


if __name__ == "__main__":
    main()
