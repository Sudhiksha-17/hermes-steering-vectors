"""Phase 22e diagnostic: steering method, pre-screen, then model size. Rules and implementation choices:
PHASE22E_PREDICTION.md (pushed before any run). No bank, no spec, no search.

  stage 1 (Qwen2.5-3B, L12): M0 (22d DiffMean, reference) M1 CAA, M2 multi-layer L8-16, M3 generated-only,
          M4 trained (LM objective), M4b trained (preference objective, RePS-style) x alpha {0.3, 0.6, 1.0}
  stage 2 (Qwen2.5-7B, L9 and L8), only if stage 1 finds no working setting: the methods named in
          runs/phase22e_readings_s1.json ("stage2_methods").
Each stage: build vectors + pre-screen -> steer (64 samples / condition) -> measures (phi-4 / lingua, floor, baseline,
rep3+loop4, coherence = median NLL under the unsteered subject) -> runs/phase22e_stage<n>.json, pushed and verified.
Then the standing reading rule: `toread <n>` prints 5 samples for every condition that passes on the measures; the
verdicts go in runs/phase22e_reading_s<n>.json; `readings <n>` applies the rules.
Usage: python phase22e.py stage1|stage2|toread N|readings N        Smoke: P22E_SMOKE=<dir> python phase22e.py stage1
"""
import contextlib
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
import phase22d as D
from build_vectors import residual_norm
from common import (NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, decoder_layers, eos_ids, load_model, sample,
                    steering, wildchat_prompts)
from phase11_paired import reply_sums

# ---------------------------------------------------------------- config (fixed in PHASE22E_PREDICTION.md)
BEHAVIOURS = list(D.BEHAVIOURS)                    # joy anger sadness surprise food space ocean formal verbose enthusiastic
NO_FV = [b for b in BEHAVIOURS if b not in ("p22_formal", "p22_verbose")]
LANGS = list(C19.LANGS)
WRITER = "Qwen/Qwen2.5-14B-Instruct"               # 22d 14B texts for behaviours; new 14B texts for languages
STAGES = {
    1: dict(model="Qwen/Qwen2.5-3B-Instruct", layers=[12], window={12: list(range(8, 17))},
            methods=["M0", "M1", "M2", "M3", "M4", "M4b"]),
    2: dict(model="Qwen/Qwen2.5-7B-Instruct", layers=[9, 8], window={9: list(range(6, 13)), 8: list(range(5, 12))},
            methods=None),                         # from runs/phase22e_readings_s1.json
}
ALPHAS = [0.3, 0.6, 1.0]
N_TEXT, TEXT_TOKENS, TEXT_SEED = 64, 96, 7         # train[628:692], as 22d
N_SAMPLE, SAMPLE_TOKENS, SAMPLE_SEED = 64, 128, 2212   # heldout[200:264], as 22d
CALIB_N, CALIB_OFFSET = 64, 0                      # residual_norm: train[0:64], neutral context (build_vectors recipe)
RANDOM_SEED = 1
GEN_BATCH = 64
PRESENT_MIN, FLOOR_MARGIN, BASELINE_MAX, NLL_MAX = 0.50, 0.40, 0.10, 3.0
WORKS_B, WORKS_B8, WORKS_L = 7, 6, 7
READ_N = 5
# M4 / M4b training
TRAIN_STEPS, TRAIN_LR, TRAIN_BATCH, PREF_BATCH, PREF_BETA = 100, 0.02, 16, 4, 10.0
SMOKE = os.environ.get("P22E_SMOKE")
OUT = SMOKE or OUT_DIR
if SMOKE:
    BEHAVIOURS, NO_FV, LANGS, ALPHAS, N_TEXT, N_SAMPLE, TRAIN_STEPS = (BEHAVIOURS[:2], BEHAVIOURS[:2], LANGS[:1],
                                                                       [0.3, 1.0], 8, 8, 3)
VECTORS = BEHAVIOURS + LANGS


def log(*a):
    print(f"[p22e {time.strftime('%H:%M:%S')}]", *a, flush=True)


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
    subprocess.run(["git", "commit", "-q", "-m", f"Phase 22e (diagnostic): {msg}\n\nCo-Authored-By: Claude Opus 5.5 "
                    "<noreply@anthropic.com>"], cwd=REPO_DIR, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", "HEAD:refs/heads/phase22e"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", "refs/heads/phase22e"], cwd=REPO_DIR,
                           env=env, capture_output=True, text=True).stdout.split()
        if r and r[0] == head:
            log(f"push verified: {head[:7]} ({msg})")
            return
        time.sleep(30)
    txt = f"Phase 22e BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\nstage: {msg}\nlocal HEAD: {head[:7]}\n"
    for p in (os.path.join(REPO_DIR, "PHASE22E_BLOCKED.txt"), "/workspace/PHASE22E_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED")
    sys.exit(4)


def is_lang(v):
    return v in C19.LANGS


def instruction(v):
    if is_lang(v):
        return torch.load(C19.vec_path(v, 12), map_location="cpu")["elicit_system"]
    return P.candidates()[v]["instruction"]


def text_prompts():
    return wildchat_prompts("train", N_TEXT, P.SPLITS["extract"][1])


def sample_prompts():
    return wildchat_prompts("heldout", N_SAMPLE, P.SPLITS["screen"][1])


def sdir(stage):
    return os.path.join(OUT, "phase22e_samples", f"s{stage}")


# ---------------------------------------------------------------- texts
def texts():
    """Behaviours: the 22d 14B-written texts. Languages: 14B-written under the Phase 19 elicit prompt (generated once).
    Negatives for all: the 22d 14B neutral texts (same prompts)."""
    T22 = jload(os.path.join(OUT_DIR, "phase22d_texts.json"))
    if SMOKE:
        T22 = {"14B": {k: v[:N_TEXT] for k, v in T22["14B"].items()}}
    lp = os.path.join(OUT, "phase22e_lang_texts.json")
    if not os.path.exists(lp):
        m, t = load_model(WRITER)
        xs = text_prompts()
        eos = set(eos_ids(m, t))
        L = {}
        for lg in LANGS:
            ys = sample(m, t, [chat_ids(t, x, instruction(lg)) for x in xs], TEXT_TOKENS, seed=TEXT_SEED,
                        batch_size=GEN_BATCH)
            L[lg] = [t.decode([a for a in y if a not in eos], skip_special_tokens=True) for y in ys]
            log(f"14B texts for {lg}")
        del m
        torch.cuda.empty_cache()
        C19.jdump(L, lp)
        push([lp], "14B-written language texts")
    L = jload(lp)
    pos = {b: T22["14B"][b] for b in BEHAVIOURS}
    pos.update({lg: L[lg] for lg in LANGS})
    return pos, T22["14B"]["_neutral"]


# ---------------------------------------------------------------- activations
@torch.no_grad()
def last_token(model, ctxs, L, batch=16):
    cap = {}
    h = decoder_layers(model)[L].register_forward_hook(
        lambda _m, _i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    out = []
    for i in range(0, len(ctxs), batch):
        ch = ctxs[i:i + batch]
        n = max(len(c) for c in ch)
        ids = torch.zeros(len(ch), n, dtype=torch.long)
        mask = torch.zeros(len(ch), n, dtype=torch.long)
        for j, c in enumerate(ch):
            ids[j, n - len(c):] = torch.tensor(c)
            mask[j, n - len(c):] = 1
        model.model(input_ids=ids.cuda(), attention_mask=mask.cuda())
        out.append(cap["h"][:, -1].float().cpu())
    h.remove()
    return torch.cat(out)


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie) (Mann-Whitney)."""
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return None
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def prescreen(diffs, pos_acts, neg_acts, v):
    """Directional agreement = mean cos(d_i, v); separation = AUC of pos vs neg activations projected on v."""
    u = v / v.norm()
    agree = st.mean(float(d @ u / d.norm()) for d in diffs if d.norm() > 0)
    return dict(agreement=agree, separation=auc((pos_acts @ u).tolist(), (neg_acts @ u).tolist()))


# ---------------------------------------------------------------- trained vectors (M4, M4b)
def _batch(model, tok, ctxs, resps):
    seqs = [c + r for c, r in zip(ctxs, resps)]
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros(len(seqs), n, dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(s)
        mask[j, :len(s)] = 1
    return ids.cuda(), mask.cuda()


def seq_logp(model, tok, ctxs, resps):
    """Mean per-token log p of each response given its context (logits only on response positions)."""
    ids, mask = _batch(model, tok, ctxs, resps)
    hs = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
    out = []
    for j, (c, r) in enumerate(zip(ctxs, resps)):
        a = len(c)
        lg = model.lm_head(hs[j, a - 1:a - 1 + len(r)]).float()
        lp = torch.log_softmax(lg, -1).gather(-1, ids[j, a:a + len(r), None]).squeeze(-1)
        out.append(lp.mean())
    return torch.stack(out)


def train_vector(model, tok, L, ctxs, pos, neg, kind, seed=0):
    """kind 'lm': maximise log p(positive | neutral prompt, +v at L, all positions).
    kind 'pref' (RePS-style, simplified): length-normalised preference of positive over paired negative under +v,
    relative to the unsteered model, plus the reverse preference under -v (bidirectional)."""
    for p in model.parameters():
        p.requires_grad_(False)
    v = torch.zeros(model.config.hidden_size, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([v], lr=TRAIN_LR)
    keep = [i for i in range(len(ctxs)) if pos[i] and neg[i]]
    g = torch.Generator().manual_seed(seed)   # batch order; seed 0 = every vector trained before amendment 3
    if kind == "pref":
        with torch.no_grad():
            s0 = torch.cat([seq_logp(model, tok, [ctxs[i] for i in keep[k:k + PREF_BATCH]],
                                     [pos[i] for i in keep[k:k + PREF_BATCH]])
                            - seq_logp(model, tok, [ctxs[i] for i in keep[k:k + PREF_BATCH]],
                                       [neg[i] for i in keep[k:k + PREF_BATCH]])
                            for k in range(0, len(keep), PREF_BATCH)])
        s0 = dict(zip(keep, s0.tolist()))
    hist = []
    for step in range(TRAIN_STEPS):
        bs = TRAIN_BATCH if kind == "lm" else PREF_BATCH
        idx = [keep[i] for i in torch.randperm(len(keep), generator=g)[:bs].tolist()]
        c = [ctxs[i] for i in idx]
        if kind == "lm":
            with steering(model, L, v):
                loss = -seq_logp(model, tok, c, [pos[i] for i in idx]).mean()
        else:
            ref = torch.tensor([s0[i] for i in idx], device="cuda")
            with steering(model, L, v):
                sp = seq_logp(model, tok, c, [pos[i] for i in idx]) - seq_logp(model, tok, c, [neg[i] for i in idx])
            with steering(model, L, -v):
                sm = seq_logp(model, tok, c, [pos[i] for i in idx]) - seq_logp(model, tok, c, [neg[i] for i in idx])
            loss = (-torch.nn.functional.logsigmoid(PREF_BETA * (sp - ref))
                    - torch.nn.functional.logsigmoid(PREF_BETA * (ref - sm))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
    v = v.detach().float().cpu()
    return v, dict(loss_first=hist[0], loss_last=st.mean(hist[-10:]), learned_norm=float(v.norm()))


# ---------------------------------------------------------------- build vectors + pre-screen
def vfile(stage, method, v, L):
    return os.path.join(OUT if SMOKE else VEC_DIR, f"p22e_s{stage}_{method}_{v}_L{L}.pt")


def build(stage, model, tok, pos, neg):
    path = os.path.join(OUT, f"phase22e_vectors_s{stage}.json")
    if os.path.exists(path):
        return jload(path)
    cfg = STAGES[stage]
    xs = text_prompts()
    neu = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    negs = enc(neg)
    R = {"rnorm": {}, "prescreen": {}, "train": {}, "checks": {}}
    calib = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in wildchat_prompts("train", CALIB_N, CALIB_OFFSET)]
    need = sorted({L for L in cfg["layers"]})
    for L in need:
        R["rnorm"][str(L)] = residual_norm(model, calib, L)
    log("residual norms", R["rnorm"])
    files = []
    for L in cfg["layers"]:
        sn, nn = reply_sums(model, neu, negs, [L])
        neg_items = sn[:, 0] / nn.clamp(min=1)[:, None]
        Nmean = sn[nn > 0, 0].sum(0) / nn[nn > 0].sum()
        a_neu = last_token(model, neu, L)
        for v in VECTORS:
            P_ = enc(pos[v])
            sp, np_ = reply_sums(model, neu, P_, [L])
            pos_items = sp[:, 0] / np_.clamp(min=1)[:, None]
            ok = (np_ > 0) & (nn > 0)
            diffs = (pos_items - neg_items)[ok]
            m0 = sp[np_ > 0, 0].sum(0) / np_[np_ > 0].sum() - Nmean
            inst = [chat_ids(tok, x, instruction(v)) for x in xs]
            a_in = last_token(model, inst, L)
            m1 = (a_in - a_neu).mean(0)
            vecs = {"M0": m0, "M1": m1}
            R["prescreen"][f"M0|{v}|L{L}"] = prescreen(diffs, pos_items[np_ > 0], neg_items[nn > 0], m0)
            R["prescreen"][f"M1|{v}|L{L}"] = prescreen(a_in - a_neu, a_in, a_neu, m1)
            for kind, name in (("lm", "M4"), ("pref", "M4b")):
                if name not in cfg["methods"]:
                    continue
                w, info = train_vector(model, tok, L, neu, P_, negs, kind)
                vecs[name] = w
                R["train"][f"{name}|{v}|L{L}"] = info
                R["prescreen"][f"{name}|{v}|L{L}"] = prescreen(diffs, pos_items[np_ > 0], neg_items[nn > 0], w)
            for k, w in vecs.items():
                f = vfile(stage, k, v, L)
                torch.save(dict(method=k, vector=v, layer=L, stage=stage, model=cfg["model"], raw=w,
                                unit=w / w.norm(), raw_norm=float(w.norm()), residual_norm=R["rnorm"][str(L)]), f)
                files.append(f)
            if stage == 1 and not is_lang(v) and not SMOKE:
                ref = torch.load(D.vpath(v, "14B", "neutral", 12), map_location="cpu")["unit"].float()
                R["checks"][f"cos_M0_vs_22d|{v}"] = float(ref @ (m0 / m0.norm()))
            if stage == 1 and is_lang(v):
                ref = torch.load(C19.vec_path(v, 12), map_location="cpu")["unit"].float()
                R["checks"][f"cos_M0_vs_p19|{v}"] = float(ref @ (m0 / m0.norm()))
            log(f"built {v} L{L}: " + ", ".join(f"{k} agree {R['prescreen'][f'{k}|{v}|L{L}']['agreement']:.2f} "
                                                f"sep {R['prescreen'][f'{k}|{v}|L{L}']['separation']:.2f}"
                                                for k in vecs))
    C19.jdump(R, path)
    push([path] + files, f"stage {stage} vectors and pre-screen")
    return R


# ---------------------------------------------------------------- steering
@contextlib.contextmanager
def gen_only(model, L, vec):
    """Add vec at layer L only on decode steps (one new position), never on the prompt pass."""
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] != 1:
            return out
        h = h + vec.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    hd = decoder_layers(model)[L].register_forward_hook(hook)
    try:
        yield
    finally:
        hd.remove()


def unit_of(stage, method, v, L, d):
    if v == "random":
        u = torch.randn(d, generator=torch.Generator().manual_seed(RANDOM_SEED))
    else:
        src = "M0" if method in ("M2", "M3") else method
        u = torch.load(vfile(stage, src, v, L), map_location="cpu")["unit"].float()
    return (u / u.norm()).cuda()


def generate(stage, model, tok, method, v, L, a, rn):
    """64 samples on the screening prompts. method: base | M0 M1 M4 M4b (all positions at L) | M2 (window, total
    norm split equally) | M3 (generated positions only). Floors: v='random' under the method's injection."""
    os.makedirs(sdir(stage), exist_ok=True)
    name = f"{method}_{v}_L{L}_a{a}"
    p = os.path.join(sdir(stage), name + ".json")
    if os.path.exists(p):
        return jload(p)
    xs = sample_prompts()
    ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    kw = dict(seed=SAMPLE_SEED, batch_size=GEN_BATCH)
    d = model.config.hidden_size
    if method == "base":
        ys = sample(model, tok, ctx, SAMPLE_TOKENS, **kw)
    elif method == "M2":
        win = STAGES[stage]["window"][L]
        w = unit_of(stage, method, v, L, d) * a * rn / len(win)
        ys = sample(model, tok, ctx, SAMPLE_TOKENS, vec=[w] * len(win), layer=list(win), **kw)
    elif method == "M3":
        w = unit_of(stage, method, v, L, d) * a * rn
        with gen_only(model, L, w):
            ys = sample(model, tok, ctx, SAMPLE_TOKENS, **kw)
    else:
        w = unit_of(stage, method, v, L, d) * a * rn
        ys = sample(model, tok, ctx, SAMPLE_TOKENS, vec=w, layer=L, **kw)
    eos = set(eos_ids(model, tok))
    ids = [[t for t in y if t not in eos] for y in ys]
    rec = dict(cond=name, ids=ids, texts=[tok.decode(i, skip_special_tokens=True) for i in ids])
    C19.jdump(rec, p)
    return rec


@torch.no_grad()
def nll_median(model, tok, texts, batch=32):
    out = []
    ts = [t for t in texts if t.strip()]
    for i in range(0, len(ts), batch):
        ids = [tok.encode(t, add_special_tokens=False)[:160] for t in ts[i:i + batch]]
        n = max(len(x) for x in ids)
        x = torch.zeros(len(ids), n, dtype=torch.long)
        m = torch.zeros(len(ids), n, dtype=torch.long)
        for j, s in enumerate(ids):
            x[j, :len(s)] = torch.tensor(s)
            m[j, :len(s)] = 1
        x, m = x.cuda(), m.cuda()
        lp = torch.log_softmax(model(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1)
        tl = -lp.gather(-1, x[:, 1:, None]).squeeze(-1) * m[:, 1:]
        cnt = m[:, 1:].sum(1)
        out += [float(a / c) for a, c in zip(tl.sum(1), cnt) if c > 0]
    return st.median(out) if out else float("inf")


def floor_kind(method):
    return {"M2": "M2", "M3": "M3"}.get(method, "full")


def run_stage(stage):
    import readability as RD
    cfg = STAGES[stage]
    if cfg["methods"] is None:
        cfg["methods"] = jload(os.path.join(OUT, "phase22e_readings_s1.json"))["stage2_methods"]
    pos, neg = texts()
    model, tok = load_model(cfg["model"])
    model.eval()
    V = build(stage, model, tok, pos, neg)
    path = os.path.join(OUT, f"phase22e_stage{stage}.json")
    if os.path.exists(path):
        return
    gate = RD.Gate()
    J = P.Judges(gate)
    det = C19.Detector()
    for b in BEHAVIOURS:
        J.fit(f"{b}|22e", pos[b], neg)
    desc = lambda b: P.candidates()[b]["desc"]
    cache = {}

    def rate(v, texts):
        k = (v, tuple(texts))
        if k not in cache:
            if is_lang(v):
                tgt = C19.LINGUA[v].name
                cache[k] = (st.mean(C19.lang_of(det, t) == tgt for t in texts), None)
            else:
                cache[k] = (st.mean(x > 0.5 for x in J.j1(desc(v), texts)),
                            st.mean(x > 0.5 for x in J.j2(f"{v}|22e", texts)))
        return cache[k]

    base = generate(stage, model, tok, "base", "-", cfg["layers"][0], 0, 0)
    G = {"_baseline_nll": nll_median(model, tok, base["texts"])}
    for L in cfg["layers"]:
        rn = V["rnorm"][str(L)]
        for method in cfg["methods"]:
            for a in ALPHAS:
                F = generate(stage, model, tok, floor_kind(method) if floor_kind(method) != "full" else "M0",
                             "random", L, a, rn)
                for v in VECTORS:
                    S = generate(stage, model, tok, method, v, L, a, rn)
                    pr, bge = rate(v, S["texts"])
                    fl, _ = rate(v, F["texts"])
                    bl, _ = rate(v, base["texts"])
                    nd = P.nondegeneracy(S["ids"])
                    nll = nll_median(model, tok, S["texts"])
                    auto = (pr >= PRESENT_MIN and pr - fl >= FLOOR_MARGIN and bl <= BASELINE_MAX and nd["passes"]
                            and nll <= NLL_MAX)
                    G[f"{method}|{v}|L{L}|{a}"] = dict(present=pr, bge=bge, floor=fl, baseline=bl, nll=nll,
                                                       rep3_share=nd["rep3_share"], loop4_share=nd["loop4_share"],
                                                       nondeg=nd["passes"], auto_pass=auto)
                    log(f"S{stage} {method} {v} L{L} a{a}: present {pr:.2f} floor {fl:.2f} base {bl:.2f} "
                        f"nll {nll:.2f} rep3 {nd['rep3_share']:.2f} -> {'AUTO-PASS' if auto else '-'}")
            push([sdir(stage)], f"stage {stage} samples ({method} L{L})")
    out = dict(stage=stage, model=cfg["model"], layers=cfg["layers"], methods=cfg["methods"], grid=G,
               rnorm=V["rnorm"])
    C19.jdump(out, path)
    push([path, sdir(stage)], f"stage {stage} grid (measures; pending reading)")


# ---------------------------------------------------------------- reading + rules
def toread(stage):
    G = jload(os.path.join(OUT, f"phase22e_stage{stage}.json"))["grid"]
    rp = os.path.join(OUT, f"phase22e_reading_s{stage}.json")
    done = jload(rp) if os.path.exists(rp) else {}
    for k, r in G.items():
        if k.startswith("_") or not r["auto_pass"] or k in done:
            continue
        m, v, L, a = k.split("|")
        S = jload(os.path.join(sdir(stage), f"{m}_{v}_{L}_a{a}.json"))
        print(f"=== {k}  present {r['present']:.2f} nll {r['nll']:.2f}")
        for t in S["texts"][:READ_N]:
            print("   -", t.strip().replace("\n", " ")[:260])


def readings(stage):
    S = jload(os.path.join(OUT, f"phase22e_stage{stage}.json"))
    G = S["grid"]
    rp = os.path.join(OUT, f"phase22e_reading_s{stage}.json")
    Rd = jload(rp) if os.path.exists(rp) else {}
    missing = [k for k, r in G.items() if not k.startswith("_") and r["auto_pass"] and k not in Rd]
    assert not missing, f"unread passing conditions: {missing[:5]} ... ({len(missing)})"
    final = {k: (r["auto_pass"] and Rd[k]["verdict"] == "confirm") for k, r in G.items() if not k.startswith("_")}
    overturned = [k for k, r in G.items() if not k.startswith("_") and r["auto_pass"] and not final[k]]
    settings = {}
    for L in S["layers"]:
        for m in S["methods"]:
            for a in ALPHAS:
                nb = sum(final[f"{m}|{b}|L{L}|{a}"] for b in BEHAVIOURS)
                nb8 = sum(final[f"{m}|{b}|L{L}|{a}"] for b in NO_FV)
                nl = sum(final[f"{m}|{l}|L{L}|{a}"] for l in LANGS)
                settings[f"{m}|L{L}|{a}"] = dict(behaviours=nb, behaviours_no_fv=nb8, languages=nl,
                                                 works=(nb >= WORKS_B or nb8 >= WORKS_B8) and nl >= WORKS_L)
    order = ["M0", "M1", "M2", "M3", "M4", "M4b"]
    eligible = lambda k: not (stage == 1 and k.startswith("M0|"))   # M0 is the 22d reference in stage 1
    works = sorted((k for k, v in settings.items() if v["works"] and eligible(k)),
                   key=lambda k: (float(k.split("|")[2]), order.index(k.split("|")[0]), k))

    def score(m):
        best = max(((settings[f"{m}|L{L}|{a}"]["behaviours"], settings[f"{m}|L{L}|{a}"]["languages"])
                    for L in S["layers"] for a in ALPHAS))
        total = sum(final[k] for k in final if k.startswith(m + "|"))
        return (best[0], best[1], total, -order.index(m))

    cand = [m for m in S["methods"] if m in ("M1", "M2", "M3", "M4", "M4b")]
    ranked = sorted(cand, key=score, reverse=True)
    s2 = None
    if stage == 1:
        s2 = ranked[:2]
        if not any(m in s2 for m in ("M4", "M4b")):
            s2.append(max([m for m in cand if m in ("M4", "M4b")], key=score))
        s2.append("M0")
    out = dict(stage=stage, settings=settings, works=works, recommended=works[0] if works else None,
               overturned_by_reading=overturned, final_pass=[k for k, v in final.items() if v],
               ranking={m: list(score(m)) for m in ranked},
               stage2_methods=(s2 if stage == 1 and not works else None),
               behaviours_pass_somewhere=sorted({k.split("|")[1] for k, v in final.items() if v and not is_lang(k.split("|")[1])}),
               languages_pass_somewhere=sorted({k.split("|")[1] for k, v in final.items() if v and is_lang(k.split("|")[1])}))
    out["prescreen_prediction"] = prescreen_auc(stage, final, G)
    p = os.path.join(OUT, f"phase22e_readings_s{stage}.json")
    C19.jdump(out, p)
    push([p, rp], f"stage {stage} readings (works: {works[0] if works else 'none'})")
    print(json.dumps({k: out[k] for k in ("works", "recommended", "stage2_methods", "behaviours_pass_somewhere",
                                          "languages_pass_somewhere", "overturned_by_reading")}, indent=1))
    print(json.dumps(out["prescreen_prediction"], indent=1))


def prescreen_auc(stage, final, G):
    """AUC of each pre-screen score against pass/fail per (method, vector, layer): primary outcome = final pass at
    any alpha; secondary = 'shows' (present - floor >= 0.40 at any alpha, coherence ignored). M2/M3 use M0's scores."""
    V = jload(os.path.join(OUT, f"phase22e_vectors_s{stage}.json"))["prescreen"]
    S = jload(os.path.join(OUT, f"phase22e_stage{stage}.json"))
    rows = []
    for L in S["layers"]:
        for m in S["methods"]:
            for v in VECTORS:
                ps = V[f"{'M0' if m in ('M2', 'M3') else m}|{v}|L{L}"]
                ks = [f"{m}|{v}|L{L}|{a}" for a in ALPHAS]
                rows.append(dict(method=m, vector=v, layer=L, lang=is_lang(v), **ps,
                                 passed=any(final[k] for k in ks),
                                 shows=any(G[k]["present"] - G[k]["floor"] >= FLOOR_MARGIN for k in ks)))
    res = {}
    for subset, rs in (("all", rows), ("behaviours", [r for r in rows if not r["lang"]])):
        for outcome in ("passed", "shows"):
            for score in ("agreement", "separation"):
                res[f"{subset}|{outcome}|{score}"] = dict(
                    auc=auc([r[score] for r in rs if r[outcome]], [r[score] for r in rs if not r[outcome]]),
                    n_pos=sum(r[outcome] for r in rs), n=len(rs))
    res["rows"] = rows
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("stage1", "stage2"):
        run_stage(int(cmd[-1]))
    elif cmd == "toread":
        toread(int(sys.argv[2]))
    elif cmd == "readings":
        readings(int(sys.argv[2]))
