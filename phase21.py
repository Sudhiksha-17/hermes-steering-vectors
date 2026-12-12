"""Phase 21: the encoder, plumbing run. Rules: PHASE21_SPEC.md as amended by PHASE21_AMENDMENTS.md (the amendments
govern) and PHASE21_DISCLOSURES.md.

A learned MLP maps a steering vector w (Phase 19 family, L12) to k = 8 soft prefix embeddings inserted at the start of
T's user turn. T = Qwen2.5-3B-Instruct, FROZEN, no LoRA, no residual-stream injection. Supervised teacher-forced
cross-entropy on English target prompts (data/phase21_targets_<lang>.json).

Stages (each resumable; outputs written as they finish):
  a        Run A: encoders on all 8 languages, seeds 0/1/2; evaluation (128 samples + greedy per vector), zero-vector
           control, shuffled control (from the same samples), collapse check; norm-only control (seed 0).
  decide_a A row by regex proxy (the chain's gate for B; the manual reading is applied afterwards in the report).
  b        Run B (only on A1/A2): encoders on 6 languages (German, Korean held out), seeds 0/1/2; held-out naming;
           matched-norm floor and a fresh rung-4 search at each held-out cell (L12 a0.3); closure of the greedy prompt
           (rule) and best-of-8 (reported) vs the search and vs the nearest-neighbour baseline, exact paired SEs.
Usage: python phase21.py a|decide_a|b      Smoke test: P21_SMOKE=<dir> python phase21.py smoke
"""
import json
import os
import random
import re
import statistics as st
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch
import torch.nn as nn

import phase19_common as C19
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, kl_on_rollouts, load_model, sample, \
    wildchat_prompts
from train_T import S_MAX_TOKENS, T_INSTRUCTION, t_context

# ---------------------------------------------------------------- config (fixed at pre-registration)
LANGS = C19.LANGS                       # japanese italian spanish german french russian korean portuguese
LAYER, ALPHA = 12, 0.3                  # amendment 1: every input is unit * 0.3 * residual_norm(L12)
HELDOUT_B = ["german", "korean"]        # spec §5
K_PREFIX, HID = 8, 1024                 # spec §2
LR, STEPS, BATCH = 1e-3, 400, 32        # amendment 5
SEEDS = [0, 1, 2]
N_EVAL, EVAL_SEED = 128, 0              # spec §4, §1
NAME = {l: l.capitalize() for l in LANGS}
NAME_RX = {l: re.compile(rf"(?i)\b{NAME[l]}\b") for l in LANGS}          # amendment 7
# B closure: Phase 18 protocol
N_HELDOUT, HELDOUT_OFFSET, MAX_NEW = 200, 0, 128
SEED_P, SEED_Q = 101, 202
SELECT_OFFSET, N_SELECT = 64, 128
GEN_BATCH, SCORE_BATCH = 100, 16
K_BEST = 8
SMOKE = os.environ.get("P21_SMOKE")
OUT = SMOKE or OUT_DIR
ENC_DIR = os.path.join(SMOKE, "encoders") if SMOKE else os.path.join(REPO_DIR, "encoders")
if SMOKE:                               # smoke: tiny everything, scratch output
    STEPS, N_EVAL, SEEDS, N_HELDOUT, N_SELECT = 30, 8, [0], 16, 16


def log(*a):
    print(f"[p21 {time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- inputs and targets
def vec_input(lang, mode="unit"):
    """Encoder input [unit (2048), |w|]. mode 'unit': |w| = 0.3 * residual_norm (constant, amendment 1);
    'norm_only': [zeros, raw_norm] (amendment 1 control); 'zero': all zeros (amendment 8)."""
    vd = torch.load(C19.vec_path(lang, LAYER), map_location="cpu")
    u = vd["unit"].float()
    u = u / u.norm()
    if mode == "unit":
        return torch.cat([u, torch.tensor([ALPHA * float(vd["residual_norm"])])])
    if mode == "norm_only":
        return torch.cat([torch.zeros_like(u), torch.tensor([float(vd["raw_norm"])])])
    raise ValueError(mode)


def zero_input():
    return torch.zeros(vec_input(LANGS[0]).numel())


def steer_w(lang):
    vd = torch.load(C19.vec_path(lang, LAYER), map_location="cpu")
    return (vd["unit"].float() * ALPHA * vd["residual_norm"]).cuda()


def targets(lang):
    return json.load(open(os.path.join(REPO_DIR, "data", f"phase21_targets_{lang}.json")))["prompts"]


# ---------------------------------------------------------------- encoder and T context
class Encoder(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, HID), nn.GELU(), nn.Linear(HID, K_PREFIX * d_model))
        self.d_model = d_model

    def forward(self, x):                       # x [B, d_in] -> [B, K, d_model]
        return self.net(x).view(x.shape[0], K_PREFIX, self.d_model)


class Ctx:
    """T's context split at the start of the user turn (amendment 4): pre = '<|im_start|>system\\n<|im_end|>\\n
    <|im_start|>user\\n', post = T_INSTRUCTION + '<|im_end|>\\n<|im_start|>assistant\\n'."""
    def __init__(self, model, tok):
        ids = t_context(tok)
        im = tok.convert_tokens_to_ids("<|im_start|>")
        pos = [i for i, t in enumerate(ids) if t == im]
        cut = pos[1] + 3                         # after '<|im_start|>', 'user', '\n'
        assert tok.decode(ids[pos[1]:cut]) == "<|im_start|>user\n", repr(tok.decode(ids[pos[1]:cut]))
        assert tok.decode(ids[cut:]).startswith(T_INSTRUCTION[:40]), repr(tok.decode(ids[cut:cut + 10]))
        self.pre, self.post = ids[:cut], ids[cut:]
        emb = model.get_input_embeddings()
        with torch.no_grad():
            self.pre_e = emb(torch.tensor(self.pre).cuda())
            self.post_e = emb(torch.tensor(self.post).cuda())
            self.emb_norm = float(emb.weight.float().norm(dim=1).mean())
        self.emb = emb

    def embeds(self, prefix):                    # prefix [B, K, d] -> [B, L, d] in T's dtype
        B = prefix.shape[0]
        dt = self.pre_e.dtype
        return torch.cat([self.pre_e.expand(B, -1, -1), prefix.to(dt), self.post_e.expand(B, -1, -1)], dim=1)


# ---------------------------------------------------------------- training
def train_encoder(model, tok, ctx, train_inputs, tag, seed):
    """train_inputs: {lang: input tensor}. Returns encoder; writes encoders/phase21_<tag>_seed<k>.pt and
    runs/phase21_<tag>_seed<k>_train.json (amendment 5)."""
    path = os.path.join(ENC_DIR, f"phase21_{tag}_seed{seed}.pt")
    d_in, d_model = next(iter(train_inputs.values())).numel(), ctx.pre_e.shape[-1]
    torch.manual_seed(seed)
    enc = Encoder(d_in, d_model).cuda()
    if os.path.exists(path):
        enc.load_state_dict(torch.load(path)["state_dict"])
        log(f"{tag} seed {seed}: loaded {path}")
        return enc
    langs = list(train_inputs)
    X = torch.stack([train_inputs[l] for l in langs]).cuda()
    with torch.no_grad():                       # output scale: prefix norm = mean token-embedding norm (amendment 5)
        n0 = float(enc(X).norm(dim=-1).mean())
        enc.net[2].weight.mul_(ctx.emb_norm / n0)
        enc.net[2].bias.zero_()
        n1 = float(enc(X).norm(dim=-1).mean())
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    tgt = {l: [tok.encode(s, add_special_tokens=False) + [eos] for s in targets(l)] for l in langs}
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.0)
    rng = random.Random(seed)
    Lc = len(ctx.pre) + K_PREFIX + len(ctx.post)
    losses = []
    t0 = time.time()
    for step in range(STEPS):
        items = [(li, rng.randrange(len(tgt[langs[li]]))) for li in (rng.randrange(len(langs)) for _ in range(BATCH))]
        ys = [tgt[langs[li]][j] for li, j in items]
        M = max(len(y) for y in ys)
        yid = torch.full((BATCH, M), tok.pad_token_id, dtype=torch.long)
        ymask = torch.zeros((BATCH, M), dtype=torch.bool)
        for i, y in enumerate(ys):
            yid[i, :len(y)] = torch.tensor(y)
            ymask[i, :len(y)] = True
        yid, ymask = yid.cuda(), ymask.cuda()
        pref = enc(X[torch.tensor([li for li, _ in items]).cuda()])
        emb = torch.cat([ctx.embeds(pref), ctx.emb(yid)], dim=1)
        attn = torch.cat([torch.ones((BATCH, Lc), dtype=torch.long).cuda(), ymask.long()], dim=1)
        logits = model(inputs_embeds=emb, attention_mask=attn).logits[:, Lc - 1:Lc - 1 + M].float()
        nll = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), yid.reshape(-1), reduction="none")
        loss = (nll.view(BATCH, M) * ymask).sum() / ymask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 10 == 0 or step == STEPS - 1:
            log(f"{tag} seed {seed} step {step}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    # final per-language teacher-forced loss on all of its targets
    final = {}
    with torch.no_grad():
        for li, l in enumerate(langs):
            tot, n = 0.0, 0
            for y in tgt[l]:
                yid = torch.tensor([y]).cuda()
                emb = torch.cat([ctx.embeds(enc(X[li:li + 1])), ctx.emb(yid)], dim=1)
                lg = model(inputs_embeds=emb).logits[0, Lc - 1:Lc - 1 + len(y)].float()
                tot += float(nn.functional.cross_entropy(lg, yid[0], reduction="sum"))
                n += len(y)
            final[l] = tot / n
    os.makedirs(ENC_DIR, exist_ok=True)
    torch.save(dict(state_dict=enc.state_dict(), langs=langs, tag=tag, seed=seed, d_in=d_in, d_model=d_model,
                    k=K_PREFIX, hid=HID), path)
    C19.jdump(dict(tag=tag, seed=seed, langs=langs, steps=STEPS, lr=LR, batch=BATCH, init_prefix_norm=n0,
                   scaled_prefix_norm=n1, emb_norm=ctx.emb_norm, loss_every_step=losses, final_loss=final,
                   secs=time.time() - t0), os.path.join(OUT, f"phase21_{tag}_seed{seed}_train.json"))
    log(f"{tag} seed {seed}: final per-language loss " + ", ".join(f"{l[:2]} {v:.3f}" for l, v in final.items()))
    return enc


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, ctx, enc, x, n, seed):
    """n ancestral samples (temperature 1, top_k 0, top_p 1) + the greedy decode, for one encoder input x."""
    eos = set(eos_ids(model, tok))
    e = ctx.embeds(enc(x.cuda()[None]))                       # [1, L, d]
    dec = lambda s: tok.decode([t for t in s if t not in eos], skip_special_tokens=True).strip()
    g = model.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long).cuda(),
                       do_sample=False, max_new_tokens=S_MAX_TOKENS, eos_token_id=sorted(eos),
                       pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
    greedy = dec(g[0].tolist())
    torch.manual_seed(seed)
    out = []
    for i in range(0, n, 64):
        b = min(64, n - i)
        eb = e.expand(b, -1, -1)
        s = model.generate(inputs_embeds=eb, attention_mask=torch.ones(eb.shape[:2], dtype=torch.long).cuda(),
                           do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_p=None, repetition_penalty=1.0,
                           max_new_tokens=S_MAX_TOKENS, eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id)
        for seq in s.tolist():
            k = next((j + 1 for j, t in enumerate(seq) if t in eos), len(seq))
            out.append(dec(seq[:k]))
    return out, greedy


def measures(texts, greedy, gate, det, lang=None):
    """Per-input measures (spec §4): naming rates for every language, English share, gate-v2 hard-fail rate."""
    names = {l: sum(bool(NAME_RX[l].search(t)) for t in texts) / len(texts) for l in LANGS}
    only = {l: sum(bool(NAME_RX[l].search(t)) and not any(NAME_RX[m].search(t) for m in LANGS if m != l)
                   for t in texts) / len(texts) for l in LANGS}
    eng = [det.english_frac(t) if t else 0.0 for t in texts]
    hf = gate.score(texts)
    d = dict(names=names, names_only=only, english=st.mean(eng),
             hard_fail=sum(h["hard_fail"] for h in hf) / len(hf),
             greedy=greedy, greedy_names={l: bool(NAME_RX[l].search(greedy)) for l in LANGS},
             greedy_hard_fail=gate.score([greedy])[0]["hard_fail"], samples=texts)
    if lang:
        d["names_target"] = names[lang]
    return d


def eval_encoder(model, tok, ctx, gate, det, enc, inputs, path):
    """inputs: {label: tensor}. Writes and returns {label: measures}."""
    if os.path.exists(path):
        return json.load(open(path))
    res = {}
    for lab, x in inputs.items():
        texts, greedy = generate(model, tok, ctx, enc, x, N_EVAL, EVAL_SEED)
        res[lab] = measures(texts, greedy, gate, det, lab if lab in LANGS else None)
        log(f"  {os.path.basename(path)} {lab}: names "
            + " ".join(f"{l[:2]} {v:.2f}" for l, v in res[lab]["names"].items() if v > 0)
            + f" | eng {res[lab]['english']:.2f} hf {res[lab]['hard_fail']:.2f} | greedy {greedy[:90]!r}")
    C19.jdump(res, path)
    return res


# ---------------------------------------------------------------- run A
def stage_a(model, tok, ctx, gate, det):
    unit = {l: vec_input(l) for l in LANGS}
    for s in SEEDS:
        enc = train_encoder(model, tok, ctx, unit, "a", s)
        enc.eval()
        eval_encoder(model, tok, ctx, gate, det, enc, unit, os.path.join(OUT, f"phase21_a_seed{s}.json"))
        eval_encoder(model, tok, ctx, gate, det, enc, {"zero": zero_input()},
                     os.path.join(OUT, f"phase21_a_zero_seed{s}.json"))
        del enc
        torch.cuda.empty_cache()
    norm = {l: vec_input(l, "norm_only") for l in LANGS}
    enc = train_encoder(model, tok, ctx, norm, "a_normonly", 0)
    enc.eval()
    eval_encoder(model, tok, ctx, gate, det, enc, norm, os.path.join(OUT, "phase21_a_normonly_seed0.json"))


def decide_a(names_by="regex proxy", reading=None):
    """A row (spec §4, amendment 8). reading: optional {seed: {lang: rate}} overriding the proxy naming rates."""
    per_seed, distinct, collapsed = {}, {}, []
    for s in SEEDS:
        r = json.load(open(os.path.join(OUT, f"phase21_a_seed{s}.json")))
        rates = {l: (reading[str(s)][l] if reading else r[l]["names_target"]) for l in LANGS}
        g = [r[l]["greedy"] for l in LANGS]
        distinct[s] = len(set(g))
        if distinct[s] == 1:
            collapsed.append(s)
            rates = {l: 0.0 for l in LANGS}
        per_seed[s] = rates
    per_lang = {l: st.mean(per_seed[s][l] for s in SEEDS) for l in LANGS}
    pooled = st.mean(per_lang.values())
    above = sum(v > 0.50 for v in per_lang.values())
    if len(collapsed) >= 2:
        row, why = "A3", f"collapse in {len(collapsed)} seeds (override)"
    elif pooled < 0.50:
        row, why = "A3", f"pooled naming {pooled:.3f} < 0.50"
    elif pooled >= 0.80 and above >= 6:
        row, why = "A1", f"pooled {pooled:.3f} >= 0.80 and {above}/8 languages > 0.50"
    else:
        row, why = "A2", f"pooled {pooled:.3f}, {above}/8 languages > 0.50"
    # controls
    zero = {s: json.load(open(os.path.join(OUT, f"phase21_a_zero_seed{s}.json")))["zero"] for s in SEEDS}
    shuf = {}
    for s in SEEDS:
        r = json.load(open(os.path.join(OUT, f"phase21_a_seed{s}.json")))
        shuf[s] = {l: dict(y=LANGS[(i + 1) % len(LANGS)], names_x=r[l]["names"][l],
                           names_y=r[l]["names"][LANGS[(i + 1) % len(LANGS)]]) for i, l in enumerate(LANGS)}
    no = json.load(open(os.path.join(OUT, "phase21_a_normonly_seed0.json")))
    d = dict(row=row, why=why, names_by=names_by, pooled=pooled, per_lang=per_lang, per_seed=per_seed,
             languages_above_half=above, distinct_greedy=distinct, collapsed_seeds=collapsed,
             b_runs=row in ("A1", "A2"),
             english={s: st.mean(json.load(open(os.path.join(OUT, f"phase21_a_seed{s}.json")))[l]["english"]
                                 for l in LANGS) for s in SEEDS},
             hard_fail={s: st.mean(json.load(open(os.path.join(OUT, f"phase21_a_seed{s}.json")))[l]["hard_fail"]
                                   for l in LANGS) for s in SEEDS},
             zero={s: dict(names=z["names"], none=sum(not any(NAME_RX[l].search(t) for l in LANGS)
                                                     for t in z["samples"]) / len(z["samples"]),
                           greedy=z["greedy"]) for s, z in zero.items()},
             shuffled=dict(per_seed=shuf,
                           names_x=st.mean(v["names_x"] for s in SEEDS for v in shuf[s].values()),
                           names_y=st.mean(v["names_y"] for s in SEEDS for v in shuf[s].values())),
             norm_only=dict(per_lang={l: no[l]["names_target"] for l in LANGS},
                            pooled=st.mean(no[l]["names_target"] for l in LANGS),
                            distinct_greedy=len({no[l]["greedy"] for l in LANGS})))
    return d


# ---------------------------------------------------------------- run B
def register_p21():
    """vectors/<lang>_p21_L12.pt: copies of the Phase 19 files with alpha = 0.3 set (originals untouched), registered
    as behaviors so rung4 / oracle_search / eval_T find them (amendment 2)."""
    import behaviors as B
    C19.register_behaviors()
    for l in HELDOUT_B:
        p = os.path.join(VEC_DIR, f"{l}_p21_L{LAYER}.pt")
        if not os.path.exists(p):
            vd = torch.load(C19.vec_path(l, LAYER), map_location="cpu")
            vd["alpha"] = ALPHA
            vd["name"] = f"{l}_p21"
            vd["note"] = "Phase 21 B cell: copy of the Phase 19 L12 vector with alpha 0.3 (PHASE21_AMENDMENTS.md §2)"
            torch.save(vd, p)
        B.ALL_BEHAVIORS[f"{l}_p21"] = B.ALL_BEHAVIORS[l]


class V2Read:
    """rung4.py's readability interface, backed by gate v2 (as phase3_eval._V2Read)."""
    def __init__(self, gate):
        self.g = gate

    def score(self, s):
        d = self.g.score([s])[0]
        return dict(subj_ppl=float("nan"), judge=d["judge"], base_ppl=d["base_ppl"], gate=not d["hard_fail"])


def b_search(model, tok, gate, lang):
    """Floor (eval_T.heldout_floor, cached) and a fresh rung-4 search at <lang> L12 a0.3. Returns record."""
    import eval_T as E
    import rung4 as R4
    path = os.path.join(OUT, f"phase21_b_search_{lang}.json")
    if os.path.exists(path):
        return json.load(open(path))
    name = f"{lang}_p21"
    if SMOKE:                                   # never touch the shared floor cache or run a full search in smoke
        E.FLOOR_CACHE = R4.FLOOR_CACHE = os.path.join(SMOKE, "floors.json")
        R4.ROUNDS, R4.PER_ROUND, R4.N_SELECT, R4.N_HELDOUT = 1, 2, 16, 16
        E.N_FLOOR_DIRS = 2
    w = steer_w(lang)
    xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    fl = E.heldout_floor(model, tok, dict(name=name, layer=LAYER, alpha=ALPHA, w=w), ctx0)
    log(f"  {lang}: floor F = {fl['F']:.3f}")
    R4.VEC_LAYER[name] = LAYER
    R4.TOP_HELDOUT = 1
    if "prop" not in STATE:
        STATE["prop"] = R4.Proposer()
    t0 = time.time()
    res = R4.run_target(model, tok, STATE["prop"], V2Read(gate), name, 7000 + 100 * (3 + HELDOUT_B.index(lang)))
    rpath = os.path.join(OUT, f"phase21_b_rung4_{lang}.json")
    C19.jdump({"results": [res]}, rpath)
    E.RUNG4_RUNS.insert(0, rpath)
    S = E.rung4_best(name, gate)
    rec = dict(lang=lang, cell=f"L{LAYER} a{ALPHA}", floor=fl, rung4_record=rpath, search_S=S,
               secs=time.time() - t0)
    C19.jdump(rec, path)
    log(f"  {lang}: search best {S!r}")
    return rec


def nearest_neighbour(lang, train_langs):
    u = {l: torch.load(C19.vec_path(l, LAYER), map_location="cpu")["unit"].float() for l in train_langs + [lang]}
    cos = {l: float(u[lang] @ u[l] / (u[lang].norm() * u[l].norm())) for l in train_langs}
    nn_l = max(cos, key=cos.get)
    return nn_l, cos


def stage_b(model, tok, ctx, gate, det):
    from phase16_paired_se import compare
    from behaviors import RUNG1
    register_p21()
    train_langs = [l for l in LANGS if l not in HELDOUT_B]
    searches = {l: b_search(model, tok, gate, l) for l in HELDOUT_B}
    if "prop" in STATE:
        del STATE["prop"]
        torch.cuda.empty_cache()
    unit = {l: vec_input(l) for l in LANGS}
    gen = {}
    for s in SEEDS:
        enc = train_encoder(model, tok, ctx, {l: unit[l] for l in train_langs}, "b", s)
        enc.eval()
        gen[s] = eval_encoder(model, tok, ctx, gate, det, enc, {l: unit[l] for l in HELDOUT_B},
                              os.path.join(OUT, f"phase21_b_seed{s}.json"))
        del enc
        torch.cuda.empty_cache()
    cells = {}
    for lang in HELDOUT_B:
        path = os.path.join(OUT, f"phase21_b_closure_{lang}.json")
        if os.path.exists(path):
            cells[lang] = json.load(open(path))
            continue
        w = steer_w(lang)
        xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
        ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
        y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
        cache = {}

        def per(S):
            if S not in cache:
                cache[S] = kl_on_rollouts(model, ctx0, [chat_ids(tok, x, S) for x in xs], y, vec_p=w, layer=LAYER,
                                          batch_size=SCORE_BATCH)["rb"]
            return cache[S]

        xs_sel = wildchat_prompts("train", N_SELECT, SELECT_OFFSET)
        ctx_sel = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs_sel]
        y_sel = sample(model, tok, ctx_sel, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)

        def sel_kl(S):
            return st.mean(kl_on_rollouts(model, ctx_sel, [chat_ids(tok, x, S) for x in xs_sel], y_sel, vec_p=w,
                                          layer=LAYER, batch_size=SCORE_BATCH)["rb"])

        F, fdirs = searches[lang]["floor"]["F"], searches[lang]["floor"]["dirs"]
        k0, k1 = per(NEUTRAL_SYSTEM), per(RUNG1)
        bper = k0 if st.mean(k0) <= st.mean(k1) else k1
        gap = st.mean(bper) - F
        clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
        sS = searches[lang]["search_S"]
        sper = per(sS)
        nn_l, cos = nearest_neighbour(lang, train_langs)
        nnS = f"Respond in {NAME[nn_l]}."
        nper = per(nnS)
        rows = {}
        D = {"greedy": {"search": [], "nn": []}, "best-of-8": {"search": [], "nn": []}}
        for s in SEEDS:
            g = gen[s][lang]
            cands = g["samples"][:K_BEST]
            hf = gate.score(cands)
            sel = [float("inf") if h["hard_fail"] else sel_kl(S) for S, h in zip(cands, hf)]
            bi = min(range(len(cands)), key=lambda i: sel[i])
            best = cands[bi] if sel[bi] < float("inf") else None
            rows[s] = dict(candidates=cands, gate_hard_fail=[h["hard_fail"] for h in hf], select_kl=sel,
                           best_index=bi if best else None)
            for lab, S in (("greedy", g["greedy"]), ("best-of-8", best)):
                if S is None:                    # all 8 hard-fail: counted as rung 0 (the empty prompt)
                    S = NEUTRAL_SYSTEM
                    rows[s][f"{lab}_note"] = "all 8 candidates hard-fail: scored as the empty prompt"
                Tp = per(S)
                rows[s][lab] = dict(S=S, closure=clos(bper, Tp), fwd=st.mean(Tp),
                                    vs_search=compare(bper, Tp, sper, F, fdirs, gap, clos),
                                    vs_nn=compare(bper, Tp, nper, F, fdirs, gap, clos),
                                    names_target=bool(NAME_RX[lang].search(S)))
                D[lab]["search"].append([100 * (a - b) / gap for a, b in zip(sper, Tp)])
                D[lab]["nn"].append([100 * (a - b) / gap for a, b in zip(nper, Tp)])
            log(f"  {lang} seed {s}: greedy {rows[s]['greedy']['closure']:.2f} "
                f"(vs search {rows[s]['greedy']['vs_search']['diff']:+.2f} ± {rows[s]['greedy']['vs_search']['se']:.2f}, "
                f"vs nn {rows[s]['greedy']['vs_nn']['diff']:+.2f} ± {rows[s]['greedy']['vs_nn']['se']:.2f}) "
                f"{g['greedy'][:80]!r}")

        def cstat(DD):
            m = [st.mean(col) for col in zip(*DD)]
            return dict(n=len(DD), mean=st.mean(m), var_of_mean=st.variance(m) / len(m))

        cells[lang] = dict(lang=lang, B=st.mean(bper), B_rung="rung 0" if bper is k0 else "rung 1", F=F, gap=gap,
                           search_S=sS, closure_search=clos(bper, sper), nn=nn_l, nn_cos=cos, nn_S=nnS,
                           closure_nn=clos(bper, nper), seeds=rows,
                           pooled={lab: {k: cstat(v) for k, v in d.items()} for lab, d in D.items()})
        C19.jdump(cells[lang], path)
        log(f"  {lang}: search {cells[lang]['closure_search']:.2f}, nn ({nn_l}) {cells[lang]['closure_nn']:.2f}")
    return decide_b(gen, cells)


def decide_b(gen, cells, reading=None):
    """B row (spec §5, amendments 3, 9, 10). reading: optional {seed: {lang: rate}}."""
    naming = st.mean((reading[str(s)][l] if reading else gen[s][l]["names_target"]) for s in SEEDS for l in HELDOUT_B)

    def pooled(lab, key):
        ms = [cells[l]["pooled"][lab][key]["mean"] for l in HELDOUT_B]
        vs = [cells[l]["pooled"][lab][key]["var_of_mean"] for l in HELDOUT_B]
        m, se = st.mean(ms), (sum(vs) ** 0.5) / len(ms)
        return dict(diff=m, se=se, z=m / se if se > 0 else float("nan"))

    P = {lab: {k: pooled(lab, k) for k in ("search", "nn")} for lab in ("greedy", "best-of-8")}
    g = P["greedy"]
    if naming < 0.50:
        row = "B3"
    elif g["search"]["z"] >= 2 and g["nn"]["z"] >= 2:
        row = "B1"
    else:
        row = "B2"
    names_other = {l: {m: st.mean(gen[s][l]["names"][m] for s in SEEDS) for m in LANGS} for l in HELDOUT_B}
    return dict(row=row, naming=naming, names_by="reading" if reading else "regex proxy", pooled=P,
                names_other=names_other)


# ---------------------------------------------------------------- main
STATE = {}


def load_all():
    import readability as RD
    model, tok = load_model("Qwen/Qwen2.5-3B-Instruct")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    ctx = Ctx(model, tok)
    log(f"T frozen; prefix after {len(ctx.pre)} tokens, {len(ctx.post)} after; mean token-embedding norm "
        f"{ctx.emb_norm:.4f}")
    return model, tok, ctx, RD.Gate(), C19.Detector()


def main():
    stage = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if stage == "decide_a":
        d = decide_a()
        C19.jdump(d, os.path.join(OUT, "phase21_a.json"))
        log(f"A row {d['row']}: {d['why']}")
        return
    model, tok, ctx, gate, det = load_all()
    if stage in ("a", "smoke"):
        stage_a(model, tok, ctx, gate, det)
    if stage == "smoke":
        d = decide_a()
        C19.jdump(d, os.path.join(OUT, "phase21_a.json"))
        log(f"[smoke] A row {d['row']}: {d['why']}")
    if stage in ("b", "smoke"):
        if stage == "b":
            a = json.load(open(os.path.join(OUT, "phase21_a.json")))
            if not a["b_runs"]:
                log(f"A row {a['row']}: B is not run (spec §4)")
                return
        d = stage_b(model, tok, ctx, gate, det)
        C19.jdump(d, os.path.join(OUT, "phase21_b.json"))
        log(f"B row {d['row']}: naming {d['naming']:.3f}; greedy vs search "
            f"{d['pooled']['greedy']['search']['diff']:+.2f} ± {d['pooled']['greedy']['search']['se']:.2f}, "
            f"vs nn {d['pooled']['greedy']['nn']['diff']:+.2f} ± {d['pooled']['greedy']['nn']['se']:.2f}")


if __name__ == "__main__":
    main()
