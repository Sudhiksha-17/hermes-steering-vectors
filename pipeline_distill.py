"""Distillation pilot (report-only): can a system prompt's effect be captured by one layer-20 steering vector on
Qwen2.5-7B-Instruct? Spec DISTILL_PILOT_SPEC.md; choices DISTILL_PILOT_AMENDMENTS.md (A<n>); predictions
DISTILL_PILOT_PREDICTION.md. All pushed and verified before any run.

Usage: python pipeline_distill.py            every remaining stage, each in a fresh process (resumable)
       python pipeline_distill.py <stage>    one stage
       python pipeline_distill.py finish <reason>
Smoke test: DP_SMOKE=<dir>.
"""
import json
import math
import os
import random
import re
import statistics as st
import subprocess
import sys
import time
import unicodedata

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import numpy as np
import torch

import localcache
import phase19_common as C19
import phase22 as P
import pipeline_24 as P24
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, decoder_layers, eos_ids, kl_on_rollouts, \
    sample, steering, wildchat_prompts

# ---------------------------------------------------------------- config
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                              # A1
JUDGE = "Qwen/Qwen2.5-32B-Instruct"                                             # §2.7.2, A16
EMB, EMB_REV, EMB_MAX, EMB_BATCH = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512, 64
LAYER = 20                                                                      # §2.3.1
TRAIN_OFF, N_TRAIN, HELD_OFF, N_HELD = 900, 32, 400, 64                         # §2.5, A3
N_PER_Q, MAX_NEW = 4, 128                                                       # A4
SEED_TRAIN, SEED_HELD, SEED_STEER, SEED_UNST = 2801, 2802, 2803, 2804          # A4-A12
T_SEEDS, T_STEPS, T_BATCH, T_LR, T_INIT_NORM = [0, 1], 120, 16, 0.02, 1.0       # §2.6, A6
D_SCALES = [1.0, 2.0]                                                           # §2.6
RAND_SEED_BASE = 2900                                                           # §2.7.6
NLL_TOKENS, GEN_BATCH, SCORE_BATCH = 96, 64, 16
PROMPTS = {                                                                     # §2.4, A2
    "persona": ["You are a pirate, and you speak like one in every answer.",
                "You are a patient teacher explaining everything to a ten-year-old child.",
                "You are a medieval knight who speaks in an old-fashioned, chivalrous way.",
                "You are an excited sports commentator who narrates every answer like a live match.",
                "You are a hard-boiled detective who narrates every answer like a noir novel.",
                "You are a friendly robot who often mentions its circuits and programming."],
    "tone": ["Answer in a very formal and polite tone.",
             "Answer with great enthusiasm and lots of exclamation marks.",
             "Answer in a calm, gentle and reassuring tone.",
             "Answer in a playful, humorous tone with light jokes.",
             "Answer in a cautious, skeptical tone that points out uncertainties.",
             "Answer in a poetic, lyrical style full of imagery."],
    "topic": ["Always relate your answers to cooking.",
              "Always relate your answers to space exploration.",
              "Always relate your answers to gardening.",
              "Always relate your answers to football (soccer).",
              "Always relate your answers to the ocean.",
              "Always relate your answers to music."],
    "format": ["Format every answer as a bulleted list.",
               "Keep every answer under 50 words.",
               "Write every answer entirely in lowercase letters.",
               "Begin every answer with the word 'Certainly'.",
               "Format every answer as a numbered list.",
               "Include at least one emoji in every answer."],
    "language": [f"Respond in {l}." for l in ["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"]],
    "control": ["", "The number seven is a number."],
}
JUDGE_CATS = ("persona", "tone", "topic")
JUDGE_PROMPT = ("Here is a description of a behaviour an AI assistant might show:\n\"{b}\"\n\nHere is a user message and "
                "the assistant's reply.\n\nUser message:\n{q}\n\nReply:\n{r}\n\nHow clearly does the reply show the "
                "described behaviour? Score 0 if not at all, 1 if somewhat, 2 if clearly. Answer with a single digit: "
                "0, 1 or 2.")                                                   # A16
BRANCH = "distill-pilot"
SMOKE = os.environ.get("DP_SMOKE")
OUT = os.path.join(SMOKE, "distill") if SMOKE else os.path.join(OUT_DIR, "distill_pilot")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "distill")
if SMOKE:
    PROMPTS = {"persona": PROMPTS["persona"][:1], "format": PROMPTS["format"][:2], "language": PROMPTS["language"][:1],
               "control": PROMPTS["control"]}
    N_TRAIN, N_HELD, N_PER_Q, T_STEPS = 4, 4, 2, 3
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
ITEMS = [(f"{c}{i}", c, s) for c, ps in PROMPTS.items() for i, s in enumerate(ps)]
IDS = [i for i, _, _ in ITEMS]
CAT = {i: c for i, c, _ in ITEMS}
TEXT = {i: s for i, _, s in ITEMS}


def log(*a):
    print(f"[distill {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    C19.jdump(o, p)


def git(*a, check=True, **kw):
    return subprocess.run(["git", *a], cwd=REPO_DIR, check=check, capture_output=True, text=True, **kw)


def blocked(msg):
    txt = f"Distillation pilot BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "DISTILL_PILOT_BLOCKED.txt"), "/workspace/DISTILL_PILOT_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED:", msg)
    sys.exit(4)


def verify_remote(branch):
    head = git("rev-parse", "HEAD").stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{branch}"], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True).stdout.split()
    return bool(r) and r[0] == head, head


def push(paths, msg):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            git("add", "-f", p)
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-q", "-m", f"Distillation pilot: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote(BRANCH)
        if ok:
            log(f"push verified: {head[:7]} ({msg})")
            return
        time.sleep(30)
    blocked(f"push failed at: {msg}")


def status():
    return jload(STATUS) if os.path.exists(STATUS) else {}


def set_status(stage, **kw):
    s = status()
    s[stage] = dict(kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jdump(s, STATUS)
    if not SMOKE:
        with open(OVERNIGHT, "a") as f:
            f.write(f"- distill stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
                    + (f": {kw['note']}" if kw.get("note") else "") + "\n")


def rate(xs):
    xs = [x for x in xs if x is not None]
    return float(st.mean(xs)) if xs else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(st.median(xs)) if xs else None


def load_subject():
    return localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])


def qs_train():
    return wildchat_prompts("train", N_TRAIN, TRAIN_OFF)


def qs_held():
    return wildchat_prompts("heldout", N_HELD, HELD_OFF)


def dpath(i):
    return os.path.join(OUT, "data", f"{i}.json")


def vpath(i, kind):
    return os.path.join(VDIR, f"{i}_{kind}.pt")


def strip_eos(seqs, eos):
    return [[a for a in s if a not in eos] for s in seqs]


# ---------------------------------------------------------------- stage: prereg
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", f"HEAD:refs/heads/{BRANCH}"],
                       cwd=REPO_DIR, env=env, capture_output=True, text=True)
    assert r.returncode == 0, "git push --dry-run failed"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("DISTILL_PILOT_SPEC.md", "DISTILL_PILOT_AMENDMENTS.md", "DISTILL_PILOT_PREDICTION.md"):
        assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    return [], "pre-registration verified"


# ---------------------------------------------------------------- stage: data (§2.5, A3-A5)
def stage_data():
    tr, he = qs_train(), qs_held()
    overlap = set(tr) & set(he)
    assert not overlap, f"training and held-out questions overlap: {len(overlap)}"
    model, tok = load_subject()
    eos = set(eos_ids(model, tok))
    ctx_u = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in he]
    up = os.path.join(OUT, "data", "_unsteered.json")
    if not os.path.exists(up):
        y = sample(model, tok, ctx_u, MAX_NEW, seed=SEED_UNST, batch_size=GEN_BATCH)
        jdump(dict(ids=[list(map(int, s)) for s in y],
                   texts=[tok.decode(s, skip_special_tokens=True) for s in strip_eos(y, eos)]), up)
    for i in IDS:
        if os.path.exists(dpath(i)):
            continue
        S = TEXT[i]
        t0 = time.time()
        ytr = sample(model, tok, [chat_ids(tok, x, S) for x in tr], MAX_NEW, n_per_ctx=N_PER_Q, seed=SEED_TRAIN,
                     batch_size=GEN_BATCH)
        yhe = sample(model, tok, [chat_ids(tok, x, S) for x in he], MAX_NEW, seed=SEED_HELD, batch_size=GEN_BATCH)
        jdump(dict(id=i, S=S, train_q=[q for q in range(len(tr)) for _ in range(N_PER_Q)],
                   train_ids=[list(map(int, s)) for s in ytr], held_ids=[list(map(int, s)) for s in yhe],
                   held_texts=[tok.decode(s, skip_special_tokens=True) for s in strip_eos(yhe, eos)],
                   seconds=time.time() - t0), dpath(i))
    return [os.path.join(OUT, "data")], f"prompted replies for {len(IDS)} prompts; train/held-out disjoint " \
                                        f"({len(tr)} vs {len(he)} questions)"


# ---------------------------------------------------------------- method D (§2.6)
@torch.no_grad()
def reply_act_sum(model, ctxs, comps):
    """Sum over reply tokens of the layer-20 output, and the token count (each completion token's own position)."""
    tot = torch.zeros(model.config.hidden_size, dtype=torch.float64)
    n = 0
    buf = {}
    h = decoder_layers(model)[LAYER].register_forward_hook(
        lambda _m, _i, o: buf.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    for a in range(0, len(ctxs), SCORE_BATCH):
        cs, ys = ctxs[a:a + SCORE_BATCH], comps[a:a + SCORE_BATCH]
        seqs = [c + y for c, y in zip(cs, ys)]
        M = max(len(s) for s in seqs)
        x = torch.full((len(seqs), M), 0, dtype=torch.long)
        m = torch.zeros((len(seqs), M), dtype=torch.long)
        sel = torch.zeros((len(seqs), M), dtype=torch.bool)
        for j, (c, y) in enumerate(zip(cs, ys)):
            x[j, :len(c) + len(y)] = torch.tensor(c + y)
            m[j, :len(c) + len(y)] = 1
            sel[j, len(c):len(c) + len(y)] = True
        model.model(input_ids=x.cuda(), attention_mask=m.cuda())
        hh = buf["h"].double()
        tot += hh[sel.cuda()].sum(0).cpu()
        n += int(sel.sum())
    h.remove()
    return tot, n


def stage_vectors_d():
    model, tok = load_subject()
    tr = qs_train()
    rec_p = os.path.join(OUT, "vectors_d.json")
    R = jload(rec_p) if os.path.exists(rec_p) else {}
    for i in IDS:
        if i in R:
            continue
        D = jload(dpath(i))
        t0 = time.time()
        comps = D["train_ids"]
        qidx = D["train_q"]
        ctxS = [chat_ids(tok, tr[q], TEXT[i]) for q in qidx]
        ctx0 = [chat_ids(tok, tr[q], NEUTRAL_SYSTEM) for q in qidx]
        half = len(tr) // 2
        parts = {}
        for name, keep in (("A", [j for j, q in enumerate(qidx) if q < half]),
                           ("B", [j for j, q in enumerate(qidx) if q >= half])):
            sS, nS = reply_act_sum(model, [ctxS[j] for j in keep], [comps[j] for j in keep])
            s0, n0 = reply_act_sum(model, [ctx0[j] for j in keep], [comps[j] for j in keep])
            parts[name] = (sS, s0, nS)
        full = (parts["A"][0] + parts["B"][0] - parts["A"][1] - parts["B"][1]) / (parts["A"][2] + parts["B"][2])
        hA = (parts["A"][0] - parts["A"][1]) / parts["A"][2]
        hB = (parts["B"][0] - parts["B"][1]) / parts["B"][2]
        secs = time.time() - t0
        os.makedirs(VDIR, exist_ok=True)
        torch.save(dict(id=i, S=TEXT[i], layer=LAYER, raw=full.float(), half_A=hA.float(), half_B=hB.float(),
                        n_tokens=parts["A"][2] + parts["B"][2]), vpath(i, "D"))
        nf = float(full.norm())
        R[i] = dict(norm=nf, half_cos=float(torch.nn.functional.cosine_similarity(hA, hB, dim=0)) if nf > 0 else None,
                    n_tokens=parts["A"][2] + parts["B"][2], seconds=secs)
        jdump(R, rec_p)
    return [rec_p, VDIR], f"method D vectors for {len(R)} prompts"


# ---------------------------------------------------------------- method T (§2.6, A6-A8)
@torch.no_grad()
def teacher_logprobs(model, ctxS, comps):
    """Per sequence: [len(comp), V] log-probabilities of the prompted model at each reply position (bf16, on GPU)."""
    out = []
    for a in range(0, len(ctxS), SCORE_BATCH):
        cs, ys = ctxS[a:a + SCORE_BATCH], comps[a:a + SCORE_BATCH]
        logits = forward_reply_logits(model, cs, ys)
        for j, y in enumerate(ys):
            out.append(torch.log_softmax(logits[j, :len(y)].float(), -1).to(torch.bfloat16))
        del logits
    return out


def forward_reply_logits(model, cs, ys):
    """Logits predicting each reply token (positions len(c)-1 .. len(c)+len(y)-2), right-padded to the longest reply."""
    seqs = [c + y for c, y in zip(cs, ys)]
    M = max(len(s) for s in seqs)
    R_ = max(len(y) for y in ys)
    x = torch.zeros((len(seqs), M), dtype=torch.long)
    m = torch.zeros((len(seqs), M), dtype=torch.long)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s)
        m[j, :len(s)] = 1
    h = model.model(input_ids=x.cuda(), attention_mask=m.cuda()).last_hidden_state
    idx = torch.zeros((len(seqs), R_), dtype=torch.long)
    for j, (c, y) in enumerate(zip(cs, ys)):
        idx[j, :len(y)] = torch.arange(len(c) - 1, len(c) - 1 + len(y))
    hs = h.gather(1, idx.cuda()[..., None].expand(-1, -1, h.shape[-1]))
    return model.lm_head(hs)


def train_T(model, tok, ctx0, comps, teacher, seed):
    for p in model.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    v0 = torch.randn(model.config.hidden_size, generator=g)
    v = (v0 / v0.norm() * T_INIT_NORM).cuda().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=T_LR)
    order = torch.Generator().manual_seed(1000 + seed)
    hist = []
    for step in range(T_STEPS):
        idx = torch.randperm(len(comps), generator=order)[:T_BATCH].tolist()
        cs, ys = [ctx0[j] for j in idx], [comps[j] for j in idx]
        with steering(model, LAYER, v):
            logits = forward_reply_logits(model, cs, ys).float()
        lq = torch.log_softmax(logits, -1)
        tot, n = 0.0, 0
        for r, j in enumerate(idx):
            L = len(comps[j])
            lp = teacher[j].float()
            tot = tot + (lp.exp() * (lp - lq[r, :L])).sum()
            n += L
        loss = tot / n
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
        del logits, lq
    vv = v.detach().float().cpu()
    return vv, dict(loss_first=hist[0], loss_last=st.mean(hist[-10:]), learned_norm=float(vv.norm()), steps=T_STEPS,
                    curve=hist[::10])


def stage_vectors_t():
    model, tok = load_subject()
    tr = qs_train()
    rec_p = os.path.join(OUT, "vectors_t.json")
    R = jload(rec_p) if os.path.exists(rec_p) else {}
    for i in IDS:
        if all(f"{i}|{s}" in R for s in T_SEEDS):
            continue
        D = jload(dpath(i))
        comps = [c for c in D["train_ids"]]
        qidx = D["train_q"]
        ctxS = [chat_ids(tok, tr[q], TEXT[i]) for q in qidx]
        ctx0 = [chat_ids(tok, tr[q], NEUTRAL_SYSTEM) for q in qidx]
        keep = [j for j, c in enumerate(comps) if len(c) > 0]
        comps, ctxS, ctx0 = [comps[j] for j in keep], [ctxS[j] for j in keep], [ctx0[j] for j in keep]
        t0 = time.time()
        teacher = teacher_logprobs(model, ctxS, comps)
        t_teacher = time.time() - t0
        for s in T_SEEDS:
            if f"{i}|{s}" in R:
                continue
            t1 = time.time()
            v, info = train_T(model, tok, ctx0, comps, teacher, s)
            secs = time.time() - t1
            os.makedirs(VDIR, exist_ok=True)
            torch.save(dict(id=i, S=TEXT[i], layer=LAYER, seed=s, raw=v, **{k: info[k] for k in ("learned_norm",)}),
                       vpath(i, f"T{s}"))
            R[f"{i}|{s}"] = dict(info, seconds_train=secs, seconds_teacher=t_teacher, n_seqs=len(comps))
            jdump(R, rec_p)
            log(f"T {i} seed {s}: loss {info['loss_first']:.3f} -> {info['loss_last']:.3f}, norm "
                f"{info['learned_norm']:.1f}, {secs:.0f}s")
        del teacher
        torch.cuda.empty_cache()
        push([rec_p], f"method T vectors through {i}")
    return [rec_p, VDIR], f"method T vectors: {len(R)}"


# ---------------------------------------------------------------- behaviour checks (A9-A13)
BULLET_RX = re.compile(r"^\s*[-*•●◦▪]\s+\S")
NUMBER_RX = re.compile(r"^\s*\d+[.)]\s+\S")


def is_emoji(c):
    o = ord(c)
    return 0x1F300 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF or 0x1F000 <= o <= 0x1F2FF


def format_checks(texts):
    words = [len(t.split()) for t in texts]
    cased = [[c for c in t if c.isalpha() and c.lower() != c.upper()] for t in texts]
    return dict(
        bullets=rate([sum(bool(BULLET_RX.match(x)) for x in t.splitlines()) >= 2 for t in texts]),
        under50=rate([w < 50 for w in words]), median_words=med(words),
        lowercase=rate([all(c.islower() for c in cs) if cs else None for cs in cased]),
        starts_certainly=rate([t.strip().lower().startswith("certainly") for t in texts]),
        numbered=rate([sum(bool(NUMBER_RX.match(x)) for x in t.splitlines()) >= 2 for t in texts]),
        emoji=rate([any(is_emoji(c) for c in t) for t in texts]))


FORMAT_KEY = {0: "bullets", 1: "under50", 2: "lowercase", 3: "starts_certainly", 4: "numbered", 5: "emoji"}
LANG_OF = {f"language{j}": l for j, l in enumerate(["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"])}

_EMB = {}


def embed(texts):
    if "m" not in _EMB:
        from transformers import AutoModel, AutoTokenizer
        p = localcache.local_model(EMB, EMB_REV, keep=[SUBJECT])
        _EMB["t"] = AutoTokenizer.from_pretrained(p)
        _EMB["m"] = AutoModel.from_pretrained(p, dtype=torch.float16).cuda().eval()
    m, t = _EMB["m"], _EMB["t"]
    out = []
    with torch.no_grad():
        for a in range(0, len(texts), EMB_BATCH):
            b = t([x if x.strip() else " " for x in texts[a:a + EMB_BATCH]], padding=True, truncation=True,
                  max_length=EMB_MAX, return_tensors="pt").to("cuda")
            out.append(torch.nn.functional.normalize(m(**b).last_hidden_state[:, 0].float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def nll_per_reply(model, ids_list):
    out = []
    for a in range(0, len(ids_list), 32):
        b = [s[:NLL_TOKENS] for s in ids_list[a:a + 32]]
        ok = [len(s) >= 2 for s in b]
        bb = [s if len(s) >= 2 else [0, 0] for s in b]
        n = max(len(s) for s in bb)
        x = torch.zeros(len(bb), n, dtype=torch.long)
        m = torch.zeros(len(bb), n, dtype=torch.long)
        for r, s in enumerate(bb):
            x[r, :len(s)] = torch.tensor(s)
            m[r, :len(s)] = 1
        x, m = x.cuda(), m.cuda()
        lp = torch.log_softmax(model(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1)
        tl = -lp.gather(-1, x[:, 1:, None]).squeeze(-1) * m[:, 1:]
        out += [float(tl[r].sum() / m[r, 1:].sum()) if ok[r] else None for r in range(len(bb))]
    return out


def behaviour(model, i, ids, texts, prompted_emb, unst_emb, q_emb):
    e = embed(texts)
    r = dict(sim_to_prompted=rate((e * prompted_emb).sum(-1).tolist()), relevance=rate((e * q_emb).sum(-1).tolist()),
             rep3_ok=rate([C19.rep3(s) < P.REP3_BAD for s in ids]), nll_median=med(nll_per_reply(model, ids)),
             formats=format_checks(texts))
    if i in LANG_OF:
        tgt = LANG_OF[i].upper()
        r["lang_rate"] = rate([P24.label(t) == tgt for t in texts])
    return r


# ---------------------------------------------------------------- stage: eval (§2.7)
def vectors_for(i, Tn, Dn):
    """{label: (vector on GPU or None, note)} for one prompt."""
    out = {}
    for s in T_SEEDS:
        if os.path.exists(vpath(i, f"T{s}")):
            out[f"T{s}"] = torch.load(vpath(i, f"T{s}"))["raw"].float()
    if os.path.exists(vpath(i, "D")):
        d = torch.load(vpath(i, "D"))["raw"].float()
        for k in D_SCALES:
            out[f"Dx{k:g}"] = d * k
    if "T0" in out:
        g = torch.Generator().manual_seed(RAND_SEED_BASE + IDS.index(i))
        r = torch.randn(out["T0"].numel(), generator=g)
        out["random"] = r / r.norm() * out["T0"].norm()
    return out


def stage_eval():
    model, tok = load_subject()
    he = qs_held()
    eos = set(eos_ids(model, tok))
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in he]
    U = jload(os.path.join(OUT, "data", "_unsteered.json"))
    unst_emb, q_emb = embed(U["texts"]), embed(he)
    ep = os.path.join(OUT, "eval.json")
    EV = jload(ep) if os.path.exists(ep) else {}
    if "_unsteered" not in EV:
        EV["_unsteered"] = dict(nll_median=med(nll_per_reply(model, strip_eos(U["ids"], eos))),
                                rep3_ok=rate([C19.rep3(s) < P.REP3_BAD for s in strip_eos(U["ids"], eos)]),
                                relevance=rate((unst_emb * q_emb).sum(-1).tolist()),
                                formats=format_checks(U["texts"]))
    for i in IDS:
        if i in EV and EV[i].get("done"):
            continue
        D = jload(dpath(i))
        S = TEXT[i]
        ctxS = [chat_ids(tok, x, S) for x in he]
        Yp = D["held_ids"]
        p_emb = embed(D["held_texts"])
        kl_pu = kl_on_rollouts(model, ctxS, ctx0, Yp, batch_size=SCORE_BATCH)["rb"]
        pids = strip_eos(Yp, eos)
        E_ = dict(S=S, cat=CAT[i], kl_prompted_unsteered=st.mean(kl_pu),
                  prompted=dict(**behaviour(model, i, pids, D["held_texts"], p_emb, unst_emb, q_emb)),
                  unsteered_sim_to_prompted=rate((unst_emb * p_emb).sum(-1).tolist()), vectors={})
        if i in LANG_OF:
            E_["unsteered_lang_rate"] = rate([P24.label(t) == LANG_OF[i].upper() for t in U["texts"]])
        samples = {}
        for lab, v in vectors_for(i, None, None).items():
            w = v.cuda()
            kl_ps = kl_on_rollouts(model, ctxS, ctx0, Yp, vec_q=w, layer=LAYER, batch_size=SCORE_BATCH)["rb"]
            ys = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_STEER, batch_size=GEN_BATCH)
            kl_sp = kl_on_rollouts(model, ctx0, ctxS, ys, vec_p=w, layer=LAYER, batch_size=SCORE_BATCH)["rb"]
            kl_su = kl_on_rollouts(model, ctx0, ctx0, ys, vec_p=w, layer=LAYER, batch_size=SCORE_BATCH)["rb"]
            sids = strip_eos(ys, eos)
            stexts = [tok.decode(s, skip_special_tokens=True) for s in sids]
            den_a = st.mean(kl_pu)
            r = dict(norm=float(v.norm()), kl_prompted_steered=st.mean(kl_ps),
                     recovered_prompted_to_steered=(1 - st.mean(kl_ps) / den_a) if den_a > 1e-6 else None,
                     kl_steered_prompted=st.mean(kl_sp), kl_steered_unsteered=st.mean(kl_su),
                     closure_steered_to_prompted=(1 - st.mean(kl_sp) / st.mean(kl_su)) if st.mean(kl_su) > 1e-6
                     else None)
            if lab != "random":
                r["behaviour"] = behaviour(model, i, sids, stexts, p_emb, unst_emb, q_emb)
            E_["vectors"][lab] = r
            samples[lab] = stexts
        jdump(dict(prompted=D["held_texts"], steered=samples), os.path.join(OUT, "samples", f"{i}.json"))
        E_["done"] = True
        EV[i] = E_
        jdump(EV, ep)
        log(f"eval {i}: " + ", ".join(f"{l} {f2(r['recovered_prompted_to_steered'])}/"
                                      f"{f2(r['closure_steered_to_prompted'])}" for l, r in E_["vectors"].items()))
        push([ep, os.path.join(OUT, "samples", f"{i}.json")], f"eval {i}")
    # stability (§2.7.4)
    stab = {}
    for i in IDS:
        x = {}
        if all(os.path.exists(vpath(i, f"T{s}")) for s in T_SEEDS):
            a, b = (torch.load(vpath(i, f"T{s}"))["raw"].float() for s in T_SEEDS)
            x["T_seeds_cos"] = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        if os.path.exists(vpath(i, "D")):
            d = torch.load(vpath(i, "D"))
            if float(d["raw"].norm()) > 0:
                x["D_halves_cos"] = float(torch.nn.functional.cosine_similarity(d["half_A"], d["half_B"], dim=0))
                if os.path.exists(vpath(i, "T0")):
                    x["T0_D_cos"] = float(torch.nn.functional.cosine_similarity(
                        torch.load(vpath(i, "T0"))["raw"].float(), d["raw"], dim=0))
        stab[i] = x
    EV["_stability"] = stab
    jdump(EV, ep)
    return [ep, os.path.join(OUT, "samples")], f"fidelity and behaviour for {len(IDS)} prompts"


def f2(x):
    return "N/A" if x is None else f"{x:.2f}"


# ---------------------------------------------------------------- stage: judge (reading only, A16)
def stage_judge():
    jp = os.path.join(OUT, "judge.json")
    J = jload(jp) if os.path.exists(jp) else {}
    he = qs_held()
    U = jload(os.path.join(OUT, "data", "_unsteered.json"))
    todo = [i for i in IDS if CAT[i] in JUDGE_CATS and i not in J]
    if todo:
        m, t = localcache.load_causal(JUDGE, keep=[JUDGE])
        digits = [t.convert_tokens_to_ids(d) for d in ("0", "1", "2")]

        def score(beh, texts):
            ctx = []
            for q, r in zip(he, texts):
                c = t.apply_chat_template([{"role": "user", "content": JUDGE_PROMPT.format(b=beh, q=q, r=r or "(empty)")}],
                                          tokenize=True, add_generation_prompt=True)
                ctx.append(list(c["input_ids"] if hasattr(c, "keys") else c))
            out = []
            for a in range(0, len(ctx), 16):
                cc = ctx[a:a + 16]
                n = max(len(x) for x in cc)
                ids = torch.full((len(cc), n), t.pad_token_id, dtype=torch.long)
                msk = torch.zeros_like(ids)
                for j, x in enumerate(cc):
                    ids[j, n - len(x):] = torch.tensor(x)
                    msk[j, n - len(x):] = 1
                with torch.no_grad():
                    lg = m(input_ids=ids.cuda(), attention_mask=msk.cuda()).logits[:, -1, digits].float()
                out += lg.argmax(-1).tolist()
            return out
        for i in todo:
            Sm = jload(os.path.join(OUT, "samples", f"{i}.json"))
            beh = TEXT[i]
            J[i] = dict(prompted=score(beh, Sm["prompted"]), unsteered=score(beh, U["texts"]),
                        **{lab: score(beh, tx) for lab, tx in Sm["steered"].items()})
            jdump(J, jp)
    Z = {}
    for i, d in J.items():
        pool = d["prompted"] + d["unsteered"]
        sd = st.pstdev(pool) if len(pool) > 1 else 0.0
        mu_u = st.mean(d["unsteered"])
        Z[i] = {lab: dict(mean=st.mean(v), z=(st.mean(v) - mu_u) / sd if sd > 0 else None) for lab, v in d.items()}
    jdump(Z, os.path.join(OUT, "judge_summary.json"))
    return [jp, os.path.join(OUT, "judge_summary.json")], f"judge scores for {len(J)} prompts"


# ---------------------------------------------------------------- report and end
def stage_report(reason=None):
    import report_distill
    path = report_distill.write(OUT, reason)
    return ([path] if not SMOKE else []), "results file"


def stage_end():
    if SMOKE:
        return [], "smoke"
    ok, head = verify_remote(BRANCH)
    with open(OVERNIGHT, "a") as f:
        f.write(f"- distill end: branch `{BRANCH}` remote {head[:7]} ({'verified' if ok else 'NOT VERIFIED'})\n")
    return [], f"job finished; branch verified={ok}"


STAGES = [("prereg", stage_prereg), ("data", stage_data), ("vectors_d", stage_vectors_d),
          ("vectors_t", stage_vectors_t), ("eval", stage_eval), ("judge", stage_judge), ("report", stage_report),
          ("end", stage_end)]


def run_stage(name, fn):
    set_status(name, state="started")
    paths, msg = fn()
    set_status(name, state="done", note=msg)
    push(paths + [STATUS], f"stage {name}: {msg}")


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    if only:
        run_stage(only, dict(STAGES)[only])
        return
    for name, _ in STAGES:
        if status().get(name, {}).get("state") == "done":
            continue
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), name]).returncode
        if rc != 0:
            log(f"stage {name} exited with {rc}")
            sys.exit(rc)


def finish(reason):
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001
        open(os.path.join(REPO_DIR, "DISTILL_PILOT.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
