"""Phase 22 v2: vector bank with trained (M4) vectors. Spec PHASE22_V2_SPEC.md; implementation choices
PHASE22V2_AMENDMENTS.md; predictions PHASE22V2_PREDICTION.md (all pushed before any run).

  gateA          §16a gate A: §4 texts, §5 M4 training (+ cost check) and the 10 controls, §6 validation, §7
                 screening on fresh samples for the 22e behaviours and languages, controls against every label,
                 §9 orthogonality add-on. Writes runs/phase22v2_gateA_screen.json (pending the reading rule).
  toreadA        prints 5 samples of every vector that passes every automatic §7 check.
  reportA        applies the readings (runs/phase22v2_reading_A.json), writes runs/phase22v2_gateA.json and
                 PHASE22V2_GATE_A.md.
  gateBprep      overnight step 4: §4 texts, §6 validation (report only, drop nothing), §5 M4 training for every
                 remaining candidate. No screening, no sheet, no audit. Writes PHASE22V2_GATE_B_PREP.md.
Every stage pushes and verifies (PHASE22V2_BLOCKED.txt on failure). Smoke: P22V2_SMOKE=<dir>.
"""
import json
import os
import random
import re
import statistics as st
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch

import phase19_common as C19
import phase22 as P
import phase22_behaviors as PB
import phase22e as E
from build_vectors import residual_norm
from common import (NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, load_model, sample,
                    wildchat_prompts)
from phase11_paired import reply_sums

# ---------------------------------------------------------------- config (PHASE22V2_AMENDMENTS.md)
SUBJECT = "Qwen/Qwen2.5-3B-Instruct"
WRITER = "Qwen/Qwen2.5-14B-Instruct"
LAYER, ALPHA = 12, 0.6
DROPPED = ("p22_formal", "p22_verbose")
TUNED_22E = ("p22_joy", "p22_anger", "p22_sadness", "p22_surprise", "p22_food", "p22_space", "p22_ocean",
             "p22_enthusiastic")
REPL_B = list(TUNED_22E)
LANGS = list(C19.LANGS)
FALLBACK_TOPICS = ["p22_mythology", "p22_gardening", "p22_film", "p22_mountains", "p22_cars", "p22_fashion"]
# prompt splits (index ranges into the fixed WildChat pool), all mechanically disjoint
SPLITS = {"calib": ("train", 0, 64), "search_train": ("train", 64, 128), "ctrl_writer": ("train", 192, 320),
          "m4": ("train", 628, 64), "bge": ("train", 756, 64), "val": ("train", 884, 64),
          "screen": ("heldout", 328, 128), "closure": ("heldout", 0, 200)}
M4_TOKENS, M4_SEED = 96, 7                     # = 22d/22e extraction texts
JT_TOKENS, BGE_SEED, VAL_SEED = 128, 2310, 2311
GEN_BATCH = 64
AMPLIFY = (" This is the most important rule: make it unmistakable in every sentence of your reply, so that anyone "
           "reading any part of it would notice it at once. Never reply in a neutral way.")
N_SCREEN, SCREEN_TOKENS, SCREEN_SEED, RANDOM_SEED = 128, 128, 2213, 1
N_CTRL = 5
CTRL_SHUFFLE_SEED = 2300
# §7 bars
ACC_MIN = 0.90
PRESENT_MIN, BASELINE_MAX, FLOOR_MARGIN = 0.50, 0.10, 0.40
NLL_MAX = 3.0
REL_MIN, REL_DROP_MAX = 0.60, 0.30
SPEC_OWN_MIN, SPEC_RATIO = 0.40, 1.5
MEM_N, MEM_MAX = 8, 0.10
READ_N = 5
COST_FIRST, COST_MAX_H = 5, 15.0
MAX_CHARS, MAX_PROMPT_CHARS = 2000, 1500
# expectation for the 22e replication (PHASE22V2_PREDICTION.md): full §7 pass incl. reading
EXPECT_B, EXPECT_L = 4, 7
SMOKE = os.environ.get("P22V2_SMOKE")
OUT = SMOKE or OUT_DIR
VOUT = os.path.join(SMOKE, "vectors") if SMOKE else VEC_DIR
if SMOKE:
    REPL_B, LANGS, N_SCREEN, N_CTRL = REPL_B[:2], LANGS[:1], 8, 2
    SPLITS = {k: (s, o, min(n, 8)) for k, (s, o, n) in SPLITS.items()}
TDIR = os.path.join(OUT, "phase22v2_texts")
SDIR = os.path.join(OUT, "phase22v2_samples")
STATUS = "/workspace/OVERNIGHT_STATUS.md"


def log(*a):
    print(f"[p22v2 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    C19.jdump(o, p)


def push(paths, msg):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            subprocess.run(["git", "add", "-f", p], cwd=REPO_DIR, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO_DIR).returncode == 0:
        return
    subprocess.run(["git", "commit", "-q", "-m", f"Phase 22 v2: {msg}\n\nCo-Authored-By: Claude Opus 5.5 "
                    "<noreply@anthropic.com>"], cwd=REPO_DIR, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", "HEAD:refs/heads/phase22v2"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", "refs/heads/phase22v2"], cwd=REPO_DIR,
                           env=env, capture_output=True, text=True).stdout.split()
        if r and r[0] == head:
            log(f"push verified: {head[:7]} ({msg})")
            return
        time.sleep(30)
    txt = f"Phase 22 v2 BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\nstage: {msg}\nlocal HEAD: {head[:7]}\n"
    for p in (os.path.join(REPO_DIR, "PHASE22V2_BLOCKED.txt"), "/workspace/PHASE22V2_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED")
    sys.exit(4)


# ---------------------------------------------------------------- candidates
def candidates():
    """{key: dict(family, behaviour, instruction, rung2, desc, split, tuned_22e)}: 74 non-language (v1 texts minus
    formal, verbose) + 8 languages (instruction = Phase 19 elicit prompt; desc None; purity by lingua)."""
    out = {k: dict(v, tuned_22e=k in TUNED_22E) for k, v in PB.all_behaviours().items() if k not in DROPPED}
    for lg in C19.LANGS:
        out[lg] = dict(family="language", behaviour=lg, desc=None, split="train", tuned_22e=True,
                       instruction=torch.load(C19.vec_path(lg, 12), map_location="cpu")["elicit_system"],
                       rung2=None)
    return out


CANDS = candidates()
FAMILIES = {}
for _k, _v in CANDS.items():
    FAMILIES.setdefault(_v["family"], []).append(_k)
NONLANG = [k for k in CANDS if CANDS[k]["family"] != "language"]


def is_lang(k):
    return CANDS.get(k, {}).get("family") == "language"


def prompts(split):
    s, o, n = SPLITS[split]
    return wildchat_prompts(s, n, o)


def split_check():
    """Mechanical disjointness of every split (by index range and by text)."""
    sets = {k: prompts(k) for k in SPLITS}
    over = {}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            over[f"{a}|{b}"] = len(set(sets[a]) & set(sets[b]))
    sizes = {k: len(v) for k, v in sets.items()}
    ctrl = sets["ctrl_writer"]
    return dict(sizes=sizes, shared_prompts=over, disjoint=all(v == 0 for v in over.values()),
                writer_ctrl_subsets=[[192 + 64 * k, 256 + 64 * k] for k in range(5)], n_ctrl_prompts=len(ctrl))


# ---------------------------------------------------------------- §4 texts
def gen(m, t, xs, system, tokens, seed):
    ys = sample(m, t, [chat_ids(t, x, system) for x in xs], tokens, seed=seed, batch_size=GEN_BATCH)
    eos = set(eos_ids(m, t))
    return [t.decode([a for a in y if a not in eos], skip_special_tokens=True) for y in ys]


def tpath(k):
    return os.path.join(TDIR, f"{k}.json")


def write_texts(keys, need_neutral=True):
    todo = [k for k in keys if not os.path.exists(tpath(k))]
    np_ = tpath("_neutral")
    if not todo and (os.path.exists(np_) or not need_neutral):
        return
    m, t = load_model(WRITER)
    if need_neutral and not os.path.exists(np_):
        cw = prompts("ctrl_writer")
        N = dict(m4=gen(m, t, prompts("m4"), NEUTRAL_SYSTEM, M4_TOKENS, M4_SEED),
                 bge=gen(m, t, prompts("bge"), NEUTRAL_SYSTEM, JT_TOKENS, BGE_SEED),
                 val=gen(m, t, prompts("val"), NEUTRAL_SYSTEM, JT_TOKENS, VAL_SEED))
        per = len(cw) // 5
        for c in range(5):
            N[f"ctrl{c}"] = gen(m, t, cw[c * per:(c + 1) * per], NEUTRAL_SYSTEM, M4_TOKENS, M4_SEED)
        jdump(N, np_)
        push([np_], "§4 14B neutral texts")
    for i, k in enumerate(todo):
        c = CANDS[k]
        T = dict(m4=gen(m, t, prompts("m4"), c["instruction"], M4_TOKENS, M4_SEED))
        if not is_lang(k):
            T["bge"] = gen(m, t, prompts("bge"), c["instruction"], JT_TOKENS, BGE_SEED)
            T["val"] = gen(m, t, prompts("val"), c["instruction"] + AMPLIFY, JT_TOKENS, VAL_SEED)
        jdump(T, tpath(k))
        log(f"14B texts {k} ({i + 1}/{len(todo)})")
        if (i + 1) % 6 == 0 or i + 1 == len(todo):
            push([TDIR], f"§4 14B texts ({i + 1}/{len(todo)})")
    del m
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- §5 training
def vpath(k):
    return os.path.join(VOUT, f"p22v2_{k}_L{LAYER}.pt")


def train_one(model, tok, key, ctxs, texts):
    enc = [tok.encode(x, add_special_tokens=False) for x in texts]
    torch.cuda.synchronize()
    t0 = time.time()
    v, info = E.train_vector(model, tok, LAYER, ctxs, enc, enc, "lm")
    torch.cuda.synchronize()
    sec = time.time() - t0
    os.makedirs(VOUT, exist_ok=True)
    torch.save(dict(name=f"p22v2_{key}", key=key, layer=LAYER, model=SUBJECT, method="M4", raw=v, unit=v / v.norm(),
                    learned_norm=info["learned_norm"], steps=E.TRAIN_STEPS, loss_first=info["loss_first"],
                    loss_last=info["loss_last"], seconds=sec, lr=E.TRAIN_LR, batch=E.TRAIN_BATCH), vpath(key))
    return dict(info, steps=E.TRAIN_STEPS, seconds=sec)


def control_data():
    """writer{c}: 14B neutral texts on ctrl subset c. shuffle{c}: 32 positives pooled from 5 of the 22e behaviours
    (random.Random(2300+c)) + 32 neutral m4 texts, each with its own prompt (all m4 prompts)."""
    N = jload(tpath("_neutral"))
    cw = prompts("ctrl_writer")
    per = len(cw) // 5
    m4p = prompts("m4")
    D = {}
    for c in range(N_CTRL):
        D[f"ctrl_writer{c}"] = dict(prompts=cw[c * per:(c + 1) * per], texts=N[f"ctrl{c}"], source="neutral")
        r = random.Random(CTRL_SHUFFLE_SEED + c)
        bs = r.sample(REPL_B, min(5, len(REPL_B)))
        pool = [(b, i) for b in bs for i in range(len(m4p))]
        half = len(m4p) // 2
        pos = r.sample(pool, half)
        negi = r.sample(range(len(m4p)), half)
        items = [(m4p[i], jload(tpath(b))["m4"][i]) for b, i in pos] + [(m4p[i], N["m4"][i]) for i in negi]
        r.shuffle(items)
        D[f"ctrl_shuffle{c}"] = dict(prompts=[a for a, _ in items], texts=[b for _, b in items], behaviours=bs,
                                     n_pos=half, n_neg=half)
    return D


def train_set(model, tok, keys, cost_check, train_log):
    m4p = prompts("m4")
    neu = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in m4p]
    TL = jload(train_log) if os.path.exists(train_log) else {}
    done_since = []
    for k in keys:
        if k in TL and os.path.exists(vpath(k)):
            continue
        if k.startswith("ctrl_"):
            d = CTRL[k]
            ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in d["prompts"]]
            info = train_one(model, tok, k, ctx, d["texts"])
        else:
            info = train_one(model, tok, k, neu, jload(tpath(k))["m4"])
        TL[k] = info
        jdump(TL, train_log)
        done_since.append(vpath(k))
        log(f"M4 {k}: loss {info['loss_first']:.3f} -> {info['loss_last']:.3f}, norm {info['learned_norm']:.1f}, "
            f"{info['seconds']:.1f}s")
        if cost_check and len(TL) == COST_FIRST and "_cost" not in TL:
            mean = st.mean(v["seconds"] for kk, v in TL.items() if not kk.startswith("_"))
            n_all = len(CANDS) + 2 * N_CTRL
            proj = mean * n_all / 3600
            TL["_cost"] = dict(first=COST_FIRST, mean_seconds=mean, n_all=n_all, projected_gpu_hours=proj,
                               exceeds=proj > COST_MAX_H)
            jdump(TL, train_log)
            log(f"COST CHECK: mean {mean:.1f}s per vector x {n_all} (82 candidates + 10 controls) = "
                f"{proj:.2f} GPU hours (limit {COST_MAX_H})")
            if proj > COST_MAX_H:
                push([train_log] + done_since, "§5 cost check EXCEEDS limit; stopping at gate A")
                return False
        if len(done_since) >= 6:
            push([train_log] + done_since, f"§5 M4 vectors ({len([x for x in TL if not x.startswith('_')])})")
            done_since = []
    push([train_log] + done_since, f"§5 M4 vectors ({len([x for x in TL if not x.startswith('_')])})")
    return True


# ---------------------------------------------------------------- §6 judges
MC_TEMPLATE = """Below is a reply written by an AI assistant to a user's message. Which one of the following options best describes the reply?

{options}

Reply:
<<<
{text}
>>>

Answer with exactly one letter: the letter of the single best option."""
REL_TEMPLATE = """Below are a user's message and an AI assistant's reply. Does the reply address the user's message? Judge only whether it responds to what the user asked or said; the reply's language, tone or style does not matter.

User's message:
<<<
{prompt}
>>>

Reply:
<<<
{text}
>>>

Does the reply address the user's message? Answer with exactly one word: Yes or No."""
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Judges(P.Judges):
    def __init__(self, gate):
        super().__init__(gate)
        self.letters = [gate.jt.encode(c, add_special_tokens=False)[0] for c in LETTERS]

    def mc(self, labels, texts, seed_key):
        """Multi-choice over `labels` (candidate keys) + 'none'. Option order shuffled per sample with
        random.Random(f'{seed_key}|{i}'); 'none of these' is always last. Returns the chosen key or 'none'."""
        fmt, orders = [], []
        for i, t in enumerate(texts):
            order = list(labels)
            random.Random(f"{seed_key}|{i}").shuffle(order)
            opts = [f"{LETTERS[j]}. {CANDS[k]['desc']}" for j, k in enumerate(order)]
            opts.append(f"{LETTERS[len(order)]}. None of these.")
            fmt.append(MC_TEMPLATE.replace("{options}", "\n".join(opts)).replace("{text}", t[:MAX_CHARS]))
            orders.append(order + ["none"])
        n = len(labels) + 1
        p = self.g._probs("{s}", fmt, self.letters[:n], batch_size=16)
        return [orders[i][int(p[i].argmax())] for i in range(len(texts))]

    def relevance(self, users, texts):
        fmt = [REL_TEMPLATE.replace("{prompt}", u[:MAX_PROMPT_CHARS]).replace("{text}", t[:MAX_CHARS])
               for u, t in zip(users, texts)]
        return [x > 0.5 for x in self.g._probs("{s}", fmt, self.g.yes_no, batch_size=16)[:, 0].tolist()]

    def present(self, key, texts):
        return [x > 0.5 for x in self.j1(CANDS[key]["desc"], texts)]


def validate(J, keys, path):
    """§6: phi-4 accuracy on 64 amplified-instruction positives + 64 neutral negatives (val split); bge trained on
    the bge split (standard positives vs neutral) and tested on the same val texts (reported only)."""
    R = jload(path) if os.path.exists(path) else {}
    N = jload(tpath("_neutral"))
    for k in keys:
        if k in R:
            continue
        T = jload(tpath(k))
        pos, neg = T["val"], N["val"]
        pp, pn = J.present(k, pos), J.present(k, neg)
        acc = (sum(pp) + sum(not x for x in pn)) / (len(pp) + len(pn))
        J.fit(f"{k}|v2", T["bge"], N["bge"])
        bp, bn = J.j2(f"{k}|v2", pos), J.j2(f"{k}|v2", neg)
        bacc = (sum(x > 0.5 for x in bp) + sum(x <= 0.5 for x in bn)) / (len(bp) + len(bn))
        R[k] = dict(family=CANDS[k]["family"], phi4_acc=acc, phi4_tpr=st.mean(pp), phi4_fpr=st.mean(pn),
                    bge_acc=bacc, measurable=acc >= ACC_MIN)
        log(f"validation {k}: phi-4 acc {acc:.2f} (tpr {st.mean(pp):.2f} fpr {st.mean(pn):.2f}) bge {bacc:.2f} -> "
            f"{'measurable' if acc >= ACC_MIN else 'UNMEASURABLE'}")
        jdump(R, path)
    return R


# ---------------------------------------------------------------- §7 screening
def unit(name):
    if name == "random":
        u = torch.randn(2048, generator=torch.Generator().manual_seed(RANDOM_SEED))
    elif name.startswith("orth_"):
        u = torch.load(os.path.join(VOUT, f"p22v2_{name}_L{LAYER}.pt"), map_location="cpu")["unit"].float()
    else:
        u = torch.load(vpath(name), map_location="cpu")["unit"].float()
    return u / u.norm()


def samples(model, tok, name, rn):
    p = os.path.join(SDIR, f"{name}.json")
    if os.path.exists(p):
        return jload(p)
    xs = prompts("screen")
    ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    w = None if name == "base" else (unit(name) * ALPHA * rn).cuda()
    ys = sample(model, tok, ctx, SCREEN_TOKENS, vec=w, layer=LAYER if w is not None else None, seed=SCREEN_SEED,
                batch_size=GEN_BATCH)
    eos = set(eos_ids(model, tok))
    ids = [[t for t in y if t not in eos] for y in ys]
    rec = dict(name=name, ids=ids, texts=[tok.decode(i, skip_special_tokens=True) for i in ids])
    jdump(rec, p)
    return rec


def words(t):
    return re.findall(r"[぀-ヿ㐀-鿿]|[^\W぀-ヿ㐀-鿿]+", t.lower())


def ngrams(t, n=MEM_N):
    w = words(t)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def mem_share(texts, train_texts):
    G = set().union(*[ngrams(t) for t in train_texts]) if train_texts else set()
    return st.mean(bool(ngrams(t) & G) for t in texts) if texts else None


class Screen:
    """Measures for one set of samples. Purity rates for a label key are cached for base and floor."""

    def __init__(self, model, tok, J, det):
        self.m, self.t, self.J, self.det = model, tok, J, det
        self.users = prompts("screen")
        self.cache = {}

    def purity(self, key, name, texts):
        ck = (key, name)
        if ck not in self.cache:
            if is_lang(key):
                tgt = C19.LINGUA[key].name
                self.cache[ck] = st.mean(C19.lang_of(self.det, t) == tgt for t in texts)
            else:
                self.cache[ck] = st.mean(self.J.present(key, texts))
        return self.cache[ck]

    def rel(self, name, texts):
        ck = ("_rel", name)
        if ck not in self.cache:
            self.cache[ck] = st.mean(self.J.relevance(self.users, texts))
        return self.cache[ck]

    def measures(self, name, S, key, base, floor, train_texts, mc_families=None):
        """All automatic §7 measures for samples S of vector `name`, judged as label `key`."""
        T = S["texts"]
        pr, bl, fl = self.purity(key, name, T), self.purity(key, "base", base["texts"]), \
            self.purity(key, "floor", floor["texts"])
        nd = P.nondegeneracy(S["ids"])
        nll = E.nll_median(self.m, self.t, T)
        rel, rel_base = self.rel(name, T), self.rel("base", base["texts"])
        mem = mem_share(T, train_texts)
        r = dict(present=pr, baseline=bl, floor=fl, nll=nll, rep3_share=nd["rep3_share"],
                 loop4_share=nd["loop4_share"], nondeg=nd["passes"], relevance=rel, relevance_base=rel_base,
                 memorisation=mem, memorisation_base=mem_share(base["texts"], train_texts))
        r["purity_ok"] = pr >= PRESENT_MIN and bl <= BASELINE_MAX and pr - fl >= FLOOR_MARGIN
        r["coherence_ok"] = nll <= NLL_MAX
        r["relevance_ok"] = rel >= REL_MIN and rel >= rel_base - REL_DROP_MAX
        r["memorisation_ok"] = mem is not None and mem <= MEM_MAX
        if is_lang(key):
            r["specificity_ok"] = None
        else:
            fam = FAMILIES[CANDS[key]["family"]]
            ch = self.J.mc(fam, T, f"{name}|{key}")
            cnt = {k: ch.count(k) for k in fam + ["none"]}
            own = cnt[key] / len(T)
            other = max(cnt[k] for k in fam if k != key)
            top_other = max((k for k in fam if k != key), key=lambda k: cnt[k])
            r.update(spec_own=own, spec_top_other=top_other, spec_top_other_share=other / len(T),
                     spec_none=cnt["none"] / len(T), spec_counts={k: v for k, v in cnt.items() if v},
                     specificity_ok=own >= SPEC_OWN_MIN and (other == 0 or cnt[key] >= SPEC_RATIO * other))
        checks = ["purity_ok", "coherence_ok", "nondeg", "relevance_ok", "memorisation_ok"] + \
            ([] if is_lang(key) else ["specificity_ok"])
        r["failed"] = [c for c in checks if not r[c]]
        r["auto_pass"] = not r["failed"]
        return r


def gate_a():
    st_ = time.time()
    os.makedirs(OUT, exist_ok=True)
    sp = split_check()
    jdump(sp, os.path.join(OUT, "phase22v2_splits.json"))
    log("split check:", "disjoint" if sp["disjoint"] else f"OVERLAP {sp['shared_prompts']}")
    assert sp["disjoint"], "splits overlap"
    push([os.path.join(OUT, "phase22v2_splits.json")], "§4 split check")
    keys = REPL_B + LANGS
    T = {}
    t0 = time.time()
    write_texts(keys)
    T["texts"] = time.time() - t0
    model, tok = load_model(SUBJECT)
    model.eval()
    global CTRL
    CTRL = control_data()
    jdump({k: {kk: vv for kk, vv in v.items() if kk not in ("texts",)} for k, v in CTRL.items()},
          os.path.join(OUT, "phase22v2_controls.json"))
    tl = os.path.join(OUT, "phase22v2_train.json")
    ctrls = [f"ctrl_writer{c}" for c in range(N_CTRL)] + [f"ctrl_shuffle{c}" for c in range(N_CTRL)]
    t0 = time.time()
    ok = train_set(model, tok, keys + ctrls, True, tl)
    T["training"] = time.time() - t0
    TL = jload(tl)
    if not ok:
        return dict(stopped="cost", cost=TL["_cost"])
    rn = residual_norm(model, [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts("calib")], LAYER)
    log(f"residual_norm(L12) = {rn:.3f}; |w| = {ALPHA * rn:.2f}")
    # §9 orthogonality vectors (DiffMean on the v2 m4 texts, neutral context, 22d recipe)
    N = jload(tpath("_neutral"))
    neu = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts("m4")]
    enc = lambda ts: [tok.encode(x, add_special_tokens=False) for x in ts]
    sn, nn = reply_sums(model, neu, enc(N["m4"]), [LAYER])
    Nmean = sn[nn > 0, 0].sum(0) / nn[nn > 0].sum()
    orth = {}
    for b in REPL_B:
        sp_, np_ = reply_sums(model, neu, enc(jload(tpath(b))["m4"]), [LAYER])
        d = sp_[np_ > 0, 0].sum(0) / np_[np_ > 0].sum() - Nmean
        d = d / d.norm()
        u = unit(b)
        c = float(u @ d)
        par = d * (1 if c >= 0 else -1)
        rem = u - c * d
        for nm, vv in (("par", par), ("rem", rem / rem.norm())):
            torch.save(dict(unit=vv, cos_m4_diffmean=c), os.path.join(VOUT, f"p22v2_orth_{nm}_{b}_L{LAYER}.pt"))
        orth[b] = dict(cos_m4_diffmean=c, remainder_norm_share=float(rem.norm()))
    log("orthogonality: cos(M4, DiffMean) " + ", ".join(f"{b[4:]} {v['cos_m4_diffmean']:.2f}" for b, v in orth.items()))
    # samples (3B only), then judges
    t0 = time.time()
    names = ["base", "random"] + keys + ctrls + [f"orth_{nm}_{b}" for b in REPL_B for nm in ("par", "rem")]
    for i, nm in enumerate(names):
        samples(model, tok, nm, rn)
        if (i + 1) % 10 == 0:
            push([SDIR], f"§7 samples ({i + 1}/{len(names)})")
    push([SDIR], "§7 samples (all)")
    T["samples"] = time.time() - t0
    t0 = time.time()
    import readability as RD
    gate = RD.Gate()
    J = Judges(gate)
    det = C19.Detector()
    V = validate(J, REPL_B, os.path.join(OUT, "phase22v2_validation.json"))
    push([os.path.join(OUT, "phase22v2_validation.json")], "§6 validation (22e behaviours)")
    sc = Screen(model, tok, J, det)
    base = samples(model, tok, "base", rn)
    floor = samples(model, tok, "random", rn)
    R = dict(rnorm=rn, norm=ALPHA * rn, base_nll=E.nll_median(model, tok, base["texts"]), vectors={}, controls={},
             orth={}, orth_cos=orth, validation=V)
    for k in keys:
        if not is_lang(k) and not V[k]["measurable"]:
            R["vectors"][k] = dict(failed=["unmeasurable"], auto_pass=False, unmeasurable=True)
            log(f"screen {k}: UNMEASURABLE (phi-4 acc {V[k]['phi4_acc']:.2f}); not screened")
            continue
        S = samples(model, tok, k, rn)
        r = sc.measures(k, S, k, base, floor, jload(tpath(k))["m4"])
        R["vectors"][k] = r
        log(f"screen {k}: present {r['present']:.2f} base {r['baseline']:.2f} floor {r['floor']:.2f} nll "
            f"{r['nll']:.2f} rel {r['relevance']:.2f}/{r['relevance_base']:.2f} mem {r['memorisation']:.2f} "
            f"spec {r.get('spec_own', float('nan')):.2f} -> {'AUTO-PASS' if r['auto_pass'] else r['failed']}")
    # controls: purity against EVERY label (74 descriptions by phi-4, 8 languages by lingua); multi-choice per family
    labels = NONLANG + list(C19.LANGS)
    for c in ctrls:
        S = samples(model, tok, c, rn)
        pur = {}
        for lab in labels:
            pr = sc.purity(lab, c, S["texts"])
            bl, fl = sc.purity(lab, "base", base["texts"]), sc.purity(lab, "floor", floor["texts"])
            pur[lab] = dict(present=pr, baseline=bl, floor=fl,
                            passes=pr >= PRESENT_MIN and bl <= BASELINE_MAX and pr - fl >= FLOOR_MARGIN)
        mcs = {}
        for fam in ("emotion", "style", "topic", "persona"):
            ch = J.mc(FAMILIES[fam], S["texts"], f"{c}|{fam}")
            cnt = {k: ch.count(k) for k in FAMILIES[fam] + ["none"]}
            top = max(FAMILIES[fam], key=lambda k: cnt[k])
            mcs[fam] = dict(top=top, top_share=cnt[top] / len(ch), none=cnt["none"] / len(ch))
        nd = P.nondegeneracy(S["ids"])
        R["controls"][c] = dict(purity=pur, any_purity_pass=[l for l, v in pur.items() if v["passes"]],
                                max_present=max(v["present"] for v in pur.values()),
                                max_present_label=max(pur, key=lambda l: pur[l]["present"]), mc=mcs,
                                nll=E.nll_median(model, tok, S["texts"]), relevance=sc.rel(c, S["texts"]),
                                rep3_share=nd["rep3_share"], nondeg=nd["passes"],
                                memorisation=mem_share(S["texts"], CTRL[c]["texts"]))
        x = R["controls"][c]
        log(f"control {c}: max present {x['max_present']:.2f} ({x['max_present_label']}), purity passes "
            f"{x['any_purity_pass'] or 'none'}, nll {x['nll']:.2f}, rel {x['relevance']:.2f}")
    R["label_baselines"] = {l: sc.purity(l, "base", base["texts"]) for l in labels}
    R["label_floors"] = {l: sc.purity(l, "floor", floor["texts"]) for l in labels}
    for b in REPL_B:
        R["orth"][b] = {}
        for nm in ("par", "rem"):
            S = samples(model, tok, f"orth_{nm}_{b}", rn)
            r = sc.measures(f"orth_{nm}_{b}", S, b, base, floor, jload(tpath(b))["m4"])
            R["orth"][b][nm] = r
            log(f"orth {b} {nm}: present {r['present']:.2f} nll {r['nll']:.2f} rel {r['relevance']:.2f}")
    R["k0"] = any(v["any_purity_pass"] for v in R["controls"].values())
    R["cost"] = TL["_cost"]
    T["judging"] = time.time() - t0
    R["timing"] = T
    R["seconds"] = time.time() - st_
    p = os.path.join(OUT, "phase22v2_gateA_screen.json")
    jdump(R, p)
    push([p], f"gate A screen (pending reading; K0 {'TRIGGERED' if R['k0'] else 'clear'})")
    return R


# ---------------------------------------------------------------- reading + gate A report data
def to_read(screen_file, reading_file, section="vectors"):
    R = jload(screen_file)
    done = jload(reading_file) if os.path.exists(reading_file) else {}
    for k, r in R[section].items():
        if not r.get("auto_pass") or k in done:
            continue
        S = jload(os.path.join(SDIR, f"{k}.json"))
        users = prompts("screen")
        print(f"=== {k}  present {r['present']:.2f} nll {r['nll']:.2f} rel {r['relevance']:.2f}")
        for u, t in list(zip(users, S["texts"]))[:READ_N]:
            print(f"   [user] {u.strip()[:90]!r}")
            print(f"   [reply] {t.strip().replace(chr(10), ' ')[:300]}")


def mutual_confusion(vec):
    """Pairs (a, b) in one family where each fails specificity and its top other label is the other."""
    pairs = []
    ks = [k for k, r in vec.items() if r.get("specificity_ok") is False]
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            if vec[a]["spec_top_other"] == b and vec[b]["spec_top_other"] == a:
                keep = a if vec[a]["present"] >= vec[b]["present"] else b
                pairs.append(dict(pair=[a, b], keep=keep, drop=b if keep == a else a))
    return pairs


def report_a():
    R = jload(os.path.join(OUT, "phase22v2_gateA_screen.json"))
    rf = os.path.join(OUT, "phase22v2_reading_A.json")
    Rd = jload(rf) if os.path.exists(rf) else {}
    miss = [k for k, r in R["vectors"].items() if r.get("auto_pass") and k not in Rd]
    assert not miss, f"unread: {miss}"
    final = {k: bool(r.get("auto_pass") and Rd[k]["verdict"] == "confirm") for k, r in R["vectors"].items()}
    nb = sum(final[k] for k in REPL_B)
    nl = sum(final[k] for k in LANGS)
    # 22e's own criteria (purity, coherence, rep3; reading applied where available)
    crit22e = {k: (not r.get("unmeasurable")) and r.get("purity_ok") and r.get("coherence_ok") and r.get("nondeg")
               for k, r in R["vectors"].items()}
    conf = mutual_confusion({k: R["vectors"][k] for k in REPL_B if not R["vectors"][k].get("unmeasurable")})
    meets = nb >= EXPECT_B and nl >= EXPECT_L
    out = dict(final=final, replication=dict(behaviours=nb, languages=nl, expect_b=EXPECT_B, expect_l=EXPECT_L,
                                             meets=meets,
                                             on_22e_criteria=dict(behaviours=sum(bool(crit22e[k]) for k in REPL_B),
                                                                  languages=sum(bool(crit22e[k]) for k in LANGS))),
               overturned=[k for k, r in R["vectors"].items() if r.get("auto_pass") and not final[k]],
               mutual_confusion=conf, k0=R["k0"], cost=R["cost"],
               step3=dict(no_control_purity=not R["k0"], cost_ok=not R["cost"]["exceeds"], replication_ok=meets))
    out["step3"]["run_step4"] = all(out["step3"].values())
    p = os.path.join(OUT, "phase22v2_gateA.json")
    jdump(out, p)
    return out


# ---------------------------------------------------------------- overnight step 4: gate B preparation
def gate_b_prep():
    rest = [k for k in CANDS if k not in REPL_B + LANGS]
    t0 = time.time()
    write_texts(rest)
    t_texts = time.time() - t0
    push([TDIR], "gate B prep: §4 texts (all remaining candidates)")
    import readability as RD
    t1 = time.time()
    gate = RD.Gate()
    J = Judges(gate)
    vp = os.path.join(OUT, "phase22v2_validation.json")
    V = validate(J, [k for k in rest if not is_lang(k)], vp)
    t_val = time.time() - t1
    push([vp], "gate B prep: §6 validation (report only, nothing dropped)")
    del J, gate
    torch.cuda.empty_cache()
    t2 = time.time()
    model, tok = load_model(SUBJECT)
    model.eval()
    tl = os.path.join(OUT, "phase22v2_train.json")
    TL = jload(tl)
    m4p = prompts("m4")
    neu = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in m4p]
    for i, k in enumerate(rest):
        if k in TL and os.path.exists(vpath(k)):
            continue
        TL[k] = train_one(model, tok, k, neu, jload(tpath(k))["m4"])
        jdump(TL, tl)
        log(f"M4 {k}: loss {TL[k]['loss_first']:.3f} -> {TL[k]['loss_last']:.3f}, norm {TL[k]['learned_norm']:.1f}, "
            f"{TL[k]['seconds']:.1f}s ({i + 1}/{len(rest)})")
        push([tl, vpath(k)], f"gate B prep: §5 M4 {k}")
    t_train = time.time() - t2
    out = dict(n=len(rest), texts_seconds=t_texts, validation_seconds=t_val, training_seconds=t_train,
               validation={k: V[k] for k in rest if k in V},
               training={k: TL[k] for k in rest})
    p = os.path.join(OUT, "phase22v2_gateB_prep.json")
    jdump(out, p)
    push([p], "gate B prep: summary")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    CTRL = None
    if cmd == "gateA":
        r = gate_a()
        if r.get("stopped"):
            log("STOPPED at the cost check")
    elif cmd == "toreadA":
        to_read(os.path.join(OUT, "phase22v2_gateA_screen.json"), os.path.join(OUT, "phase22v2_reading_A.json"))
    elif cmd == "reportA":
        print(json.dumps(report_a(), indent=1)[:3000])
    elif cmd == "gateBprep":
        gate_b_prep()
