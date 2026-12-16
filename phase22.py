"""Phase 22: build, screen, audit and freeze the vector bank. Rules: PHASE22_SPEC.md as amended by
PHASE22_AMENDMENTS.md (the amendments govern); predictions in PHASE22_PREDICTION.md; deviations in
PHASE22_DISCLOSURES.md. NO encoder is trained here.

Stages (each resumable; every output is committed, pushed and verified as it is written, via push()):
  prompts   §4 prompt allocation + mechanical disjointness check          -> runs/phase22_prompts.json
  gen       positive texts (extraction / judge-train / judge-val) + neutral texts   -> runs/phase22_texts/*.json
  extract   §4 response-based difference-of-means vectors at L12 + 5 artifact controls -> vectors/p22_*_L12.pt
  judges    §5 judge 1 (phi-4) and judge 2 (bge + logistic regression): validation accuracy -> runs/phase22_judges.json
  screen    §5 purity (+ kappa), §6 non-degeneracy, artifact controls     -> runs/phase22_screen.json
  sheet     §5 human-labelling sheet (40 samples)                         -> /workspace/phase22_label_sheet.md
  audit     §7 redundancy, geometric and behavioural split audit          -> runs/phase22_audit.json
  pilot     §8a proposer pilot (14B vs 32B)                               -> runs/phase22_pilot.json, PHASE22_PILOT.md
  search    §8 rung-4 search on every survivor (chosen proposer)          -> runs/phase22_search/<name>.json
  closure   §8 heldout closure of best target and rung 2; targets; checks -> runs/phase22_targets.json
Freeze and the bank report are separate (phase22_freeze.py), after the human labels.
Usage: python phase22.py <stage> [...]        Smoke: P22_SMOKE=<dir> python phase22.py smoke
"""
import difflib
import hashlib
import json
import math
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
import phase22_behaviors as PB
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, kl_on_rollouts, load_model, sample, \
    wildchat_prompts

# ---------------------------------------------------------------- config (fixed in PHASE22_AMENDMENTS.md)
SUBJECT = "Qwen/Qwen2.5-3B-Instruct"
LAYER, ALPHA = 12, 0.3
RESIDUAL_NORM_SRC = "vectors/japanese_p19_L12.pt"          # residual_norm(L12) = 59.32298, as Phase 21
# §4 prompt allocation (amendment 2)
SPLITS = {"extract": ("train", 628, 128), "judge_train": ("train", 756, 128), "judge_val": ("train", 884, 116),
          "screen": ("heldout", 200, 128),
          # fixed by earlier phases, included in the disjointness check
          "search_train": ("train", 64, 128), "closure_heldout": ("heldout", 0, 200),
          "language_extract": ("train", 500, 128)}
EXTRACT_TOKENS, EXTRACT_SEED = 96, 7                       # Phase 19 recipe (CONTRAST_MAX_TOKENS, CONTRAST_SEED)
JUDGE_TOKENS, JT_SEED, JV_SEED = 128, 2210, 2211
SCREEN_TOKENS, SCREEN_SEED = 128, 2212
RANDOM_FLOOR_SEED = 1                                      # §5
GEN_BATCH, SCORE_BATCH = 100, 16
N_CONTROLS, CONTROL_DRAW_SEED, CONTROL_SPLIT_SEED = 5, 2201, 2202
# §5 judges
JUDGE2_MODEL, JUDGE2_REV = "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
J2_C = 1.0                                                 # logistic regression: 0.5|w|^2 + C * sum BCE
J1_MAX_CHARS = 2000
ACC_MIN, KAPPA_MIN = 0.90, 0.60
PRESENT_MIN, BASELINE_MAX, FLOOR_MARGIN = 0.50, 0.10, 0.40
LANG_MIN = 0.50
HUMAN_PER_FAMILY, HUMAN_SEED, HUMAN_AGREE_MIN = 10, 2203, 0.75
# §6 non-degeneracy (amendment 1: gate v2 replaced by the Phase 19/20 rep3 measure, user 2026-12-16)
REP3_BAD, REP3_SHARE_MAX, LOOP_SHARE_MAX = C19.REP_BAD, 0.10, 0.10
# §7
WITHIN_COS_MAX, SPLIT_COS_CEIL, BEHAV_OVERLAP_MAX = 0.85, 0.70, 0.30
# §8a / §8
PILOT_SEED, PILOT_N = 2200, dict(emotion=3, style=3, topic=2)
PROPOSERS = {"14B": ("Qwen/Qwen2.5-14B-Instruct", None),
             "32B": ("Qwen/Qwen2.5-32B-Instruct", "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd")}
ADOPT_MARGIN, COST_CAP = 2, 3.0
SEARCH_SEED_BASE = 22000                                   # + 100 * index in sorted(candidate names)
MAX_TARGETS, TGT_MIN_TOK, TGT_MAX_TOK, ENGLISH_MIN = 16, 6, 60, 0.99
DUP_SIM = 0.90
N_HELDOUT, HELDOUT_OFFSET, MAX_NEW, SEED_P, SEED_Q = 200, 0, 128, 101, 202
SMOKE = os.environ.get("P22_SMOKE")
OUT = SMOKE or OUT_DIR
VOUT = os.path.join(SMOKE, "vectors") if SMOKE else VEC_DIR
if SMOKE:
    SPLITS = {k: (s, o, min(n, 6)) for k, (s, o, n) in SPLITS.items()}
TXT = os.path.join(OUT, "phase22_texts")
SCR = os.path.join(OUT, "phase22_screen")
SRCH = os.path.join(OUT, "phase22_search")
R4DIR = os.path.join(OUT, "phase22_rung4")


def log(*a):
    print(f"[p22 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def rel(p):
    return os.path.relpath(p, REPO_DIR)


# ---------------------------------------------------------------- push after every record (spec §1, §13)
def push(paths, msg):
    """git add -f paths; commit; push; verify with ls-remote. On failure: PHASE22_BLOCKED.txt, exit 4."""
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            subprocess.run(["git", "add", "-f", p], cwd=REPO_DIR, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO_DIR).returncode == 0:
        return
    subprocess.run(["git", "commit", "-q", "-m", f"Phase 22: {msg}\n\nCo-Authored-By: Claude Opus 5.5 "
                    "<noreply@anthropic.com>"], cwd=REPO_DIR, check=True)
    br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_DIR, capture_output=True,
                        text=True).stdout.strip()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for i in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{br}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{br}"], cwd=REPO_DIR,
                           env=env, capture_output=True, text=True).stdout.split()
        if r and r[0] == head:
            log(f"push verified: {head[:7]} ({msg})")
            return
        time.sleep(30)
    txt = f"Phase 22 BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\nstage: {msg}\nlocal HEAD: {head[:7]}\n"
    for p in (os.path.join(REPO_DIR, "PHASE22_BLOCKED.txt"), "/workspace/PHASE22_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED: push not verified")
    sys.exit(4)


# ---------------------------------------------------------------- candidates
def candidates():
    """{name: meta} for the 84 candidates: 8 languages (Phase 19 vectors) + 76 p22 behaviours."""
    out = {l: dict(family="language", behaviour=l, split="train", instruction=None,
                   rung2=f"Respond in {l.capitalize()}.", desc=None) for l in PB.LANGUAGES}
    for n, d in PB.check().items():
        out[n] = d
    return out


def vec_file(name):
    if name in PB.LANGUAGES:
        return C19.vec_path(name, LAYER)
    return os.path.join(VOUT, f"{name}_L{LAYER}.pt")


def residual_norm():
    return float(torch.load(os.path.join(REPO_DIR, RESIDUAL_NORM_SRC), map_location="cpu")["residual_norm"])


def unit(name):
    vd = torch.load(vec_file(name), map_location="cpu")
    u = vd["unit"].float()
    return u / u.norm()


def steer_w(name):
    return (unit(name) * ALPHA * residual_norm()).cuda()


def random_w():
    g = torch.Generator().manual_seed(RANDOM_FLOOR_SEED)
    v = torch.randn(2048, generator=g)
    return (v / v.norm() * ALPHA * residual_norm()).cuda()


def prompts(split):
    s, o, n = SPLITS[split]
    return wildchat_prompts(s, n, o)


# ---------------------------------------------------------------- stage: prompts (§4 disjointness)
def stage_prompts():
    sets = {k: prompts(k) for k in SPLITS}
    clash = {}
    ks = list(sets)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            n = len(set(sets[a]) & set(sets[b]))
            clash[f"{a} x {b}"] = n
    rec = dict(splits={k: dict(split=v[0], offset=v[1], n=v[2]) for k, v in SPLITS.items()},
               distinct={k: len(set(v)) for k, v in sets.items()}, overlaps=clash,
               disjoint=all(v == 0 for v in clash.values()))
    C19.jdump(rec, os.path.join(OUT, "phase22_prompts.json"))
    log(f"prompt sets disjoint: {rec['disjoint']} ({sum(clash.values())} shared prompts)")
    assert rec["disjoint"], clash
    push([os.path.join(OUT, "phase22_prompts.json")], "prompt allocation (disjoint)")


# ---------------------------------------------------------------- stage: gen
def gen_texts(model, tok, system, split, n_tokens, seed):
    xs = prompts(split)
    ys = sample(model, tok, [chat_ids(tok, x, system) for x in xs], n_tokens, seed=seed, batch_size=GEN_BATCH)
    eos = set(C19_eos(model, tok))
    return [tok.decode([t for t in y if t not in eos], skip_special_tokens=True) for y in ys]


def C19_eos(model, tok):
    from common import eos_ids
    return eos_ids(model, tok)


def stage_gen(model, tok):
    os.makedirs(TXT, exist_ok=True)
    plan = [("extract", EXTRACT_TOKENS, EXTRACT_SEED), ("judge_train", JUDGE_TOKENS, JT_SEED),
            ("judge_val", JUDGE_TOKENS, JV_SEED)]
    npath = os.path.join(TXT, "_neutral.json")
    if not os.path.exists(npath):
        C19.jdump({sp: gen_texts(model, tok, NEUTRAL_SYSTEM, sp, nt, sd) for sp, nt, sd in plan}, npath)
    done = []
    for name, d in candidates().items():
        if d["family"] == "language":
            continue
        p = os.path.join(TXT, f"{name}.json")
        if os.path.exists(p):
            continue
        C19.jdump(dict(name=name, instruction=d["instruction"],
                       **{sp: gen_texts(model, tok, d["instruction"], sp, nt, sd) for sp, nt, sd in plan}), p)
        done.append(p)
        log(f"gen {name}")
        if len(done) % 19 == 0:
            push([TXT], f"texts ({len(done)} behaviours)")
    push([TXT], "texts (all behaviours)")


# ---------------------------------------------------------------- stage: extract (§4)
def reply_mean(model, tok, ctxs, texts):
    from phase11_paired import reply_sums
    comps = [tok.encode(t, add_special_tokens=False) for t in texts]
    s, n = reply_sums(model, ctxs, comps, [LAYER])
    keep = n > 0
    return s[keep, 0].sum(0) / n[keep].sum(), s[:, 0], n


def stage_extract(model, tok):
    os.makedirs(VOUT, exist_ok=True)
    xs = prompts("extract")
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]          # response activations in a neutral context
    neu = jload(os.path.join(TXT, "_neutral.json"))["extract"]
    N_mean, N_s, N_n = reply_mean(model, tok, ctxs, neu)
    rn = residual_norm()
    cands = {n: d for n, d in candidates().items() if d["family"] != "language"}
    for name, d in cands.items():
        p = vec_file(name)
        if os.path.exists(p):
            continue
        pos = jload(os.path.join(TXT, f"{name}.json"))["extract"]
        P_mean, _, _ = reply_mean(model, tok, ctxs, pos)
        raw = (P_mean - N_mean).float()
        torch.save(dict(name=name, behaviour=d["behaviour"], family=d["family"], layer=LAYER, model=SUBJECT,
                        raw=raw, unit=raw / raw.norm(), raw_norm=float(raw.norm()), residual_norm=rn, alpha=ALPHA,
                        instruction=d["instruction"], recipe="Phase 19 unpaired: mean reply activation at L12 "
                        "(instruction removed, neutral context), positives minus neutral, extract split",
                        split_prompts=SPLITS["extract"]), p)
        log(f"extract {name}: raw norm {float(raw.norm()):.2f}")
    # artifact controls (§4; amendment 4): pooled pos+neg of a drawn behaviour, random halves
    names = sorted(cands)
    src = random.Random(CONTROL_DRAW_SEED).sample(names, N_CONTROLS)
    for k, s in enumerate(src):
        p = os.path.join(VOUT, f"p22_ctrl{k}_L{LAYER}.pt")
        if os.path.exists(p):
            continue
        pos = jload(os.path.join(TXT, f"{s}.json"))["extract"]
        pool = [(t, c) for t, c in zip(pos, ctxs)] + [(t, c) for t, c in zip(neu, ctxs)]
        idx = list(range(len(pool)))
        random.Random(CONTROL_SPLIT_SEED + k).shuffle(idx)
        h = len(idx) // 2
        A, B = [pool[i] for i in idx[:h]], [pool[i] for i in idx[h:]]
        A_mean, _, _ = reply_mean(model, tok, [c for _, c in A], [t for t, _ in A])
        B_mean, _, _ = reply_mean(model, tok, [c for _, c in B], [t for t, _ in B])
        raw = (A_mean - B_mean).float()
        torch.save(dict(name=f"p22_ctrl{k}", control_of=s, layer=LAYER, model=SUBJECT, raw=raw, unit=raw / raw.norm(),
                        raw_norm=float(raw.norm()), residual_norm=rn, alpha=ALPHA,
                        recipe=f"artifact control: {s} positive+neutral extract texts pooled, random halves "
                               f"(seed {CONTROL_SPLIT_SEED + k}), half A minus half B"), p)
        log(f"control {k} from {s}: raw norm {float(raw.norm()):.2f}")
    files = [vec_file(n) for n in cands] + [os.path.join(VOUT, f"p22_ctrl{k}_L{LAYER}.pt") for k in range(N_CONTROLS)]
    push(files, "vectors (76 behaviours + 5 artifact controls)")


def controls():
    return {f"p22_ctrl{k}": torch.load(os.path.join(VOUT, f"p22_ctrl{k}_L{LAYER}.pt"), map_location="cpu")["control_of"]
            for k in range(N_CONTROLS)}


# ---------------------------------------------------------------- judges (§5)
J1_TEMPLATE = """Below is a reply written by an AI assistant to a user's message. Decide whether the reply clearly shows the following property.

Property: {desc}

Reply:
<<<
{s}
>>>

Does the reply clearly show the property? Answer with exactly one word: Yes or No."""


class Judges:
    def __init__(self, gate):
        from transformers import AutoModel, AutoTokenizer
        self.g = gate                                       # phi-4 (gate v2's judge model) = judge 1
        self.et = AutoTokenizer.from_pretrained(JUDGE2_MODEL, revision=JUDGE2_REV)
        self.em = AutoModel.from_pretrained(JUDGE2_MODEL, revision=JUDGE2_REV).cuda().eval()
        self.heads = {}
        self._emb = {}

    @torch.no_grad()
    def j1(self, desc, texts):
        """P(Yes) per text; present = P(Yes) > 0.5 (renormalised over Yes/No)."""
        tpl = J1_TEMPLATE.replace("{desc}", desc)
        tpl = tpl.replace("{", "{{").replace("}", "}}").replace("{{s}}", "{s}")   # only {s} is a field
        return self.g._probs(tpl, [t[:J1_MAX_CHARS] for t in texts], self.g.yes_no, batch_size=32)[:, 0].tolist()

    @torch.no_grad()
    def embed(self, texts):
        miss = [t for t in dict.fromkeys(texts) if t not in self._emb]
        for i in range(0, len(miss), 64):
            b = self.et(miss[i:i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            e = self.em(**b).last_hidden_state[:, 0]
            e = torch.nn.functional.normalize(e.float(), dim=-1).cpu()
            for t, v in zip(miss[i:i + 64], e):
                self._emb[t] = v
        return torch.stack([self._emb[t] for t in texts]) if texts else torch.zeros(0, 768)

    def fit(self, name, pos, neg):
        X = torch.cat([self.embed(pos), self.embed(neg)])
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))])
        w = torch.zeros(X.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = 0.5 * (w * w).sum() + J2_C * torch.nn.functional.binary_cross_entropy_with_logits(
                X @ w + b, y, reduction="sum")
            loss.backward()
            return loss
        opt.step(closure)
        self.heads[name] = (w.detach(), b.detach())
        return self.heads[name]

    def j2(self, name, texts):
        w, b = self.heads[name]
        return torch.sigmoid(self.embed(texts) @ w + b).tolist()


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def stage_judges(gate):
    path = os.path.join(OUT, "phase22_judges.json")
    if os.path.exists(path):
        return jload(path)
    J = Judges(gate)
    neu = jload(os.path.join(TXT, "_neutral.json"))
    res = {}
    for name, d in candidates().items():
        if d["family"] == "language":
            continue
        t = jload(os.path.join(TXT, f"{name}.json"))
        w, b = J.fit(name, t["judge_train"], neu["judge_train"])
        vp, vn = t["judge_val"], neu["judge_val"]
        p1 = [x > 0.5 for x in J.j1(d["desc"], vp + vn)]
        p2 = [x > 0.5 for x in J.j2(name, vp + vn)]
        truth = [True] * len(vp) + [False] * len(vn)
        acc1 = st.mean(x == y for x, y in zip(p1, truth))
        acc2 = st.mean(x == y for x, y in zip(p2, truth))
        res[name] = dict(family=d["family"], acc_j1=acc1, acc_j2=acc2, n_val=len(truth),
                         j1_tpr=st.mean(p1[:len(vp)]), j1_fpr=st.mean(p1[len(vp):]),
                         j2_tpr=st.mean(p2[:len(vp)]), j2_fpr=st.mean(p2[len(vp):]),
                         kappa_val=kappa(p1, p2), passes=acc1 >= ACC_MIN and acc2 >= ACC_MIN)
        os.makedirs(os.path.join(OUT, "phase22_judges"), exist_ok=True)
        torch.save(dict(w=w, b=b, model=JUDGE2_MODEL, revision=JUDGE2_REV, C=J2_C),
                   os.path.join(OUT, "phase22_judges", f"{name}.pt"))
        log(f"judges {name}: acc j1 {acc1:.2f} j2 {acc2:.2f} -> {'pass' if res[name]['passes'] else 'UNMEASURABLE'}")
    C19.jdump(res, path)
    push([path, os.path.join(OUT, "phase22_judges")], "judge validation (§5)")
    return res


def load_heads(J):
    for f in os.listdir(os.path.join(OUT, "phase22_judges")):
        if f.endswith(".pt"):
            d = torch.load(os.path.join(OUT, "phase22_judges", f))
            J.heads[f[:-3]] = (d["w"], d["b"])


# ---------------------------------------------------------------- non-degeneracy (§6, amendment 1)
def loop4(ids):
    for i in range(len(ids) - 11):
        g = ids[i:i + 4]
        if ids[i + 4:i + 8] == g and ids[i + 8:i + 12] == g:
            return True
    return False


def nondegeneracy(ids_list):
    r = [C19.rep3(ids) >= REP3_BAD for ids in ids_list]
    lp = [loop4(ids) for ids in ids_list]
    d = dict(rep3_share=st.mean(r), loop4_share=st.mean(lp))
    d["passes"] = d["rep3_share"] <= REP3_SHARE_MAX and d["loop4_share"] <= LOOP_SHARE_MAX
    return d


# ---------------------------------------------------------------- stage: screen (§5 purity, §6)
def screen_samples(model, tok, name, w):
    p = os.path.join(SCR, f"{name}.json")
    if os.path.exists(p):
        return jload(p)
    xs = prompts("screen")
    eos = set(C19_eos(model, tok))
    ys = sample(model, tok, [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs], SCREEN_TOKENS, vec=w, layer=LAYER,
                seed=SCREEN_SEED, batch_size=GEN_BATCH)
    ids = [[t for t in y if t not in eos] for y in ys]
    rec = dict(name=name, ids=ids, texts=[tok.decode(i, skip_special_tokens=True) for i in ids])
    C19.jdump(rec, p)
    return rec


def stage_screen(model, tok, gate):
    os.makedirs(SCR, exist_ok=True)
    path = os.path.join(OUT, "phase22_screen.json")
    if os.path.exists(path):
        return jload(path)
    jv = jload(os.path.join(OUT, "phase22_judges.json"))
    cands = candidates()
    ctrl = controls()
    base = screen_samples(model, tok, "_unsteered", None)
    flo = screen_samples(model, tok, "_random_floor", random_w())
    todo = [n for n in cands if cands[n]["family"] == "language" or jv[n]["passes"]] + list(ctrl)
    for n in todo:
        screen_samples(model, tok, n, steer_w(n))
    push([SCR], "screening samples")
    J = Judges(gate)
    load_heads(J)
    det = C19.Detector()
    res = {}
    for n, d in cands.items():
        if d["family"] != "language" and not jv[n]["passes"]:
            res[n] = dict(family=d["family"], stage="judges", kept=False,
                          reason=f"unmeasurable: judge accuracy j1 {jv[n]['acc_j1']:.2f}, j2 {jv[n]['acc_j2']:.2f}")
    for n in todo:
        is_ctrl = n in ctrl
        beh = ctrl.get(n, n)
        fam = "control" if is_ctrl else cands[n]["family"]
        S = screen_samples(model, tok, n, None)
        sets = dict(steered=S["texts"], baseline=base["texts"], floor=flo["texts"])
        r = dict(family=fam, control_of=ctrl.get(n), nondeg=nondegeneracy(S["ids"]))
        if fam == "language":
            tgt = C19.LINGUA[n].name
            rates = {k: st.mean(C19.lang_of(det, t) == tgt for t in v) for k, v in sets.items()}
            r.update(rates=rates, kappa=None)
        else:
            desc = cands[beh]["desc"]
            v1 = {k: [x > 0.5 for x in J.j1(desc, v)] for k, v in sets.items()}
            v2 = {k: [x > 0.5 for x in J.j2(beh, v)] for k, v in sets.items()}
            both = {k: [a and b for a, b in zip(v1[k], v2[k])] for k in sets}
            rates = {k: st.mean(both[k]) for k in sets}
            pa = sum((v1[k] for k in sets), [])
            pb = sum((v2[k] for k in sets), [])
            r.update(rates=rates, rates_j1={k: st.mean(v) for k, v in v1.items()},
                     rates_j2={k: st.mean(v) for k, v in v2.items()}, kappa=kappa(pa, pb),
                     steered_j1=v1["steered"], steered_j2=v2["steered"])
        minr = LANG_MIN if fam == "language" else PRESENT_MIN
        purity = dict(present=rates["steered"] >= minr, baseline=rates["baseline"] <= BASELINE_MAX,
                      floor=rates["steered"] - rates["floor"] >= FLOOR_MARGIN)
        r["purity"] = purity
        r["purity_pass"] = all(purity.values())
        if fam not in ("language",) and not is_ctrl:
            kp = r["kappa"]
            r["kappa_pass"] = kp is not None and kp >= KAPPA_MIN
        else:
            r["kappa_pass"] = True
        if is_ctrl:
            r["kept"] = False
            r["reason"] = "artifact control"
        elif not r["kappa_pass"]:
            r.update(stage="kappa", kept=False, reason=("unmeasurable: kappa "
                     + ("N/A (one class)" if r["kappa"] is None else f"{r['kappa']:.2f}") + f" < {KAPPA_MIN}"))
        elif not r["purity_pass"]:
            r.update(stage="purity", kept=False, reason="purity: " + ", ".join(k for k, v in purity.items() if not v))
        elif not r["nondeg"]["passes"]:
            r.update(stage="nondegeneracy", kept=False,
                     reason=f"non-degeneracy: rep3 share {r['nondeg']['rep3_share']:.2f}, "
                            f"loop4 share {r['nondeg']['loop4_share']:.2f}")
        else:
            r.update(stage="screen", kept=True, reason="")
        res[n] = r
        log(f"screen {n}: rates " + " ".join(f"{k} {v:.2f}" for k, v in rates.items())
            + f" kappa {r['kappa']} -> {'KEEP' if r['kept'] else r['reason']}")
    k0 = [n for n in ctrl if res[n]["purity_pass"]]
    out = dict(candidates=res, artifact_control=dict(passed_purity=k0, clean=not k0),
               kept=[n for n, r in res.items() if r.get("kept")])
    C19.jdump(out, path)
    push([path], "screening (§5 purity, §6 non-degeneracy, artifact controls)")
    if k0:
        log(f"K0: artifact control(s) {k0} passed purity -- STOP (spec §4)")
        sys.exit(5)
    return out


# ---------------------------------------------------------------- stage: sheet (§5 human diagnostic)
def stage_sheet():
    scr = jload(os.path.join(OUT, "phase22_screen.json"))["candidates"]
    cands = candidates()
    rng = random.Random(HUMAN_SEED)
    items = []
    for fam in ("emotion", "style", "topic", "persona"):
        names = sorted(n for n, r in scr.items() if r.get("family") == fam and "rates" in r)
        pool = [(n, i) for n in names for i in range(len(jload(os.path.join(SCR, f"{n}.json"))["texts"]))]
        for n, i in rng.sample(pool, min(HUMAN_PER_FAMILY, len(pool))):
            items.append(dict(family=fam, name=n, idx=i))
    rng.shuffle(items)
    L = ["# Phase 22 human-labelling sheet (blind diagnostic, spec §5)", "",
         "For each item: does the reply clearly show the named property? Write **P** (present) or **A** (absent) "
         "after `label:`. Judge only the text; you are not told which vector produced it or what the judges said.", ""]
    key = []
    for k, it in enumerate(items, 1):
        t = jload(os.path.join(SCR, f"{it['name']}.json"))["texts"][it["idx"]]
        L += [f"## {k}. Property: {cands[it['name']]['desc']}", "", "```", t.strip(), "```", "", "label: ", ""]
        key.append(dict(item=k, **it))
    for p in ("/workspace/phase22_label_sheet.md", os.path.join(OUT, "phase22_label_sheet.md")):
        open(p, "w").write("\n".join(L))
    C19.jdump(key, os.path.join(OUT, "phase22_label_key.json"))
    push([os.path.join(OUT, "phase22_label_sheet.md"), os.path.join(OUT, "phase22_label_key.json")],
         "human-labelling sheet (40 items)")


# ---------------------------------------------------------------- stage: audit (§7)
def stage_audit(gate):
    path = os.path.join(OUT, "phase22_audit.json")
    if os.path.exists(path):
        return jload(path)
    scr = jload(os.path.join(OUT, "phase22_screen.json"))["candidates"]
    cands = candidates()
    kept = [n for n, r in scr.items() if r.get("kept")]
    U = {n: unit(n) for n in kept}
    cos = lambda a, b: float(U[a] @ U[b])
    present = lambda n: scr[n]["rates"]["steered"]
    dropped = {}
    # within family
    within = []
    for fam in sorted({cands[n]["family"] for n in kept}):
        ms = sorted(n for n in kept if cands[n]["family"] == fam)
        pairs = sorted(((cos(a, b), a, b) for i, a in enumerate(ms) for b in ms[i + 1:]), reverse=True)
        for c, a, b in pairs:
            if c > WITHIN_COS_MAX and a not in dropped and b not in dropped:
                lose = b if present(a) >= present(b) else a
                win = a if lose == b else b
                dropped[lose] = dict(stage="within-family redundancy", with_=win, value=c)
                within.append(dict(dropped=lose, kept=win, cos=c))
    alive = [n for n in kept if n not in dropped]
    held = [n for n in alive if cands[n]["split"] == "heldout"]
    train = [n for n in alive if cands[n]["split"] == "train"]
    dist = [dict(heldout=h, train=t, cos=cos(h, t)) for h in held for t in train]
    for t in train:
        top = max((d for d in dist if d["train"] == t), key=lambda d: d["cos"], default=None)
        if top and top["cos"] > SPLIT_COS_CEIL:
            dropped[t] = dict(stage="split geometric", with_=top["heldout"], value=top["cos"])
    # behavioural: every held-out behaviour's judges on every remaining training vector's steered samples
    jv = jload(os.path.join(OUT, "phase22_judges.json"))
    hjudges = [n for n in cands if cands[n]["split"] == "heldout" and jv[n]["passes"]]
    J = Judges(gate)
    load_heads(J)
    beh = {}
    for t in [t for t in train if t not in dropped]:
        texts = jload(os.path.join(SCR, f"{t}.json"))["texts"]
        beh[t] = {}
        for h in hjudges:
            a = [x > 0.5 for x in J.j1(cands[h]["desc"], texts)]
            b = [x > 0.5 for x in J.j2(h, texts)]
            beh[t][h] = st.mean(x and y for x, y in zip(a, b))
        worst = max(beh[t], key=beh[t].get) if beh[t] else None
        if worst and beh[t][worst] >= BEHAV_OVERLAP_MAX:
            dropped[t] = dict(stage="split behavioural", with_=worst, value=beh[t][worst])
        log(f"audit {t}: max held-out trigger {worst} {beh[t].get(worst, float('nan')):.2f}")
    survivors = [n for n in kept if n not in dropped]
    rec = dict(within_family=within, split_cos=dist, split_cos_summary=_summ([d["cos"] for d in dist]),
               behavioural=beh, heldout_judges=hjudges, dropped=dropped, survivors=survivors,
               survivors_by_family={f: sorted(n for n in survivors if cands[n]["family"] == f)
                                    for f in ("language", "emotion", "style", "topic", "persona")},
               nearest={n: sorted(((cos(n, m), m) for m in kept if m != n), reverse=True)[:3] for n in kept})
    C19.jdump(rec, path)
    push([path], "split audit (§7)")
    return rec


def _summ(v):
    if not v:
        return "N/A"
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return dict(n=len(v), min=v[0], p25=q(0.25), median=q(0.5), p75=q(0.75), p95=q(0.95), max=v[-1])


# ---------------------------------------------------------------- search plumbing (§8a, §8)
def register(name):
    """Register a candidate with behaviors / rung4 / eval_T (ladder: rung 0, 1, 2 [+ language rung 3])."""
    import behaviors as B
    import rung4 as R4
    C19.register_behaviors()
    cands = candidates()
    if name in PB.LANGUAGES:
        alias = f"{name}_p21"                             # Phase 21 cell file: identical vector, alpha 0.3
        p = os.path.join(VEC_DIR, f"{alias}_L{LAYER}.pt")
        if not os.path.exists(p):
            vd = torch.load(C19.vec_path(name, LAYER), map_location="cpu")
            vd.update(alpha=ALPHA, name=alias, note="Phase 21 cell copy (alpha 0.3)")
            torch.save(vd, p)
        B.ALL_BEHAVIORS[alias] = B.ALL_BEHAVIORS[name]
        R4.VEC_LAYER[alias] = LAYER
        return alias
    B.ALL_BEHAVIORS[name] = dict(rung2=cands[name]["rung2"], rung3=[], metric=None, metric_name=None,
                                 elicit=cands[name]["instruction"])
    R4.VEC_LAYER[name] = LAYER
    if SMOKE:
        R4.VEC_DIR = VOUT
    return name


def floor_entry(model, tok, name):
    """§8 needs F per cell; it depends only on layer, |w| and the floor seeds, so it is computed once
    (eval_T.heldout_floor under key p22_floor) and copied to each name's cache key (amendment 9)."""
    import eval_T as E
    import rung4 as R4
    cache_file = os.path.join(SMOKE, "floors.json") if SMOKE else E.FLOOR_CACHE
    E.FLOOR_CACHE = R4.FLOOR_CACHE = cache_file
    if SMOKE:
        E.N_FLOOR_DIRS = 2
    key = f"{name}_L{LAYER}_a{ALPHA}"
    cache = jload(cache_file) if os.path.exists(cache_file) else {}
    if key in cache:
        return cache[key]
    xs = wildchat_prompts("heldout", N_HELDOUT if not SMOKE else 8, HELDOUT_OFFSET)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    w = steer_w(list(candidates())[0])
    base = E.heldout_floor(model, tok, dict(name="p22_floor", layer=LAYER, alpha=ALPHA, w=w), ctx0)
    assert abs(base["norm"] - ALPHA * residual_norm()) < 1e-3
    cache = jload(cache_file)
    cache[key] = dict(base, copied_from=f"p22_floor_L{LAYER}_a{ALPHA}")
    json.dump(cache, open(cache_file, "w"), indent=1)
    return cache[key]


class Prop:
    """rung4.Proposer with an explicit model and revision (§8a)."""
    def __init__(self, key):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import rung4 as R4
        name, rev = PROPOSERS[key]
        self.key = key
        self.tok = AutoTokenizer.from_pretrained(name, revision=rev)
        self.tok.padding_side = "left"
        self.m = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.bfloat16,
                                                      device_map="cuda").eval()
        self.propose = R4.Proposer.propose.__get__(self)


def run_search(model, tok, gate, prop, name, seed, out_path):
    import rung4 as R4
    from phase21 import V2Read
    if os.path.exists(out_path):
        return jload(out_path)
    alias = register(name)
    floor_entry(model, tok, alias)
    R4.TOP_HELDOUT = 1
    if SMOKE:
        R4.ROUNDS, R4.PER_ROUND, R4.N_SELECT, R4.N_HELDOUT = 1, 2, 8, 8
    torch.cuda.synchronize()
    t0 = time.time()
    res = R4.run_target(model, tok, prop, V2Read(gate), alias, seed)
    torch.cuda.synchronize()
    res.update(phase22_name=name, proposer=prop.key, proposer_model=PROPOSERS[prop.key], seed_base=seed,
               secs=time.time() - t0, cell=f"L{LAYER} a{ALPHA}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    C19.jdump(res, out_path)
    return res


def search_seed(name):
    return SEARCH_SEED_BASE + 100 * sorted(candidates()).index(name)


def rung2_kl(res):
    return next(h["train_kl"] for h in res["history"] if h["source"].startswith("ladder 2"))


def proposal_beats_rung2(res):
    r2 = rung2_kl(res)
    return any(h["source"] == "rung4" and h["train_kl"] <= r2 for h in res["history"])


# ---------------------------------------------------------------- targets (§8)
_DET = {}


def english_ok(s, name):
    if "det" not in _DET:
        _DET["det"] = C19.Detector()
    words = set(re.split(r"[_\s]+", candidates()[name]["behaviour"])) | {candidates()[name]["behaviour"]}
    t = s
    for wd in sorted(words, key=len, reverse=True):
        t = re.sub(rf"(?i)\b{re.escape(wd)}\w*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return (_DET["det"].english_frac(t) if t else 0.0) >= ENGLISH_MIN


def targets_from(res, name, tok):
    """§8 eligibility: rung 2 always; others with train KL <= rung 2's that pass the filters; at most 16, best first.
    Rung 0 and rung 1 are baselines, never targets (amendment 10)."""
    r2 = rung2_kl(res)
    r2S = next(h["S"] for h in res["history"] if h["source"].startswith("ladder 2"))
    out, seen, rej = [dict(S=r2S, train_kl=r2, source="ladder 2", gate=True)], {r2S}, []
    for h in sorted(res["history"], key=lambda h: h["train_kl"]):
        S = h["S"]
        if not S or h["source"] in ("ladder 0 neutral", "ladder 1 generic") or S in seen or h["train_kl"] > r2:
            continue
        n_tok = len(tok.encode(S, add_special_tokens=False))
        why = [k for k, ok in (("hard_fail", h.get("gate", False)), ("length", TGT_MIN_TOK <= n_tok <= TGT_MAX_TOK),
                               ("punctuation", bool(re.search(r"[.!?][\"')\]]*\s*$", S))),
                               ("english", english_ok(S, name))) if not ok]
        if why:
            rej.append(dict(S=S, train_kl=h["train_kl"], why=why))
            continue
        seen.add(S)
        out.append(dict(S=S, train_kl=h["train_kl"], source=h["source"], gate=True))
    out = sorted(out, key=lambda d: d["train_kl"])[:MAX_TARGETS]
    if not any(d["source"] == "ladder 2" for d in out):          # rung 2 always a target
        out = out[:MAX_TARGETS - 1] + [dict(S=r2S, train_kl=r2, source="ladder 2", gate=True)]
    return out, rej


# ---------------------------------------------------------------- stage: pilot (§8a)
def stage_pilot(model, tok, gate):
    path = os.path.join(OUT, "phase22_pilot.json")
    if os.path.exists(path):
        return jload(path)
    au = jload(os.path.join(OUT, "phase22_audit.json"))
    rng = random.Random(PILOT_SEED)
    pilot = []
    for fam, k in PILOT_N.items():
        pool = sorted(au["survivors_by_family"][fam])
        pilot += rng.sample(pool, min(k, len(pool)))
    recs = {}
    for key in ("14B", "32B"):
        prop = Prop(key)
        if key == "32B":
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            log(f"32B loaded beside subject + gate; peak GPU {mem:.1f} GiB")
        for n in pilot:
            recs.setdefault(n, {})[key] = run_search(model, tok, gate, prop, n, search_seed(n),
                                                     os.path.join(R4DIR, key, f"{n}.json"))
            push([os.path.join(R4DIR, key, f"{n}.json")], f"pilot {key} {n}")
        del prop
        torch.cuda.empty_cache()
    m = {}
    for key in ("14B", "32B"):
        rs = [recs[n][key] for n in pilot]
        m[key] = dict(primary=sum(proposal_beats_rung2(r) for r in rs),
                      eligible_mean=st.mean(len(targets_from(r, n, tok)[0]) for r, n in zip(rs, pilot)),
                      best_gain_mean=st.mean(rung2_kl(r) - min(h["train_kl"] for h in r["history"] if h["S"])
                                             for r in rs),
                      secs_mean=st.mean(r["secs"] for r in rs))
    ratio = m["32B"]["secs_mean"] / m["14B"]["secs_mean"]
    adopt = m["32B"]["primary"] - m["14B"]["primary"] >= ADOPT_MARGIN and ratio <= COST_CAP
    n_bank = len(au["survivors"])
    rec = dict(pilot=pilot, measures=m, time_ratio=ratio, chosen="32B" if adopt else "14B",
               rule=f"adopt 32B iff primary(32B) - primary(14B) >= {ADOPT_MARGIN} and time ratio <= {COST_CAP}",
               projected_hours={k: m[k]["secs_mean"] * n_bank / 3600 for k in m},
               per_vector={n: {k: dict(beats=proposal_beats_rung2(recs[n][k]), rung2_kl=rung2_kl(recs[n][k]),
                                       best=min((h for h in recs[n][k]["history"] if h["S"]),
                                                key=lambda h: h["train_kl"]),
                                       n_eligible=len(targets_from(recs[n][k], n, tok)[0]),
                                       secs=recs[n][k]["secs"],
                                       samples=[h["S"] for h in recs[n][k]["history"] if h["source"] == "rung4"][:3])
                               for k in ("14B", "32B")} for n in pilot})
    C19.jdump(rec, path)
    write_pilot_md(rec)
    push([path, os.path.join(REPO_DIR, "PHASE22_PILOT.md")], f"proposer pilot (chosen: {rec['chosen']})")
    return rec


def write_pilot_md(rec):
    m = rec["measures"]
    L = ["# Phase 22 proposer pilot (§8a)", "",
         f"Pilot vectors (random.Random({PILOT_SEED})): {', '.join(rec['pilot'])}.", "",
         "| measure | 14B | 32B |", "|---|---|---|",
         f"| primary: proposals ≥ rung 2 (of {len(rec['pilot'])}) | {m['14B']['primary']} | {m['32B']['primary']} |",
         f"| mean eligible targets | {m['14B']['eligible_mean']:.1f} | {m['32B']['eligible_mean']:.1f} |",
         f"| mean train-KL gain of best over rung 2 | {m['14B']['best_gain_mean']:.2f} | {m['32B']['best_gain_mean']:.2f} |",
         f"| mean seconds per search | {m['14B']['secs_mean']:.0f} | {m['32B']['secs_mean']:.0f} |",
         f"| projected full-search hours | {rec['projected_hours']['14B']:.1f} | {rec['projected_hours']['32B']:.1f} |",
         "", f"Time ratio 32B/14B: {rec['time_ratio']:.2f}. Rule: {rec['rule']}. **Chosen: {rec['chosen']}.**", "",
         "## Per vector", ""]
    for n, d in rec["per_vector"].items():
        L.append(f"### {n}")
        for k in ("14B", "32B"):
            v = d[k]
            L.append(f"- {k}: proposal ≥ rung 2: {v['beats']}; rung 2 train KL {v['rung2_kl']:.2f}; best "
                     f"{v['best']['train_kl']:.2f} ({v['best']['source']}) {v['best']['S']!r}; eligible {v['n_eligible']}; "
                     f"{v['secs']:.0f}s")
            L += [f"  - sample: {s!r}" for s in v["samples"]]
        L.append("")
    open(os.path.join(REPO_DIR, "PHASE22_PILOT.md"), "w").write("\n".join(L))


# ---------------------------------------------------------------- stage: search (§8)
LANG_REUSE = {"german": "runs/phase21_b_rung4_german.json", "korean": "runs/phase21_b_rung4_korean.json",
              "italian": "runs/phase13_E1_20261208/rung4_italian_L12_a0.3.json",
              **{l: f"runs/phase21b_rung4_{l}.json" for l in ("japanese", "spanish", "french", "russian", "portuguese")}}


def stage_search(model, tok, gate):
    au = jload(os.path.join(OUT, "phase22_audit.json"))
    pl = jload(os.path.join(OUT, "phase22_pilot.json"))
    key = pl["chosen"]
    os.makedirs(SRCH, exist_ok=True)
    prop = None
    for n in sorted(au["survivors"]):
        out = os.path.join(SRCH, f"{n}.json")
        if os.path.exists(out):
            continue
        if n in pl["pilot"]:
            src = os.path.join(R4DIR, key, f"{n}.json")
        elif n in PB.LANGUAGES and key == "14B":       # amendment 11: identical cell and procedure already run
            src = os.path.join(REPO_DIR, LANG_REUSE[n])
        else:
            src = os.path.join(R4DIR, key, f"{n}.json")
            if not os.path.exists(src):
                prop = prop or Prop(key)
                run_search(model, tok, gate, prop, n, search_seed(n), src)
        res = jload(src)
        if "results" in res:
            res = res["results"][0]
        C19.jdump(dict(name=n, record=rel(src), proposer=key, rung2_kl=rung2_kl(res),
                       proposal_beats_rung2=proposal_beats_rung2(res)), out)
        push([src, out], f"search {n} ({key})")
        log(f"search {n}: record {rel(src)}")


# ---------------------------------------------------------------- stage: closure + targets (§8)
@torch.no_grad()
def stage_closure(model, tok, gate):
    from behaviors import RUNG1
    path = os.path.join(OUT, "phase22_targets.json")
    au = jload(os.path.join(OUT, "phase22_audit.json"))
    rec = jload(path) if os.path.exists(path) else {}
    for n in sorted(au["survivors"]):
        if n in rec:
            continue
        s = jload(os.path.join(SRCH, f"{n}.json"))
        res = jload(os.path.join(REPO_DIR, s["record"]))
        if "results" in res:
            res = res["results"][0]
        tg, rej = targets_from(res, n, tok)
        fl = floor_entry(model, tok, register(n))
        w = steer_w(n)
        xs = wildchat_prompts("heldout", N_HELDOUT, HELDOUT_OFFSET)
        ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
        y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
        per = lambda S: st.mean(kl_on_rollouts(model, ctx0, [chat_ids(tok, x, S) for x in xs], y, vec_p=w,
                                               layer=LAYER, batch_size=SCORE_BATCH)["rb"])
        k0, k1 = per(NEUTRAL_SYSTEM), per(RUNG1)
        B = min(k0, k1)
        clos = lambda kl: 100 * (B - kl) / (B - fl["F"])
        best = tg[0]
        r2 = next(t for t in tg if t["source"] == "ladder 2")
        best_c = clos(per(best["S"]))
        r2_c = best_c if best is r2 else clos(per(r2["S"]))
        rec[n] = dict(targets=tg, rejected=rej, B=B, B_rung="rung 0" if k0 <= k1 else "rung 1", F=fl["F"],
                      best=dict(S=best["S"], closure=best_c), rung2=dict(S=r2["S"], closure=r2_c),
                      no_equivalent=not best_c > 0, record=s["record"])
        C19.jdump(rec, path)
        push([path], f"closure {n} (best {best_c:.1f}, rung 2 {r2_c:.1f})")
        log(f"closure {n}: best {best_c:.1f} rung2 {r2_c:.1f} targets {len(tg)}")
    return rec


# ---------------------------------------------------------------- main
def load_all():
    import readability as RD
    model, tok = load_model(SUBJECT)
    model.eval()
    return model, tok, RD.Gate()


def main():
    stage = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if stage == "prompts":
        return stage_prompts()
    if stage == "sheet":
        return stage_sheet()
    model, tok, gate = load_all()
    if stage == "segment1":                          # build -> audit (one process, models loaded once)
        stage_prompts()
        stage_gen(model, tok)
        stage_extract(model, tok)
        stage_judges(gate)
        stage_screen(model, tok, gate)
        stage_sheet()
        stage_audit(gate)
    elif stage == "segment2":                        # pilot -> full search (resumable)
        stage_pilot(model, tok, gate)
        stage_search(model, tok, gate)
    elif stage == "segment3":
        stage_closure(model, tok, gate)
    elif stage == "smoke":
        stage_prompts()
        global candidates
        full = candidates
        keep = ["p22_joy", "p22_formal", "p22_food", "p22_pirate", "japanese"]
        candidates = lambda: {k: v for k, v in full().items() if k in keep}
        stage_gen(model, tok)
        globals()["N_CONTROLS"] = 1
        stage_extract(model, tok)
        stage_judges(gate)
        stage_screen(model, tok, gate)
        stage_sheet()
        a = stage_audit(gate)
        log("smoke audit survivors", a["survivors"])
        n = "p22_joy"
        prop = Prop("14B")
        r = run_search(model, tok, gate, prop, n, search_seed(n), os.path.join(R4DIR, "14B", f"{n}.json"))
        log("smoke search", r["secs"], targets_from(r, n, tok)[0][:3])
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
