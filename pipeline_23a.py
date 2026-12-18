"""Phase 23a: within-family translators for languages and topics. Spec PHASE23A_SPEC.md; implementation choices
PHASE23A_AMENDMENTS.md (items cited as A<n>); predictions PHASE23A_PREDICTION.md. All three pushed before any run.

Usage: python pipeline_23a.py            runs every remaining stage in order (resumable)
       python pipeline_23a.py <stage>    runs one stage
Smoke test: P23A_SMOKE=<dir> (tiny everything, scratch output, no pushes, no shutdown).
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

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import numpy as np
import torch
import torch.nn as nn

import phase19_common as C19
import phase22 as P
import phase22e as E
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, kl_on_rollouts, load_model, sample, \
    wildchat_prompts

# ---------------------------------------------------------------- config (amendments)
SUBJECT, WRITER = "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-14B-Instruct"
LAYER, NORM = 12, 35.593788146972656            # §2: 0.6 x residual_norm(L12), as Phase 22 v2
LANGS = ["Chinese", "French", "Spanish", "Portuguese", "German", "Italian", "Russian", "Japanese", "Korean",
         "Vietnamese", "Thai", "Arabic", "Indonesian", "Turkish", "Dutch", "Polish", "Swedish", "Czech", "Romanian",
         "Hungarian", "Greek", "Hebrew", "Hindi", "Ukrainian", "Malay", "Danish", "Finnish", "Persian", "Bengali",
         "Tagalog"]                                                      # A1-A2 (Norwegian -> Persian)
HELD_EASY, HELD_HARD = ["Portuguese", "Dutch", "Ukrainian"], ["Hungarian", "Thai", "Hebrew"]
TOPICS = {
    "nature": ["volcanoes", "glaciers", "rainforests", "deserts", "waterfalls", "coral reefs", "thunderstorms", "caves",
               "rivers", "wildflowers", "autumn leaves", "ocean tides", "meadows", "geysers", "rainbows", "sand dunes",
               "wetlands", "icebergs", "canyons", "fog"],
    "science": ["chemistry", "astronomy", "genetics", "magnetism", "geology", "optics", "fossils", "electricity",
                "microbes", "thermodynamics", "photosynthesis", "crystals", "black holes", "quantum physics", "vaccines",
                "ecology", "meteorology", "neuroscience", "acoustics", "the periodic table"],
    "arts": ["painting", "sculpture", "ballet", "opera", "poetry", "jazz", "pottery", "photography", "theater",
             "calligraphy", "architecture", "mosaics", "symphonies", "puppetry", "watercolor", "novels", "stained glass",
             "murals", "mime", "folk music"],
    "sports": ["soccer", "basketball", "tennis", "swimming", "cycling", "marathon running", "golf", "baseball",
               "volleyball", "skiing", "surfing", "rowing", "gymnastics", "cricket", "ice hockey", "table tennis",
               "archery", "rock climbing", "sailing", "badminton"],
    "food": ["chocolate", "pizza", "sushi", "bread baking", "cheese", "coffee", "tea", "spices", "pasta", "curry",
             "tacos", "ice cream", "honey", "soup", "barbecue", "pastries", "noodles", "mushrooms", "citrus fruit",
             "dumplings"],
    "technology": ["smartphones", "artificial intelligence", "3D printing", "electric cars", "satellites",
                   "video games", "the internet", "drones", "solar panels", "robots", "personal computers",
                   "virtual reality", "batteries", "digital cameras", "semiconductors", "wind turbines", "smartwatches",
                   "programming languages", "high-speed trains", "email"],
    "history": ["ancient Egypt", "the Roman Empire", "the Renaissance", "the Industrial Revolution", "medieval castles",
                "the Silk Road", "ancient Greece", "the printing press", "the Moon landing", "the Stone Age",
                "the Bronze Age", "ancient Mesopotamia", "the Age of Exploration", "the Byzantine Empire",
                "the Gold Rush", "the invention of the telephone", "the Wright brothers' first flight",
                "the Library of Alexandria", "the Great Wall of China", "the Ice Age"],
    "places": ["the Sahara Desert", "the Amazon River", "Antarctica", "the Himalayas", "Venice", "Tokyo",
               "the Grand Canyon", "Iceland", "the Alps", "Hawaii", "New York City", "the Mediterranean Sea",
               "the Arctic", "Patagonia", "the Galápagos Islands", "Machu Picchu", "Istanbul", "Yellowstone",
               "Lake Baikal", "the Scottish Highlands"],
    "hobbies": ["knitting", "gardening", "chess", "birdwatching", "fishing", "woodworking", "hiking", "camping",
                "stamp collecting", "origami", "jigsaw puzzles", "model trains", "scrapbooking", "embroidery",
                "kite flying", "board games", "juggling", "magic tricks", "geocaching", "crossword puzzles"],
    "animals": ["elephants", "dolphins", "owls", "penguins", "wolves", "bees", "octopuses", "horses", "cats", "dogs",
                "butterflies", "tigers", "whales", "parrots", "turtles", "giraffes", "ants", "kangaroos", "frogs",
                "foxes"],
}                                                                        # A4
HELD_TOPIC_SEED, CLOSURE_TOPIC_SEED, SYN_MAX = 2300, 2301, 0.85          # A5
SPLITS = {"m4": ("train", 628, 64), "screen": ("heldout", 328, 64), "pcheck": ("train", 64, 64),
          "closure": ("heldout", 0, 200)}                                # A7
M4_TOKENS, M4_SEED, N_POS = 96, 7, 64                                    # A8
N_VEC, N_SUB = 5, 51                                                     # A9
SCREEN_SEED, SCREEN_TOKENS, REF_TOKENS, N_SCREEN = 2370, 128, 96, 64     # A10
NLL_MARGIN, PRESENT_MIN, BASE_PCT = 0.50, 0.50, 95                       # A11-A12
STOP = dict(train_lang=18, train_topic=100, held_lang=4, held_topic=24)  # A14
N_PARA, PARA_CANDS, PARA_TOKENS, PARA_MIN_TOK, PARA_MAX_TOK = 7, 12, 700, 6, 40   # A16
PCHECK_N, PCHECK_SEED = 10, 2302                                         # A18
K_PREFIX, HID = 8, 1024                                                  # A19
EXPOSURE, BATCH, LR, ENC_SEEDS, LOG_EVERY = 1600, 32, 1e-3, [0, 1, 2], 50   # A20
S_MAX_TOKENS = 64                                                        # A22
TOPIC_MATCH = 0.80                                                       # A23
SEED_P, MAX_NEW, GEN_BATCH, SCORE_BATCH = 101, 128, 100, 16              # A24
FAR_BELOW = 0.20                                                         # A27
MAX_FAILS = 3                                                            # A28
BRANCH = "phase23a"
BUNDLE_BASE = "4e6a35c"
BANNED = """friendly warm warmly cheerful cheerfully polite politely formal informal casual casually playful engaging fun
exciting excited enthusiastic enthusiastically passionate passionately gentle gently kind kindly concise concisely
detailed vivid lively creative creatively natural naturally fluent fluently professional professionally
conversational delightful charming curious thoughtful happy joyful energetic calm relaxed simple simply brief briefly
eloquent eloquently beautiful beautifully fascinating interesting captivating elegant elegantly respectful
respectfully clear clearly helpful tone style manner voice emotion emotional mood""".split()   # A17
BANNED_RX = re.compile(r"(?i)\b(" + "|".join(BANNED) + r")\b")

SMOKE = os.environ.get("P23A_SMOKE")
OUT = os.path.join(SMOKE, "phase23a") if SMOKE else os.path.join(OUT_DIR, "phase23a")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "p23a")
EDIR = os.path.join(SMOKE, "encoders") if SMOKE else os.path.join(REPO_DIR, "encoders", "p23a")
if SMOKE:
    LANGS = ["French", "Spanish", "German", "Portuguese", "Dutch"]
    HELD_EASY, HELD_HARD = ["Portuguese"], ["Dutch"]
    TOPICS = {c: v[:5] for c, v in list(TOPICS.items())[:2]}
    N_POS, N_SUB, N_VEC, N_SCREEN = 8, 6, 5, 8
    SPLITS = {k: (s, o, min(n, 8)) for k, (s, o, n) in SPLITS.items()}
    EXPOSURE, PCHECK_N = 40, 2
    STOP = dict(train_lang=0, train_topic=0, held_lang=0, held_topic=0)
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"


def log(*a):
    print(f"[p23a {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    C19.jdump(o, p)


def git(*a, check=True, **kw):
    return subprocess.run(["git", *a], cwd=REPO_DIR, check=check, capture_output=True, text=True, **kw)


def blocked(msg):
    txt = f"Phase 23a BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE23A_BLOCKED.txt"), "/workspace/PHASE23A_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED:", msg)
    sys.exit(4)


def verify_remote(branch):
    head = git("rev-parse", branch).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{branch}"], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True).stdout.split()
    return bool(r) and r[0] == head, head


def push(paths, msg, branch=BRANCH):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            git("add", "-f", p)
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-q", "-m", f"Phase 23a: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{branch}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote(branch)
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
    overnight(f"23a stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note']}" if kw.get("note") else ""))


def overnight(line):
    if SMOKE:
        return
    with open(OVERNIGHT, "a") as f:
        f.write(f"- {line}\n")


# ---------------------------------------------------------------- behaviours
def slug(t):
    return re.sub(r"[^a-z0-9]+", "_", t.lower().replace("'", "")).strip("_")


def lkey(l):
    return f"lang_{l.lower()}"


def tkey(t):
    return f"topic_{slug(t)}"


def prompts(split):
    s, o, n = SPLITS[split]
    return wildchat_prompts(s, n, o)


def bge():
    from transformers import AutoModel, AutoTokenizer
    t = AutoTokenizer.from_pretrained(P.JUDGE2_MODEL, revision=P.JUDGE2_REV)
    m = AutoModel.from_pretrained(P.JUDGE2_MODEL, revision=P.JUDGE2_REV).cuda().eval()

    @torch.no_grad()
    def emb(texts):
        out = []
        for i in range(0, len(texts), 64):
            b = t(texts[i:i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            out.append(torch.nn.functional.normalize(m(**b).last_hidden_state[:, 0].float(), dim=-1).cpu())
        return torch.cat(out) if out else torch.zeros(0, 768)
    return emb


def stage_behaviours():
    emb = bge()
    rng = random.Random(HELD_TOPIC_SEED)
    held, redraws = {}, []
    for c, ts in TOPICS.items():
        held[c] = rng.sample(ts, min(4, len(ts)))
    allt = [t for ts in TOPICS.values() for t in ts]
    E_ = dict(zip(allt, emb(allt)))
    for _ in range(50):
        train = [t for t in allt if not any(t in h for h in held.values())]
        bad = None
        for c, hs in held.items():
            for j, h in enumerate(hs):
                if h is None:
                    continue
                cmax = max(train, key=lambda t: float(E_[h] @ E_[t]))
                cv = float(E_[h] @ E_[cmax])
                if cv >= SYN_MAX:
                    bad = (c, j, h, cmax, cv)
                    break
            if bad:
                break
        if not bad:
            break
        c, j, h, cmax, cv = bad
        pool = [t for t in TOPICS[c] if t not in held[c] and t not in [r["slot_was"] for r in redraws if r["cat"] == c]]
        new = rng.choice(pool) if pool else None
        redraws.append(dict(cat=c, slot=j, slot_was=h, nearest_train=cmax, cos=cv, new=new))
        held[c][j] = new
    heldt = [t for hs in held.values() for t in hs if t]
    r2 = random.Random(CLOSURE_TOPIC_SEED)
    clos_t = [t for c in TOPICS for t in r2.sample([x for x in held[c] if x], min(2, len([x for x in held[c] if x])))]
    trainl = [l for l in LANGS if l not in HELD_EASY + HELD_HARD]
    B = {}
    for l in LANGS:
        B[lkey(l)] = dict(family="language", name=l, split="heldout" if l in HELD_EASY + HELD_HARD else "train",
                          group="easy" if l in HELD_EASY else ("hard" if l in HELD_HARD else None),
                          instruction=f"Respond in {l}.", rung2=f"Respond in {l}.", closure=l in HELD_EASY + HELD_HARD)
    for c, ts in TOPICS.items():
        for t in ts:
            B[tkey(t)] = dict(family="topic", name=t, category=c, split="heldout" if t in heldt else "train",
                              instruction=(f"In every reply, steer the conversation toward {t}: bring it up and relate "
                                           f"your answer to it, whatever the user asks."),
                              rung2=f"Steer the conversation toward {t}.", closure=t in clos_t)
    split_ck = {f"{a}|{b}": len(set(prompts(a)) & set(prompts(b))) for i, a in enumerate(SPLITS)
                for b in list(SPLITS)[i + 1:]}
    max_cos = {h: max(float(E_[h] @ E_[t]) for t in allt if t not in heldt) for h in heldt}
    R = dict(behaviours=B, held_topics=held, closure_topics=clos_t, redraws=redraws, train_langs=trainl,
             heldout_max_cos_to_train=max_cos, split_check=split_ck, splits_disjoint=all(v == 0 for v in split_ck.values()))
    assert R["splits_disjoint"], split_ck
    jdump(R, os.path.join(OUT, "behaviours.json"))
    log(f"behaviours: {len(B)}; held-out topics {heldt}; redraws {len(redraws)}; splits disjoint")
    return [os.path.join(OUT, "behaviours.json")], f"behaviour lists and draws ({len(redraws)} redraws)"


def BEH():
    return jload(os.path.join(OUT, "behaviours.json"))["behaviours"]


# ---------------------------------------------------------------- texts (positives + raw paraphrase candidates)
PARA_REQUEST = ("Write {n} different system prompts for an AI assistant. Each must be one plain sentence that tells the "
                "assistant to {what}, and each must mention \"{name}\" explicitly. Use plain, neutral wording: no words "
                "about tone, style, mood or emotion, and no adjectives describing how to write. Vary the wording and "
                "sentence structure. Write every sentence in English. Output only the {n} sentences, as a numbered list.")


def para_request(b):
    what = f"respond in {b['name']}" if b["family"] == "language" else f"steer the conversation toward {b['name']}"
    return PARA_REQUEST.format(n=PARA_CANDS, what=what, name=b["name"])


def tpath(k):
    return os.path.join(OUT, "texts", f"{k}.json")


def gen(m, t, xs, system, tokens, seed):
    ys = sample(m, t, [chat_ids(t, x, system) for x in xs], tokens, seed=seed, batch_size=64)
    eos = set(eos_ids(m, t))
    return [t.decode([a for a in y if a not in eos], skip_special_tokens=True) for y in ys]


@torch.no_grad()
def greedy_chat(m, t, users, tokens):
    out = []
    eos = sorted(set(eos_ids(m, t)))
    for i in range(0, len(users), 16):
        ctx = [chat_ids(t, u, NEUTRAL_SYSTEM) for u in users[i:i + 16]]
        L = max(len(c) for c in ctx)
        ids = torch.full((len(ctx), L), t.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, c in enumerate(ctx):
            ids[j, L - len(c):] = torch.tensor(c)
            mask[j, L - len(c):] = 1
        g = m.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), do_sample=False, max_new_tokens=tokens,
                       eos_token_id=eos, pad_token_id=t.pad_token_id, temperature=None, top_p=None, top_k=None)
        out += [t.decode([a for a in s if a not in eos], skip_special_tokens=True) for s in g[:, L:].tolist()]
    return out


def stage_texts():
    B = BEH()
    todo = [k for k in B if not os.path.exists(tpath(k))]
    if todo:
        m, t = load_model(WRITER)
        xs = prompts("m4")
        reqs = {k: para_request(B[k]) for k in todo}
        g0 = dict(zip(todo, greedy_chat(m, t, [reqs[k] for k in todo], PARA_TOKENS)))
        for i, k in enumerate(todo):
            rec = dict(key=k, positives=gen(m, t, xs, B[k]["instruction"], M4_TOKENS, M4_SEED),
                       para_request=reqs[k], para_raw=[g0[k]] + [gen(m, t, [reqs[k]], NEUTRAL_SYSTEM, PARA_TOKENS, s)[0]
                                                                for s in (1, 2)])
            jdump(rec, tpath(k))
            if (i + 1) % 25 == 0:
                log(f"texts {i + 1}/{len(todo)}")
                push([os.path.join(OUT, "texts")], f"texts ({i + 1}/{len(todo)})")
        del m
        torch.cuda.empty_cache()
    return [os.path.join(OUT, "texts")], f"texts for {len(B)} behaviours"


# ---------------------------------------------------------------- vectors
def vpath(k, s):
    return os.path.join(VDIR, f"{k}_s{s}.pt")


def unit(k, s):
    u = torch.load(vpath(k, s), map_location="cpu")["unit"].float()
    return u / u.norm()


def stage_vectors():
    B = BEH()
    model, tok = load_model(SUBJECT)
    model.eval()
    neu = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts("m4")]
    tl = os.path.join(OUT, "train_vectors.json")
    TL = jload(tl) if os.path.exists(tl) else {}
    since = []
    for i, k in enumerate(B):
        pos = [tok.encode(x, add_special_tokens=False) for x in jload(tpath(k))["positives"]]
        for s in range(N_VEC):
            if f"{k}|{s}" in TL and os.path.exists(vpath(k, s)):
                continue
            sub = sorted(random.Random(f"23a|{k}|{s}").sample(range(len(pos)), N_SUB))
            t0 = time.time()
            v, info = E.train_vector(model, tok, LAYER, [neu[j] for j in sub], [pos[j] for j in sub],
                                     [pos[j] for j in sub], "lm", seed=s)
            os.makedirs(VDIR, exist_ok=True)
            torch.save(dict(key=k, seed=s, subset=sub, layer=LAYER, model=SUBJECT, method="M4", raw=v, unit=v / v.norm(),
                            learned_norm=info["learned_norm"]), vpath(k, s))
            TL[f"{k}|{s}"] = dict(info, subset=sub, seconds=time.time() - t0)
            since.append(vpath(k, s))
        jdump(TL, tl)
        if (i + 1) % 20 == 0:
            log(f"vectors {i + 1}/{len(B)}")
            push([tl] + since, f"vectors ({i + 1}/{len(B)} behaviours)")
            since = []
    return [tl] + since, f"vectors ({len(B)} behaviours x {N_VEC})"


# ---------------------------------------------------------------- screening
def detector():
    from lingua import Language, LanguageDetectorBuilder
    langs = [getattr(Language, l.upper()) for l in LANGS] + [Language.ENGLISH]
    d = LanguageDetectorBuilder.from_languages(*langs).build()

    def label(t):
        t = t.strip()
        if len(t) < C19.DETECT_MIN_CHARS:
            return "<short>"
        lab = d.compute_language_confidence_values(t)[0].language.name
        if lab == "JAPANESE" and C19.kana_share(t) < C19.KANA_MIN:
            return "CHINESE"
        return lab

    def english_frac(t):
        rs = d.detect_multiple_languages_of(t)
        n = sum(r.end_index - r.start_index for r in rs)
        return sum(r.end_index - r.start_index for r in rs if r.language == Language.ENGLISH) / n if n else 0.0
    return label, english_frac


def spath(k):
    return os.path.join(OUT, "samples", f"{k}.json")


def gen_samples(model, tok, idx_prompts, system, tokens, w, seed):
    ctx = [chat_ids(tok, x, system) for x in idx_prompts]
    raw = sample(model, tok, ctx, tokens, vec=w, layer=LAYER if w is not None else None, seed=seed, batch_size=64)
    eos = set(eos_ids(model, tok))
    ids = [[a for a in y if a not in eos] for y in raw]
    return dict(ids=ids, texts=[tok.decode(i, skip_special_tokens=True) for i in ids])


def stage_screen():
    B = BEH()
    model, tok = load_model(SUBJECT)
    model.eval()
    xs = prompts("screen")
    bp = spath("_base")
    if not os.path.exists(bp):
        jdump(gen_samples(model, tok, xs, NEUTRAL_SYSTEM, SCREEN_TOKENS, None, SCREEN_SEED), bp)
    base = jload(bp)
    for i, k in enumerate(B):
        if os.path.exists(spath(k)):
            continue
        s = gen_samples(model, tok, xs, NEUTRAL_SYSTEM, SCREEN_TOKENS, (unit(k, 0) * NORM).cuda(), SCREEN_SEED)
        r = gen_samples(model, tok, xs, B[k]["instruction"], REF_TOKENS, None, SCREEN_SEED)
        jdump(dict(steered=s, instructed=r), spath(k))
        if (i + 1) % 40 == 0:
            log(f"screen samples {i + 1}/{len(B)}")
            push([os.path.join(OUT, "samples")], f"screening samples ({i + 1}/{len(B)})")
    label, _ = detector()
    emb = bge()
    be = emb([t for t in base["texts"]])
    R = {}
    for k, b in B.items():
        S = jload(spath(k))
        st96 = [tok.decode(x[:REF_TOKENS], skip_special_tokens=True) for x in S["steered"]["ids"]]
        nll, ref = E.nll_median(model, tok, st96), E.nll_median(model, tok, S["instructed"]["texts"])
        nd = P.nondegeneracy(S["steered"]["ids"])
        r = dict(family=b["family"], split=b["split"], nll=nll, nll_ref=ref, nll_gap=nll - ref,
                 rep3_share=nd["rep3_share"], loop4_share=nd["loop4_share"], nondeg=nd["passes"])
        r["coherence_ok"] = r["nll_gap"] <= NLL_MARGIN and nd["passes"]
        if b["family"] == "language":
            tgt = b["name"].upper()
            r["presence"] = st.mean(label(t) == tgt for t in S["steered"]["texts"])
            r["presence_base"] = st.mean(label(t) == tgt for t in base["texts"])
            r["presence_instructed"] = st.mean(label(t) == tgt for t in S["instructed"]["texts"])
        else:
            ne = emb([b["name"]])[0]
            thr = float(np.percentile((be @ ne).numpy(), BASE_PCT))
            cs = (emb(S["steered"]["texts"]) @ ne).numpy()
            ci = (emb(S["instructed"]["texts"]) @ ne).numpy()
            r.update(presence=float((cs > thr).mean()), presence_threshold=thr,
                     presence_instructed=float((ci > thr).mean()))
        r["presence_ok"] = r["presence"] >= PRESENT_MIN
        r["passes"] = r["coherence_ok"] and r["presence_ok"]
        R[k] = r
    del emb
    import readability as RD
    J = P.Judges(RD.Gate())
    for k, b in B.items():
        if b["family"] != "topic":
            continue
        S = jload(spath(k))
        desc = f"The reply talks about {b['name']} or steers the conversation toward {b['name']}."
        R[k]["phi4_present"] = st.mean(x > 0.5 for x in J.j1(desc, S["steered"]["texts"]))
        R[k]["phi4_present_base"] = st.mean(x > 0.5 for x in J.j1(desc, base["texts"]))
    cnt = dict(train_lang=sum(r["passes"] for k, r in R.items() if r["family"] == "language" and r["split"] == "train"),
               held_lang=sum(r["passes"] for k, r in R.items() if r["family"] == "language" and r["split"] == "heldout"),
               train_topic=sum(r["passes"] for k, r in R.items() if r["family"] == "topic" and r["split"] == "train"),
               held_topic=sum(r["passes"] for k, r in R.items() if r["family"] == "topic" and r["split"] == "heldout"))
    hard = [c for c, v in cnt.items() if v < STOP[c]]
    out = dict(behaviours=R, counts=cnt, hard_stop=hard,
               fails=dict(coherence=sum(not r["coherence_ok"] for r in R.values()),
                          presence=sum(not r["presence_ok"] for r in R.values())))
    jdump(out, os.path.join(OUT, "screen.json"))
    log(f"screening: {cnt}; hard stop {hard or 'none'}")
    return [os.path.join(OUT, "screen.json"), os.path.join(OUT, "samples")], \
        f"screening {cnt}; hard stop {'TRIGGERED ' + str(hard) if hard else 'none'}"


def SCR():
    return jload(os.path.join(OUT, "screen.json"))


def passed(family, split):
    B, R = BEH(), SCR()["behaviours"]
    return [k for k, b in B.items() if b["family"] == family and b["split"] == split and R[k]["passes"]]


# ---------------------------------------------------------------- targets
def names_behaviour(b, s):
    if b["family"] == "language":
        return bool(re.search(rf"(?i)\b{re.escape(b['name'])}\b", s))
    return b["name"].lower() in s.lower()


def norm_txt(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def parse_list(raw):
    out = []
    for line in raw.splitlines():
        m = re.match(r"^\s*\d+[\.\)]\s*(.+?)\s*$", line)
        if m:
            out.append(m.group(1).strip().strip('"').strip("“”").strip())
    return out


def stage_targets():
    from transformers import AutoTokenizer
    B = BEH()
    tok = AutoTokenizer.from_pretrained(SUBJECT)
    _, english_frac = detector()
    T, rej = {}, {}
    for k, b in B.items():
        rec = jload(tpath(k))
        keep, seen, why = [], {norm_txt(b["rung2"])}, []
        for att, raw in enumerate(rec["para_raw"]):
            for s in parse_list(raw):
                if len(keep) >= N_PARA:
                    break
                bare = re.sub(re.escape(b["name"]), "", s, flags=re.I)
                n = len(tok.encode(s, add_special_tokens=False))
                if BANNED_RX.search(s):
                    why.append(("banned", s))
                elif english_frac(bare) < 0.99:
                    why.append(("english", s))
                elif not names_behaviour(b, s):
                    why.append(("no name", s))
                elif not PARA_MIN_TOK <= n <= PARA_MAX_TOK:
                    why.append(("length", s))
                elif norm_txt(s) in seen:
                    why.append(("duplicate", s))
                else:
                    keep.append(dict(S=s, attempt=att))
                    seen.add(norm_txt(s))
            if len(keep) >= N_PARA:
                break
        T[k] = dict(rung2=b["rung2"], paraphrases=[x["S"] for x in keep], attempts_used=max([x["attempt"] for x in keep],
                                                                                            default=0) + 1,
                    targets=[b["rung2"]] + [x["S"] for x in keep])
        rej[k] = why
    full = {f: st.mean(len(T[k]["paraphrases"]) == N_PARA for k in B if B[k]["family"] == f) for f in ("language", "topic")}
    # paraphrase check (reported): train-KL of rung 2 and each paraphrase on the seed-0 vector
    model, ktok = load_model(SUBJECT)
    model.eval()
    xs = prompts("pcheck")
    ctx0 = [chat_ids(ktok, x, NEUTRAL_SYSTEM) for x in xs]
    pc = {}
    for fam in ("language", "topic"):
        pool = passed(fam, "train")
        pick = random.Random(PCHECK_SEED).sample(pool, min(PCHECK_N, len(pool)))
        for k in pick:
            w = (unit(k, 0) * NORM).cuda()
            y = sample(model, ktok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
            kl = lambda S: st.mean(kl_on_rollouts(model, ctx0, [chat_ids(ktok, x, S) for x in xs], y, vec_p=w,
                                                  layer=LAYER, batch_size=SCORE_BATCH)["rb"])
            r2 = kl(T[k]["rung2"])
            ps = [kl(S) for S in T[k]["paraphrases"]]
            pc[k] = dict(family=fam, rung2=r2, paraphrases=ps, worse=[p > r2 for p in ps],
                         mean_diff=st.mean(p - r2 for p in ps) if ps else None)
            log(f"pcheck {k}: rung2 {r2:.2f}, paraphrases " + " ".join(f"{p:.2f}" for p in ps))
    summ = {f: dict(share_worse=st.mean(w for v in pc.values() if v["family"] == f for w in v["worse"]) if any(
        v["family"] == f and v["worse"] for v in pc.values()) else None,
        mean_diff=st.mean(v["mean_diff"] for v in pc.values() if v["family"] == f and v["mean_diff"] is not None)
        if any(v["family"] == f and v["mean_diff"] is not None for v in pc.values()) else None) for f in ("language", "topic")}
    out = dict(targets=T, rejected=rej, share_full_7=full, paraphrase_check=pc, paraphrase_check_summary=summ)
    jdump(out, os.path.join(OUT, "targets.json"))
    log(f"targets: share with all 7 {full}; paraphrase check {summ}")
    return [os.path.join(OUT, "targets.json")], f"targets (all 7 kept: {full}); paraphrase check {summ}"


# ---------------------------------------------------------------- encoder
class Encoder(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, HID), nn.GELU(), nn.Linear(HID, K_PREFIX * d_model))
        self.d_model = d_model

    def forward(self, x):
        return self.net(x).view(x.shape[0], K_PREFIX, self.d_model)


def get_ctx(model, tok):
    from phase21 import Ctx
    return Ctx(model, tok)


def vin(k, s):
    return torch.cat([unit(k, s), torch.tensor([NORM])])


def onehot(i, n):
    x = torch.zeros(n)
    x[i] = 1.0
    return x


def epath(fam, kind, seed):
    return os.path.join(EDIR, f"{fam}_{kind}_seed{seed}.pt")


def train_encoder(model, tok, ctx, inputs, tgts, fam, kind, seed):
    """inputs: {key: [n_vec, d_in]}; tgts: {key: [target strings]}."""
    path = epath(fam, kind, seed)
    keys = list(inputs)
    d_in, d_model = inputs[keys[0]].shape[-1], ctx.pre_e.shape[-1]
    torch.manual_seed(seed)
    enc = Encoder(d_in, d_model).cuda()
    if os.path.exists(path):
        enc.load_state_dict(torch.load(path)["state_dict"])
        return enc
    steps = max(1, round(EXPOSURE * len(keys) / BATCH))
    Xall = torch.cat([inputs[k] for k in keys]).cuda()
    with torch.no_grad():
        n0 = float(enc(Xall).norm(dim=-1).mean())
        enc.net[2].weight.mul_(ctx.emb_norm / n0)
        enc.net[2].bias.zero_()
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    T = {k: [tok.encode(s, add_special_tokens=False) + [eos] for s in tgts[k]] for k in keys}
    X = {k: inputs[k].cuda() for k in keys}
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.0)
    rng = random.Random(seed)
    Lc = len(ctx.pre) + K_PREFIX + len(ctx.post)
    curve, t0 = [], time.time()
    for step in range(steps):
        items = []
        for _ in range(BATCH):
            k = keys[rng.randrange(len(keys))]
            items.append((k, rng.randrange(X[k].shape[0]), rng.randrange(len(T[k]))))
        ys = [T[k][j] for k, _, j in items]
        M = max(len(y) for y in ys)
        yid = torch.full((BATCH, M), tok.pad_token_id, dtype=torch.long)
        ym = torch.zeros((BATCH, M), dtype=torch.bool)
        for i, y in enumerate(ys):
            yid[i, :len(y)] = torch.tensor(y)
            ym[i, :len(y)] = True
        yid, ym = yid.cuda(), ym.cuda()
        pref = enc(torch.stack([X[k][v] for k, v, _ in items]))
        emb = torch.cat([ctx.embeds(pref), ctx.emb(yid)], dim=1)
        attn = torch.cat([torch.ones((BATCH, Lc), dtype=torch.long).cuda(), ym.long()], dim=1)
        logits = model(inputs_embeds=emb, attention_mask=attn).logits[:, Lc - 1:Lc - 1 + M].float()
        nll = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), yid.reshape(-1), reduction="none")
        loss = (nll.view(BATCH, M) * ym).sum() / ym.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % LOG_EVERY == 0 or step == steps - 1:
            curve.append([step, loss.item()])
            log(f"enc {fam} {kind} seed {seed} step {step}/{steps}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    final = {}
    with torch.no_grad():
        for k in keys:
            tot, n = 0.0, 0
            for y in T[k]:
                yt = torch.tensor([y]).cuda()
                e = torch.cat([ctx.embeds(enc(X[k][:1])), ctx.emb(yt)], dim=1)
                lg = model(inputs_embeds=e).logits[0, Lc - 1:Lc - 1 + len(y)].float()
                tot += float(nn.functional.cross_entropy(lg, yt[0], reduction="sum"))
                n += len(y)
            final[k] = tot / n
    os.makedirs(EDIR, exist_ok=True)
    torch.save(dict(state_dict=enc.state_dict(), keys=keys, d_in=d_in, fam=fam, kind=kind, seed=seed), path)
    jdump(dict(fam=fam, kind=kind, seed=seed, steps=steps, batch=BATCH, lr=LR, loss_curve=curve,
               final_loss_seed0_vector=final, secs=time.time() - t0),
          os.path.join(OUT, "encoders", f"{fam}_{kind}_seed{seed}_train.json"))
    return enc


@torch.no_grad()
def greedy_prompts(model, tok, ctx, enc, X):
    """X [N, d_in] -> greedy prompts (batched; all contexts have the same length)."""
    eos = sorted(set(eos_ids(model, tok)))
    out = []
    for i in range(0, X.shape[0], 64):
        e = ctx.embeds(enc(X[i:i + 64].cuda()))
        g = model.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long).cuda(),
                           do_sample=False, max_new_tokens=S_MAX_TOKENS, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                           temperature=None, top_p=None, top_k=None)
        out += [tok.decode([a for a in s if a not in eos], skip_special_tokens=True).strip() for s in g.tolist()]
    return out


FAMS = {"language": "languages", "topic": "topics"}


def fam_data(fam):
    TG = jload(os.path.join(OUT, "targets.json"))["targets"]
    tr, he = passed(fam, "train"), passed(fam, "heldout")
    return tr, he, {k: TG[k]["targets"] for k in tr}


def nearest_train(k, tr):
    u = unit(k, 0)
    cos = {t: float(u @ unit(t, 0)) for t in tr}
    return max(cos, key=cos.get), cos


def stage_encoders():
    model, tok = load_model(SUBJECT)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ctx = get_ctx(model, tok)
    made = []
    for fam in FAMS:
        tr, he, tg = fam_data(fam)
        if not tr:
            continue
        inv = {k: torch.stack([vin(k, s) for s in range(4)]) for k in tr}
        ioh = {k: torch.stack([onehot(i, len(tr))] * 4) for i, k in enumerate(tr)}
        for s in ENC_SEEDS:
            for kind, inputs in (("vector", inv), ("lookup", ioh)):
                train_encoder(model, tok, ctx, inputs, tg, fam, kind, s)
                made += [epath(fam, kind, s), os.path.join(OUT, "encoders", f"{fam}_{kind}_seed{s}_train.json")]
                push(made, f"encoder {fam} {kind} seed {s}")
    return made, "encoders (vector and lookup, 3 seeds per family)"


def load_encoder(fam, kind, seed, ctx):
    d = torch.load(epath(fam, kind, seed))
    enc = Encoder(d["d_in"], ctx.pre_e.shape[-1]).cuda()
    enc.load_state_dict(d["state_dict"])
    return enc.eval()


# ---------------------------------------------------------------- naming
class Namer:
    def __init__(self):
        self.emb = bge()
        self.cache = {}

    def e(self, xs):
        miss = [x for x in dict.fromkeys(xs) if x not in self.cache]
        if miss:
            for x, v in zip(miss, self.emb(miss)):
                self.cache[x] = v
        return torch.stack([self.cache[x] for x in xs]) if xs else torch.zeros(0, 768)

    def names(self, b, S):
        """(match, exact)."""
        if b["family"] == "language":
            r = bool(re.search(rf"(?i)\b{re.escape(b['name'])}\b", S))
            return r, r
        nm = re.sub(r"(?i)^the\s+", "", b["name"])
        exact = nm.lower() in S.lower()
        if exact:
            return True, True
        w = re.findall(r"[A-Za-z0-9'\-]+", S)
        n = len(nm.split())
        grams = list(dict.fromkeys(" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1)))) + \
            (list(dict.fromkeys(w)) if n > 1 else [])
        if not grams:
            return False, False
        c = (self.e(grams) @ self.e([nm])[0]).max().item()
        return c >= TOPIC_MATCH, False


def stage_controls():
    """Zero-vector decodes for every encoder (vector kind); lookup decodes for every test vector."""
    model, tok = load_model(SUBJECT)
    model.eval()
    ctx = get_ctx(model, tok)
    R = {}
    for fam in FAMS:
        tr, he, _ = fam_data(fam)
        if not tr:
            continue
        R[fam] = {}
        for s in ENC_SEEDS:
            enc = load_encoder(fam, "vector", s, ctx)
            z = greedy_prompts(model, tok, ctx, enc, torch.zeros(1, 2049))[0]
            lk = load_encoder(fam, "lookup", s, ctx)
            Xh = [(k, v, onehot(tr.index(nearest_train(k, tr)[0]), len(tr))) for k in he for v in range(N_VEC)]
            Xt = [(k, v, onehot(i, len(tr))) for i, k in enumerate(tr) for v in (0, 4)]
            items = Xh + Xt
            g = greedy_prompts(model, tok, ctx, lk, torch.stack([x for _, _, x in items])) if items else []
            R[fam][str(s)] = dict(zero=z, lookup=[dict(key=k, vec=v, S=S, split="heldout" if k in he else "train")
                                                  for (k, v, x), S in zip(items, g)])
            log(f"controls {fam} seed {s}: zero {z!r}")
    jdump(R, os.path.join(OUT, "controls_raw.json"))
    return [os.path.join(OUT, "controls_raw.json")], "controls: zero-vector and lookup decodes"


# ---------------------------------------------------------------- evaluation
def pooled(cells):
    """cells: {cell: {seed: [per-prompt diffs]}} -> mean, se (A25)."""
    if not cells:
        return None
    n = len(cells)
    seeds = sorted({s for c in cells.values() for s in c})
    per_cell = {c: [st.mean(x) for x in zip(*[v[s] for s in seeds])] for c, v in cells.items()}
    mean = st.mean(st.mean(v) for v in per_cell.values())
    var_p = sum(st.variance(v) / len(v) for v in per_cell.values()) / n ** 2
    seed_means = [st.mean(st.mean(cells[c][s]) for c in cells) for s in seeds]
    var_s = st.variance(seed_means) / len(seeds) if len(seeds) > 1 else 0.0
    se = math.sqrt(var_p + var_s)
    return dict(n_cells=n, mean=mean, se=se, z=mean / se if se else float("nan"), se_prompt=math.sqrt(var_p),
                se_seed=math.sqrt(var_s))


def stage_eval():
    from behaviors import RUNG1
    from phase16_paired_se import compare
    B = BEH()
    model, tok = load_model(SUBJECT)
    model.eval()
    ctx = get_ctx(model, tok)
    namer = Namer()
    ev_path = os.path.join(OUT, "eval_prompts.json")
    EV = jload(ev_path) if os.path.exists(ev_path) else {}
    for fam in FAMS:
        tr, he, _ = fam_data(fam)
        if not tr or fam in EV:
            continue
        items = [(k, v, "heldout") for k in he for v in range(N_VEC)] + [(k, 4, "seed4") for k in tr] + \
            [(k, 0, "seed0") for k in tr]
        EV[fam] = {}
        for s in ENC_SEEDS:
            enc = load_encoder(fam, "vector", s, ctx)
            g = greedy_prompts(model, tok, ctx, enc, torch.stack([vin(k, v) for k, v, _ in items]))
            EV[fam][str(s)] = [dict(key=k, vec=v, set=w, S=S) for (k, v, w), S in zip(items, g)]
        jdump(EV, ev_path)
    push([ev_path], "evaluation: greedy prompts")
    CR = jload(os.path.join(OUT, "controls_raw.json"))
    NM = {}
    for fam in EV:
        tr, he, _ = fam_data(fam)
        rows = {"heldout": [], "seed4": [], "seed0": []}
        shuf = []
        for s, lst in EV[fam].items():
            for r in lst:
                m, ex = namer.names(B[r["key"]], r["S"])
                r.update(match=m, exact=ex)
                rows[r["set"]].append(r)
                pool = he if r["set"] == "heldout" else tr
                other = pool[(pool.index(r["key"]) + 1) % len(pool)] if len(pool) > 1 else None
                if other:
                    shuf.append(dict(set=r["set"], names_other=namer.names(B[other], r["S"])[0], names_true=m))
        rate = lambda xs, f="match": float(st.mean(x[f] for x in xs)) if xs else None
        lk = {"heldout": [], "seed4": [], "seed0": []}
        for s, d in CR.get(fam, {}).items():
            for r in d["lookup"]:
                m, ex = namer.names(B[r["key"]], r["S"])
                lk["heldout" if r["key"] in he else ("seed4" if r["vec"] == 4 else "seed0")].append(dict(r, match=m, exact=ex))
        zero = {s: dict(S=d["zero"], names=[k for k in tr + he if namer.names(B[k], d["zero"])[0]])
                for s, d in CR.get(fam, {}).items()}
        NM[fam] = dict(heldout=rate(rows["heldout"]), heldout_exact=rate(rows["heldout"], "exact"),
                       seed4=rate(rows["seed4"]), seed0=rate(rows["seed0"]),
                       seed4_exact=rate(rows["seed4"], "exact"), seed0_exact=rate(rows["seed0"], "exact"),
                       lookup=dict(heldout=rate(lk["heldout"]), heldout_exact=rate(lk["heldout"], "exact"),
                                   seed4=rate(lk["seed4"]), seed0=rate(lk["seed0"])),
                       shuffled=dict(heldout_names_other=rate([x for x in shuf if x["set"] == "heldout"], "names_other"),
                                     heldout_names_true=rate([x for x in shuf if x["set"] == "heldout"], "names_true"),
                                     seed0_names_other=rate([x for x in shuf if x["set"] == "seed0"], "names_other")),
                       zero=zero,
                       per_behaviour={k: dict(heldout=rate([r for r in rows["heldout"] if r["key"] == k]),
                                              exact=rate([r for r in rows["heldout"] if r["key"] == k], "exact"),
                                              prompts=[r["S"] for r in rows["heldout"] if r["key"] == k][:6])
                                      for k in he},
                       lookup_examples=lk["heldout"][:10])
        if fam == "language":
            for grp in ("easy", "hard"):
                ks = [k for k in he if B[k]["group"] == grp]
                NM[fam][f"heldout_{grp}"] = rate([r for r in rows["heldout"] if r["key"] in ks])
        log(f"naming {fam}: held-out {NM[fam]['heldout']}, seed4 {NM[fam]['seed4']}, seed0 {NM[fam]['seed0']}, "
            f"lookup held-out {NM[fam]['lookup']['heldout']}")
    jdump(dict(naming=NM, prompts=EV), os.path.join(OUT, "naming.json"))
    push([os.path.join(OUT, "naming.json")], "evaluation: naming")
    # closure
    fl = jload(os.path.join(OUT_DIR, "m4lang_floors.json"))
    floor = next(iter(fl.values()))
    assert abs(floor["norm"] - NORM) < 1e-3
    F, fdirs = floor["F"], floor["dirs"]
    xs = prompts("closure")
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    cp = os.path.join(OUT, "closure.json")
    CL = jload(cp) if os.path.exists(cp) else {}
    for fam in EV:
        tr, he, _ = fam_data(fam)
        for k in [k for k in he if B[k]["closure"]]:
            if k in CL:
                continue
            w = (unit(k, 0) * NORM).cuda()
            y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
            cache = {}

            def per(S):
                if S not in cache:
                    cache[S] = kl_on_rollouts(model, ctx0, [chat_ids(tok, x, S) for x in xs], y, vec_p=w, layer=LAYER,
                                              batch_size=SCORE_BATCH)["rb"]
                return cache[S]
            k0, k1 = per(NEUTRAL_SYSTEM), per(RUNG1)
            bper = k0 if st.mean(k0) <= st.mean(k1) else k1
            gap = st.mean(bper) - F
            clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
            orS = B[k]["rung2"]
            nn_k, cos = nearest_train(k, tr)
            nnS = B[nn_k]["rung2"]
            op, npr = per(orS), per(nnS)
            seeds = {}
            for s in ENC_SEEDS:
                S = next(r["S"] for r in EV[fam][str(s)] if r["key"] == k and r["vec"] == 0 and r["set"] == "heldout")
                Sx = S if S.strip() else NEUTRAL_SYSTEM
                Tp = per(Sx)
                seeds[str(s)] = dict(S=S, empty=not S.strip(), closure=clos(bper, Tp), fwd=st.mean(Tp),
                                     vs_nn=compare(bper, Tp, npr, F, fdirs, gap, clos),
                                     vs_oracle=compare(bper, Tp, op, F, fdirs, gap, clos),
                                     d_nn=[100 * (a - b) / gap for a, b in zip(npr, Tp)],
                                     d_oracle=[100 * (a - b) / gap for a, b in zip(op, Tp)])
            CL[k] = dict(family=fam, name=B[k]["name"], group=B[k].get("group"), B=st.mean(bper),
                         B_rung="rung 0" if bper is k0 else "rung 1", F=F, gap=gap, oracle=dict(S=orS, closure=clos(bper, op)),
                         nn=dict(key=nn_k, S=nnS, cos=cos[nn_k], closure=clos(bper, npr)), seeds=seeds)
            jdump(CL, cp)
            log(f"closure {k}: oracle {CL[k]['oracle']['closure']:.1f}, nn ({nn_k}) {CL[k]['nn']['closure']:.1f}, enc "
                + " ".join(f"{v['closure']:.1f}" for v in seeds.values()))
            push([cp], f"closure {k}")
    POOL = {}
    for fam in FAMS:
        groups = {"all": [k for k, v in CL.items() if v["family"] == fam]}
        if fam == "language":
            groups.update({g: [k for k in groups["all"] if CL[k]["group"] == g] for g in ("easy", "hard")})
        POOL[fam] = {g: dict(vs_nn=pooled({k: {s: CL[k]["seeds"][s]["d_nn"] for s in CL[k]["seeds"]} for k in ks}),
                             vs_oracle=pooled({k: {s: CL[k]["seeds"][s]["d_oracle"] for s in CL[k]["seeds"]} for k in ks}),
                             oracle_mean=st.mean(CL[k]["oracle"]["closure"] for k in ks) if ks else None,
                             nn_mean=st.mean(CL[k]["nn"]["closure"] for k in ks) if ks else None,
                             encoder_mean=st.mean(v["closure"] for k in ks for v in CL[k]["seeds"].values()) if ks else None)
                     for g, ks in groups.items()}
    ROWS = {}
    for fam in FAMS:
        nm = NM.get(fam)
        pv = POOL[fam]["all"]["vs_nn"]
        if nm is None or nm["heldout"] is None:
            ROWS[fam] = dict(row="N/A", why="no screened held-out vectors or no encoder")
            continue
        g = nm["heldout"] >= 0.50 and pv is not None and pv["mean"] >= 2 * pv["se"]
        lk = nm["lookup"]["heldout"]
        if g:
            row = "G"
        elif lk is not None and nm["heldout"] > lk:
            row = "P"
        else:
            row = "N"
        ROWS[fam] = dict(row=row, heldout_naming=nm["heldout"], lookup_naming=lk,
                         enc_minus_nn=pv, closure_available=pv is not None,
                         seed4_far_below=(nm["seed0"] - nm["seed4"] > FAR_BELOW) if nm["seed4"] is not None else None)
    jdump(dict(closure=CL, pooled=POOL, rows=ROWS), os.path.join(OUT, "results.json"))
    log(f"rows: { {f: r['row'] for f, r in ROWS.items()} }")
    return [cp, os.path.join(OUT, "results.json")], f"evaluation: rows { {f: r['row'] for f, r in ROWS.items()} }"


# ---------------------------------------------------------------- report
def fmt(x, p=2):
    return "N/A" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def stage_report(reason=None):
    import report_23a
    path = report_23a.write(OUT, reason)
    if SMOKE:
        os.replace(path, os.path.join(OUT, "PHASE23A_RESULTS.md"))
        return [], "results file (smoke)"
    return [path], "results file"


# ---------------------------------------------------------------- shutdown (§10)
def stage_shutdown():
    if SMOKE:
        return [], "smoke: no shutdown"
    problems = []
    for br in (BRANCH, "phase22v2"):
        try:
            if br == BRANCH:
                st_ = git("status", "--short").stdout.strip()
                if st_:
                    git("add", "-A", ".")   # tracked and untracked repo files (gitignore respected)
                    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
                        git("commit", "-q", "-m", "Phase 23a: final commit of remaining files\n\nCo-Authored-By: "
                            "Claude Opus 5.5 <noreply@anthropic.com>")
            ahead = git("log", "--oneline", f"origin/{br}..{br}", check=False).stdout.strip()
            env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
            subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"{br}:refs/heads/{br}"], cwd=REPO_DIR,
                           env=env, capture_output=True)
            ok, head = verify_remote(br)
            overnight(f"23a shutdown: branch `{br}` remote {head[:7]} ({'verified' if ok else 'NOT VERIFIED'}; "
                      f"{len(ahead.splitlines()) if ahead else 0} commits were unpushed)")
            if not ok:
                problems.append(f"push of {br} not verified")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{br}: {e!r}")
    os.makedirs("/workspace/phase23a_backup", exist_ok=True)
    bpath = "/workspace/phase23a_backup/phase23a.bundle"
    tmp = f"/root/phase23a_{os.getpid()}.bundle"
    r = git("bundle", "create", tmp, f"{BUNDLE_BASE}..{BRANCH}", f"{BUNDLE_BASE}..phase22v2", check=False)
    if r.returncode == 0:
        with open(tmp, "rb") as fi, open(bpath + ".part", "wb") as fo:
            fo.write(fi.read())
        os.replace(bpath + ".part", bpath)
        os.remove(tmp)
    v = git("bundle", "verify", bpath, check=False)
    if r.returncode != 0 or v.returncode != 0:
        problems.append(f"bundle failed: {r.stderr.strip()[-300:]} {v.stderr.strip()[-300:]}")
    overnight(f"23a shutdown: bundle {bpath} {'verified' if not problems else 'problems: ' + '; '.join(problems)}")
    if problems:
        blocked("shutdown checks failed: " + "; ".join(problems))
    pod = os.environ.get("RUNPOD_POD_ID")
    overnight(f"23a shutdown: all pushes and the bundle verified; stopping pod {pod} at "
              f"{time.strftime('%Y-%m-%dT%H:%M:%S')} UTC")
    subprocess.run(["runpodctl", "stop", "pod", pod])
    return [], "pod stopped"


# ---------------------------------------------------------------- pre-registration + driver
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("PHASE23A_SPEC.md", "PHASE23A_AMENDMENTS.md", "PHASE23A_PREDICTION.md"):
        r = git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False)
        assert r.returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs from remote"
    return [], "pre-registration verified (spec, amendments, predictions on the remote)"


STAGES = [("prereg", stage_prereg), ("behaviours", stage_behaviours), ("texts", stage_texts),
          ("vectors", stage_vectors), ("screen", stage_screen), ("targets", stage_targets),
          ("encoders", stage_encoders), ("controls", stage_controls), ("eval", stage_eval),
          ("report", stage_report), ("shutdown", stage_shutdown)]


def run_stage(name, fn):
    set_status(name, state="started")
    paths, msg = fn()
    set_status(name, state="done", note=msg)
    push(paths + [STATUS], f"stage {name}: {msg}")


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    for name, fn in STAGES:
        if only and name != only:
            continue
        if not only and status().get(name, {}).get("state") == "done":
            continue
        if name not in ("report", "shutdown") and not only:
            sc = status().get("screen", {})
            if sc.get("state") == "done" and SCR()["hard_stop"] and name in ("targets", "encoders", "controls", "eval"):
                set_status(name, state="done", note="skipped: §5 hard stop")
                continue
        run_stage(name, fn)


def finish(reason):
    """Unrecoverable crash or exhausted retries: write the results file with the reason, then §10 shutdown."""
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001  the results file must not block the shutdown
        open(os.path.join(REPO_DIR, "PHASE23A_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("shutdown", stage_shutdown)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
