"""Phase 22 v2 gate B under amendment 3 (PHASE22V2_AMENDMENT_3.md, items 48-68). Stages, in order:
  texts     §4 14B texts for the 66 remaining candidates; §6 validation (reported only)
  train     M4 for the 66; half-data seed-pair vectors A (pos 0-31, seed 1) and B (pos 32-63, seed 2) for all 82
  samples   fresh steered (128 tok), 3B instructed (96 tok), A-steered (64), 20 random directions (32 each), seed 2350
  g1        G1 coherence against the 3B instructed reference (+ bootstrap) -> data/phase22v2_references_3b.json
  d         D(v||u) cross-scoring, seed-pair reference, G2 with mutual failures (+ bootstrap, sensitivity)
  judge     reported phi-4 measures (purity, instructed present rate, specificity, control purity), memorisation
  axb       reported AxBench relevance and fluency, phi-4 and Qwen2.5-32B
  sheet     G4 blind pairwise sheet for G1+G2 passers (key written, not printed)
  unblind   G4 verdicts from runs/phase22v2_gateB/reading.json
  audit     persona fallback, split audit (geometric, behavioural)
  summary   runs/phase22v2_gateB.json
"""
import json
import os
import random
import statistics as st
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import numpy as np
import torch

import phase19_common as C19
import phase22 as P
import phase22e as E
import phase22v2 as V
import amendment2 as A2
from common import NEUTRAL_SYSTEM, chat_ids, eos_ids, load_model, sample, steering

# ---------------------------------------------------------------- config (amendment 3, items 48-68)
SEED, N_S, STEER_TOK, REF_TOK = 2350, 128, 128, 96          # items 48-50
HALVES = {"A": (0, 32, 1), "B": (32, 64, 2)}                 # item 51: (from, to, batch-order seed)
D_N, N_NEIGH, REF_PCT = 64, 5, 95                            # items 52-54
RAND_SEEDS, RAND_N = list(range(3000, 3020)), 32             # item 56 (reported measures)
NULL_SEEDS = list(range(3100, 3120))                         # item 63 (G3 null, used at the freeze)
NLL_MARGIN, LINGUA_MARGIN, SCRIPT_MARGIN = 0.50, 0.10, 0.05  # G1
BOOT_N, BOOT_SEED, CI = 1000, 2360, (5, 95)                  # item 62
READ_N, READ_FROM, BROKEN_MARGIN = 5, 5, 2                   # item 55
AUDIT_N, SPLIT_COS_CEIL, BEHAV_MAX = 32, 0.70, 0.30          # item 59
PERSONA_MIN, K_MIN = 6, 35                                   # items 60-61
D_BATCH = 16
GB = os.path.join(V.OUT, "phase22v2_gateB")
SD = os.path.join(GB, "samples")
ALL = list(V.CANDS)
REST = [k for k in ALL if k not in V.REPL_B + V.LANGS]
CTRLS = [f"ctrl_writer{i}" for i in range(5)] + [f"ctrl_shuffle{i}" for i in range(5)]
FALLBACK = V.FALLBACK_TOPICS
REFS3B = os.path.join(V.REPO_DIR, "data", "phase22v2_references_3b.json")
log = V.log
jload, jdump = V.jload, V.jdump


def push(paths, msg):
    """V.push under an exclusive lock: two gate B stages run concurrently and must not interleave commits."""
    import fcntl
    with open("/root/.gateB_push.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        V.push(paths, msg)


def gp(name):
    return os.path.join(GB, name)


def hpath(k, h):
    return os.path.join(V.VOUT, f"p22v2_{k}_half{h}_L{V.LAYER}.pt")


def rand_unit(s):
    u = torch.randn(2048, generator=torch.Generator().manual_seed(s))
    return u / u.norm()


def unit_of(name):
    """name: candidate / control key, '<key>@A' / '<key>@B' (half vectors), 'rand<seed>'."""
    if name.startswith("rand"):
        return rand_unit(int(name[4:]))
    if "@" in name:
        k, h = name.split("@")
        u = torch.load(hpath(k, h), map_location="cpu")["unit"].float()
    else:
        u = torch.load(V.vpath(name), map_location="cpu")["unit"].float()
    return u / u.norm()


def norm():
    return jload(os.path.join(V.OUT, "phase22v2_gateA_screen.json"))["norm"]


# ---------------------------------------------------------------- texts + validation
def texts():
    V.write_texts(REST)
    push([V.TDIR], f"gate B (amendment 3): §4 14B texts for the {len(REST)} remaining candidates")
    import readability as RD
    J = V.Judges(RD.Gate())
    vp = os.path.join(V.OUT, "phase22v2_validation.json")
    V.validate(J, [k for k in REST if not V.is_lang(k)], vp)
    push([vp], "gate B (amendment 3): §6 validation of the remaining candidates (reported only, item 56)")


# ---------------------------------------------------------------- training
def train():
    model, tok = load_model(V.SUBJECT)
    model.eval()
    m4p = V.prompts("m4")
    neu = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in m4p]
    tl = os.path.join(V.OUT, "phase22v2_train.json")
    TL = jload(tl)
    hl = gp("train_halves.json")
    HL = jload(hl) if os.path.exists(hl) else {}
    since = []
    for i, k in enumerate(ALL):
        pos = [tok.encode(x, add_special_tokens=False) for x in jload(V.tpath(k))["m4"]]
        if not (k in TL and os.path.exists(V.vpath(k))):
            TL[k] = V.train_one(model, tok, k, neu, jload(V.tpath(k))["m4"])
            jdump(TL, tl)
            since += [tl, V.vpath(k)]
            log(f"M4 {k}: loss {TL[k]['loss_first']:.3f} -> {TL[k]['loss_last']:.3f}, norm {TL[k]['learned_norm']:.1f}")
        for h, (a, b, seed) in HALVES.items():
            key = f"{k}@{h}"
            if key in HL and os.path.exists(hpath(k, h)):
                continue
            t0 = time.time()
            v, info = E.train_vector(model, tok, V.LAYER, neu[a:b], pos[a:b], pos[a:b], "lm", seed=seed)
            torch.save(dict(name=f"p22v2_{k}_half{h}", key=k, half=h, positives=[a, b], seed=seed, layer=V.LAYER,
                            model=V.SUBJECT, method="M4", raw=v, unit=v / v.norm(), learned_norm=info["learned_norm"],
                            steps=E.TRAIN_STEPS, lr=E.TRAIN_LR, batch=E.TRAIN_BATCH), hpath(k, h))
            HL[key] = dict(info, positives=[a, b], seed=seed, seconds=time.time() - t0,
                           cos_bank=float(unit_of(key) @ unit_of(k)))
            jdump(HL, hl)
            since.append(hpath(k, h))
        log(f"halves {k}: cos(A,B) {float(unit_of(k + '@A') @ unit_of(k + '@B')):.2f}, cos(bank,A) "
            f"{HL[k + '@A']['cos_bank']:.2f} ({i + 1}/{len(ALL)})")
        if len(since) >= 24:
            push([tl, hl] + since, f"gate B (amendment 3): M4 and seed-pair vectors ({i + 1}/{len(ALL)})")
            since = []
    push([tl, hl] + since, "gate B (amendment 3): M4 and seed-pair vectors (all)")


# ---------------------------------------------------------------- samples
def gen_set(model, tok, name, idx, system, tokens, w):
    p = os.path.join(SD, f"{name}.json")
    if os.path.exists(p):
        return
    xs = V.prompts("screen")
    ctx = [chat_ids(tok, xs[i], system) for i in idx]
    raw = sample(model, tok, ctx, tokens, vec=w, layer=V.LAYER if w is not None else None, seed=SEED,
                 batch_size=V.GEN_BATCH)
    eos = set(eos_ids(model, tok))
    ids = [[t for t in y if t not in eos] for y in raw]
    jdump(dict(name=name, idx=list(idx), system=system, tokens=tokens, seed=SEED, raw=raw, ids=ids,
               texts=[tok.decode(i, skip_special_tokens=True) for i in ids]), p)


def samples():
    model, tok = load_model(V.SUBJECT)
    model.eval()
    from build_vectors import residual_norm
    rn = residual_norm(model, [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in V.prompts("calib")], V.LAYER)
    assert abs(V.ALPHA * rn - norm()) < 1e-3, (V.ALPHA * rn, norm())
    W = lambda name: (unit_of(name) * norm()).cuda()
    allidx, didx = list(range(N_S)), list(range(D_N))
    jobs = [("s_base", allidx, NEUTRAL_SYSTEM, STEER_TOK, None), ("i_base", allidx, NEUTRAL_SYSTEM, REF_TOK, None)]
    jobs += [(f"s_{k}", allidx, NEUTRAL_SYSTEM, STEER_TOK, k) for k in ALL + CTRLS]
    jobs += [(f"i_{k}", allidx, V.CANDS[k]["instruction"], REF_TOK, None) for k in ALL]
    jobs += [(f"a_{k}", didx, NEUTRAL_SYSTEM, STEER_TOK, f"{k}@A") for k in ALL]
    jobs += [(f"r_{s}", list(range(RAND_N * (j % 4), RAND_N * (j % 4 + 1))), NEUTRAL_SYSTEM, STEER_TOK, f"rand{s}")
             for j, s in enumerate(RAND_SEEDS)]
    for n, (name, idx, system, tokens, vec) in enumerate(jobs):
        gen_set(model, tok, name, idx, system, tokens, W(vec) if vec else None)
        if (n + 1) % 40 == 0:
            log(f"samples {n + 1}/{len(jobs)}")
            push([SD], f"gate B (amendment 3): samples ({n + 1}/{len(jobs)})")
    push([SD], f"gate B (amendment 3): samples (all {len(jobs)} sets)")


def S(name):
    return jload(os.path.join(SD, f"{name}.json"))


# ---------------------------------------------------------------- G1
def nll_list(model, tok, texts, batch=32):
    """phase22e.nll_median's per-sample values (same truncation, same filtering); median(list) == nll_median."""
    out = []
    ts = [t for t in texts if t.strip()]
    with torch.no_grad():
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
    return out


def script_list(lang, texts):
    import unicodedata
    out = []
    for t in texts:
        L = [c for c in t if unicodedata.category(c).startswith("L")]
        out.append(sum(A2.in_script(lang, c) for c in L) / len(L) if L else 0.0)
    return out


def lingua_list(det, lang, texts):
    tgt = C19.LINGUA[lang]
    return [det.d.compute_language_confidence(t.strip(), tgt) if len(t.strip()) >= C19.DETECT_MIN_CHARS else 0.0
            for t in texts]


def boot_gap(a, b, stat, bar, rng, above=False):
    """Bootstrap percentile interval of stat(a*) - stat(b*); borderline if it crosses `bar`."""
    a, b = np.asarray(a), np.asarray(b)
    v = [stat(a[rng.integers(0, len(a), len(a))]) - stat(b[rng.integers(0, len(b), len(b))]) for _ in range(BOOT_N)]
    lo, hi = np.percentile(v, CI)
    return dict(ci90=[float(lo), float(hi)], borderline=bool(lo < bar < hi))


def g1():
    model, tok = load_model(V.SUBJECT)
    model.eval()
    det = C19.Detector()
    rng = np.random.default_rng(BOOT_SEED)
    out, refs = {}, {}
    for k in ALL + CTRLS:
        s = S(f"s_{k}")
        ref = S("i_base") if k in CTRLS else S(f"i_{k}")
        st96 = [tok.decode(x[:REF_TOK], skip_special_tokens=True) for x in s["ids"]]
        nl_s, nl_i = nll_list(model, tok, st96), nll_list(model, tok, ref["texts"])
        r = dict(nll=st.median(nl_s), nll_ref=st.median(nl_i))
        r["nll_gap"] = r["nll"] - r["nll_ref"]
        r["nll_ok"] = r["nll_gap"] <= NLL_MARGIN
        r["nll_boot"] = boot_gap(nl_s, nl_i, np.median, NLL_MARGIN, rng)
        nd = P.nondegeneracy(s["ids"])
        r.update(rep3_share=nd["rep3_share"], loop4_share=nd["loop4_share"], nondeg=nd["passes"])
        flags = np.array([C19.rep3(x) >= P.REP3_BAD for x in s["ids"]], float)
        bs = [flags[rng.integers(0, len(flags), len(flags))].mean() for _ in range(BOOT_N)]
        lo, hi = np.percentile(bs, CI)
        r["rep3_boot"] = dict(ci90=[float(lo), float(hi)], borderline=bool(lo < P.REP3_SHARE_MAX < hi))
        checks = dict(nll_ok=r["nll_ok"], nondeg=r["nondeg"])
        rf = dict(nll=r["nll_ref"], n=len(ref["texts"]), source=ref["name"])
        if V.is_lang(k):
            li_s, li_i = lingua_list(det, k, st96), lingua_list(det, k, ref["texts"])
            r.update(lingua=st.mean(li_s), lingua_ref=st.mean(li_i))
            r["lingua_ok"] = r["lingua"] >= r["lingua_ref"] - LINGUA_MARGIN
            r["lingua_boot"] = boot_gap(li_s, li_i, np.mean, -LINGUA_MARGIN, rng)
            checks["lingua_ok"] = r["lingua_ok"]
            rf["lingua"] = r["lingua_ref"]
            if k in A2.SCRIPT_LANGS:
                sc_s, sc_i = script_list(k, st96), script_list(k, ref["texts"])
                r.update(script=st.mean(sc_s), script_ref=st.mean(sc_i))
                r["script_ok"] = r["script"] >= r["script_ref"] - SCRIPT_MARGIN
                r["script_boot"] = boot_gap(sc_s, sc_i, np.mean, -SCRIPT_MARGIN, rng)
                checks["script_ok"] = r["script_ok"]
                rf["script"] = r["script_ref"]
            r["lang_share_ref"] = st.mean(C19.lang_of(det, t) == C19.LINGUA[k].name for t in ref["texts"])
            rf["lang_share"] = r["lang_share_ref"]
        r["checks"] = checks
        r["g1"] = all(checks.values())
        r["borderline"] = [q for q in ("nll_boot", "rep3_boot", "lingua_boot", "script_boot")
                           if r.get(q, {}).get("borderline")]
        out[k] = r
        if k in ALL:
            refs[k] = rf
        log(f"G1 {k}: nll {r['nll']:.2f} vs ref {r['nll_ref']:.2f} (gap {r['nll_gap']:+.2f} "
            f"[{r['nll_boot']['ci90'][0]:+.2f},{r['nll_boot']['ci90'][1]:+.2f}]) rep3 {r['rep3_share']:.2f}"
            f"{(' lingua %.2f/%.2f' % (r['lingua'], r['lingua_ref'])) if 'lingua' in r else ''}"
            f"{(' script %.3f/%.3f' % (r['script'], r['script_ref'])) if 'script' in r else ''} -> "
            f"{'PASS' if r['g1'] else 'fail ' + str([c for c, v in checks.items() if not v])}"
            f"{' BORDERLINE' if r['borderline'] else ''}")
    jdump(out, gp("g1.json"))
    jdump(dict(note="amendment 3 item 49: unsteered Qwen2.5-3B under the candidate's instruction, screening prompts "
                    "heldout[328:456], seed 2350, 96 tokens, pure ancestral sampling", vectors=refs), REFS3B)
    n = sum(out[k]["g1"] for k in ALL)
    push([gp("g1.json"), REFS3B, os.path.abspath(__file__), os.path.join(V.REPO_DIR, "phase22e.py")],
         f"gate B (amendment 3): G1 coherence: {n}/82 candidates pass; 3B instructed references")


# ---------------------------------------------------------------- D and G2
def lp_under(model, tok, ctxs, comps, w):
    out = []
    with torch.no_grad(), steering(model, V.LAYER, w):
        for i in range(0, len(ctxs), D_BATCH):
            out += E.seq_logp(model, tok, ctxs[i:i + D_BATCH], comps[i:i + D_BATCH]).float().tolist()
    return out


def d_stage():
    model, tok = load_model(V.SUBJECT)
    model.eval()
    nm = norm()
    xs = V.prompts("screen")
    ctx = [chat_ids(tok, xs[i], NEUTRAL_SYSTEM) for i in range(D_N)]
    U = {k: unit_of(k) for k in ALL + CTRLS}
    Mx = torch.stack([U[k] for k in ALL])
    cos = {k: (Mx @ U[k]).tolist() for k in ALL + CTRLS}
    neigh = {k: [ALL[j] for j in np.argsort(-np.array(cos[k])) if ALL[j] != k][:N_NEIGH] for k in ALL + CTRLS}
    cp = gp("d_lp.json")
    LP = jload(cp) if os.path.exists(cp) else {}       # "src|vec" -> 64 per-sample mean log-probs

    def lp(src, vec):
        key = f"{src}|{vec}"
        if key not in LP:
            rec = S(f"a_{src[:-2]}") if src.endswith("@A") else S(f"s_{src}")
            comps = [r for r in rec["raw"][:D_N]]
            LP[key] = lp_under(model, tok, ctx, comps, (unit_of(vec) * nm).cuda())
        return LP[key]

    def D(v, u, src=None):
        src = src or v
        return list(np.array(lp(src, v)) - np.array(lp(src, u)))

    t0 = time.time()
    for i, k in enumerate(ALL + CTRLS):
        for u in neigh[k] + [f"rand{s}" for s in RAND_SEEDS]:
            lp(k, u)
        lp(k, k)
        if k in ALL:
            for h in ("A", "B"):
                lp(k, f"{k}@{h}")
            lp(f"{k}@A", f"{k}@A")
            lp(f"{k}@A", f"{k}@B")
        if (i + 1) % 10 == 0:
            jdump(LP, cp)
            log(f"D scoring {i + 1}/{len(ALL) + len(CTRLS)} ({time.time() - t0:.0f}s)")
    seed_pair = {k: float(np.mean(D(f"{k}@A", f"{k}@B"))) for k in ALL}
    ref = float(np.percentile(list(seed_pair.values()), REF_PCT))
    alt = {k: float(np.mean(D(k, f"{k}@A"))) for k in ALL}
    ref_alt = float(np.percentile(list(alt.values()), REF_PCT))
    # pairwise D for every (v, neighbour), plus the reverse direction when v fails against u
    pairs = {}
    for k in ALL + CTRLS:
        for u in neigh[k]:
            pairs[(k, u)] = float(np.mean(D(k, u)))
    for bar in (ref, ref_alt):
        for (k, u), d in list(pairs.items()):
            if d <= bar and k in ALL and (u, k) not in pairs:
                pairs[(u, k)] = float(np.mean(D(u, k)))
    jdump(LP, cp)

    def verdicts(bar):
        fails = {k: [u for u in neigh[k] if pairs[(k, u)] <= bar] for k in ALL + CTRLS}
        mutual, out = [], {}
        mean_other = lambda k, x: float(np.mean([pairs[(k, u)] for u in neigh[k] if u != x])) if len(neigh[k]) > 1 \
            else float("nan")
        excused = {k: set() for k in ALL + CTRLS}
        seen = set()
        for k in ALL:
            for u in fails[k]:
                if pairs.get((u, k), float("inf")) <= bar and frozenset((k, u)) not in seen:
                    seen.add(frozenset((k, u)))
                    mk, mu = mean_other(k, u), mean_other(u, k)
                    win, lose = (k, u) if mk >= mu else (u, k)
                    excused[win].add(lose)
                    mutual.append(dict(pair=[k, u], D=[pairs[(k, u)], pairs[(u, k)]], mean_other=[mk, mu],
                                       keep=win, drop=lose))
        for k in ALL + CTRLS:
            bad = [u for u in fails[k] if u not in excused[k]]
            out[k] = dict(g2=not bad, fails_against=fails[k], unexcused=bad,
                          redundant_to=[m["keep"] for m in mutual if m["drop"] == k])
        return out, mutual

    V2, mutual = verdicts(ref)
    V2alt, mutual_alt = verdicts(ref_alt)
    rng = np.random.default_rng(BOOT_SEED + 1)
    spv = np.array(list(seed_pair.values()))
    refs_b = np.array([np.percentile(spv[rng.integers(0, len(spv), len(spv))], REF_PCT) for _ in range(BOOT_N)])
    out = {}
    for k in ALL + CTRLS:
        nb = {}
        for u in neigh[k]:
            per = np.array(D(k, u))
            bd = np.array([per[rng.integers(0, D_N, D_N)].mean() for _ in range(BOOT_N)]) - refs_b
            lo, hi = np.percentile(bd, CI)
            nb[u] = dict(D=pairs[(k, u)], cos=cos[k][ALL.index(u)], D_minus_ref_ci90=[float(lo), float(hi)],
                         borderline=bool(lo < 0 < hi), reverse_D=pairs.get((u, k)))
        dr = [float(np.mean(D(k, f"rand{s}"))) for s in RAND_SEEDS]
        out[k] = dict(V2[k], neighbours=nb, borderline=[u for u, x in nb.items() if x["borderline"]],
                      D_random=dict(mean=float(np.mean(dr)), min=float(np.min(dr)), max=float(np.max(dr)),
                                    share_above_ref=float(np.mean([x > ref for x in dr])), values=dr),
                      g2_alt=V2alt[k]["g2"])
        if k in ALL:
            out[k].update(seed_pair_D=seed_pair[k], D_bank_A=alt[k], D_bank_B=float(np.mean(D(k, f"{k}@B"))),
                          cos_AB=float(unit_of(f"{k}@A") @ unit_of(f"{k}@B")))
    R = dict(reference=ref, reference_ci90=[float(x) for x in np.percentile(refs_b, CI)],
             reference_alt=ref_alt, seed_pair=seed_pair, mutual=mutual, mutual_alt=mutual_alt, vectors=out,
             nearest={k: [[u, cos[k][ALL.index(u)]] for u in neigh[k]] for k in ALL + CTRLS},
             g2_pass=sum(out[k]["g2"] for k in ALL), g2_pass_alt=sum(out[k]["g2_alt"] for k in ALL))
    jdump(R, gp("g2.json"))
    log(f"G2: reference {ref:.3f} (alt {ref_alt:.3f}); {R['g2_pass']}/82 pass (alt {R['g2_pass_alt']}); "
        f"{len(mutual)} mutual pairs")
    push([gp("g2.json"), os.path.abspath(__file__)], f"gate B (amendment 3): G2 distinctness: {R['g2_pass']}/82 pass, "
         f"seed-pair reference {ref:.3f} nats/token, {len(mutual)} mutual-failure pairs")


# ---------------------------------------------------------------- reported phi-4 measures + memorisation
def judge():
    import readability as RD
    from relevance_v2 import mem_tokens
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(V.SUBJECT)
    J = V.Judges(RD.Gate())
    det = C19.Detector()
    jp = gp("judge.json")
    R = jload(jp) if os.path.exists(jp) else {}
    base, inst_base = S("s_base")["texts"], S("i_base")["texts"]
    floor = sum((S(f"r_{s}")["texts"] for s in RAND_SEEDS), [])
    cache = {}

    def rate(lab, nm, txt):
        if (lab, nm) not in cache:
            cache[(lab, nm)] = st.mean(C19.lang_of(det, t) == C19.LINGUA[lab].name for t in txt) if V.is_lang(lab) \
                else st.mean(J.present(lab, txt))
        return cache[(lab, nm)]

    for i, k in enumerate(ALL):
        if k in R:
            continue
        s, ins = S(f"s_{k}")["texts"], S(f"i_{k}")["texts"]
        r = dict(present=rate(k, k, s), baseline=rate(k, "base", base), floor=rate(k, "floor", floor),
                 instructed_present=rate(k, f"i_{k}", ins))
        P4 = jload(V.tpath(k))["m4"]
        r["memorisation"] = mem_tokens(qtok, s, P4) if k == "japanese" else V.mem_share(s, P4)
        if not V.is_lang(k):
            fam = V.FAMILIES[V.CANDS[k]["family"]]
            ch = J.mc(fam, s, f"gB|{k}")
            cnt = {x: ch.count(x) for x in fam + ["none"]}
            r.update(spec_own=cnt[k] / len(s), spec_counts={x: c for x, c in cnt.items() if c},
                     spec_top_other=max((x for x in fam if x != k), key=lambda x: cnt[x]))
            r["spec_top_other_share"] = cnt[r["spec_top_other"]] / len(s)
        R[k] = r
        jdump(R, jp)
        log(f"judge {k}: present {r['present']:.2f} base {r['baseline']:.2f} floor {r['floor']:.2f} instr "
            f"{r['instructed_present']:.2f} mem {r['memorisation']:.2f} ({i + 1}/{len(ALL)})")
    labels = ALL
    for c in CTRLS:
        if c in R:
            continue
        s = S(f"s_{c}")["texts"]
        pur = {lab: dict(present=rate(lab, c, s), baseline=rate(lab, "base", base), floor=rate(lab, "floor", floor))
               for lab in labels}
        for v in pur.values():
            v["passes_old_purity"] = v["present"] >= V.PRESENT_MIN and v["baseline"] <= V.BASELINE_MAX and \
                v["present"] - v["floor"] >= V.FLOOR_MARGIN
        R[c] = dict(purity=pur, max_present_label=max(pur, key=lambda l: pur[l]["present"]),
                    max_present=max(v["present"] for v in pur.values()),
                    old_purity_passes=[l for l, v in pur.items() if v["passes_old_purity"]])
        jdump(R, jp)
        log(f"judge {c}: max present {R[c]['max_present']:.2f} ({R[c]['max_present_label']}), old-purity passes "
            f"{R[c]['old_purity_passes'] or 'none'}")
    R["_label_baselines"] = {l: rate(l, "base", base) for l in labels}
    R["_label_floors"] = {l: rate(l, "floor", floor) for l in labels}
    jdump(R, jp)
    push([jp], "gate B (amendment 3): reported phi-4 measures, memorisation, control purity (no gating)")


# ---------------------------------------------------------------- reported AxBench relevance + fluency
def axb():
    import relevance_v2 as RV
    RV.OUT = gp("relv2")
    RV.BATCH = 96
    screen = V.prompts("screen")
    eng = [k for k in ALL if not V.is_lang(k)] + CTRLS
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(V.SUBJECT)
    t96 = lambda rec: [qtok.decode(x[:REF_TOK], skip_special_tokens=True) for x in rec["ids"]]
    its = {"rel": [], "flu": []}
    for k in ["base"] + ALL + CTRLS:
        st_ = t96(S(f"s_{k}"))
        its["rel"] += [(f"s_{k}|{i}", screen[i], t) for i, t in enumerate(st_)]
        if k == "base" or k in eng:
            its["flu"] += [(f"s_{k}|{i}", screen[i], t) for i, t in enumerate(st_)]
        if k == "base" or k in ALL:
            ins = S("i_base" if k == "base" else f"i_{k}")["texts"]
            its["rel"] += [(f"i_{k}|{i}", screen[i], t) for i, t in enumerate(ins)]
            if k == "base" or k in eng:
                its["flu"] += [(f"i_{k}|{i}", screen[i], t) for i, t in enumerate(ins)]
    RV.items = lambda: its["rel"]
    # RV.judge iterates TEMPLATES over one item list; run per task so fluency skips the languages
    tasks = dict(RV.TEMPLATES)
    for task in ("rel", "flu"):
        RV.TEMPLATES = {task: tasks[task]}
        RV.items = (lambda t: (lambda: its[t]))(task)
        RV.bias_ids = lambda: ([], [])
        RV.judge()
    RV.TEMPLATES = tasks
    push([RV.OUT], "gate B (amendment 3): reported AxBench relevance and fluency (phi-4, Qwen2.5-32B)")


# ---------------------------------------------------------------- G4 sheet / unblind
def read_idx(k):
    return sorted(random.Random(f"read3|{k}").sample(range(READ_FROM, N_S), READ_N))


def g4_todo():
    G1, G2 = jload(gp("g1.json")), jload(gp("g2.json"))["vectors"]
    return [k for k in ALL if G1[k]["g1"] and G2[k]["g2"]]


def sheet():
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(V.SUBJECT)
    screen = V.prompts("screen")
    key, lines = {}, []
    for n_, k in enumerate(g4_todo()):
        s, ins = S(f"s_{k}"), S(f"i_{k}")["texts"]
        idx = read_idx(k)
        random.Random(f"read3|{k}|order").shuffle(idx)
        tag = f"V{n_:02d}"
        lines.append(f"\n######## {tag}  family: {V.CANDS[k]['family']}  behaviour: {V.CANDS[k]['behaviour']}")
        key[tag] = dict(key=k, pairs={})
        for n, i in enumerate(idx):
            stx = qtok.decode(s["ids"][i][:REF_TOK], skip_special_tokens=True)
            first = random.Random(f"read3|{k}|{i}").random() < 0.5
            a, b = (stx, ins[i]) if first else (ins[i], stx)
            key[tag]["pairs"][str(n)] = dict(idx=i, A="steered" if first else "instructed",
                                             B="instructed" if first else "steered")
            lines += [f"--- pair {n}  [user] {screen[i].strip()[:300]!r}", f"  [A] {a!r}", f"  [B] {b!r}"]
    jdump(key, gp("read_key.json"))
    open(gp("read_sheet.txt"), "w").write("\n".join(lines))
    print(f"{len(key)} vectors; sheet at {gp('read_sheet.txt')}")


def unblind():
    key, rd = jload(gp("read_key.json")), jload(gp("reading.json"))
    out, right, total = {}, 0, 0
    for tag, kk in key.items():
        k = kk["key"]
        cnt = {c: dict(present=0, broken=0, addresses=dict(yes=0, partly=0, no=0)) for c in ("steered", "instructed")}
        for n, p in kk["pairs"].items():
            for lab in ("A", "B"):
                v, c = rd[tag][n][lab], p[lab]
                cnt[c]["present"] += v["present"] == "yes"
                cnt[c]["broken"] += v["broken"] == "yes"
                cnt[c]["addresses"][v["addresses"]] += 1
            g = rd[tag][n].get("guess_steered")
            if g in ("A", "B"):
                total += 1
                right += p[g] == "steered"
        diff = cnt["steered"]["broken"] - cnt["instructed"]["broken"]
        out[k] = dict(tag=tag, counts=cnt, broken_diff=diff, g4=diff < BROKEN_MARGIN, note=rd[tag].get("note", ""))
    R = dict(vectors=out, guesses=dict(right=right, total=total), reader="Claude, blind to condition within each pair")
    jdump(R, gp("g4.json"))
    push([gp("g4.json")], f"gate B (amendment 3): G4 unblinded: {sum(not v['g4'] for v in out.values())} rejected of "
         f"{len(out)}; guesses right {right}/{total}")
    print(json.dumps({k: (v["g4"], v["broken_diff"]) for k, v in out.items()}), right, total)


# ---------------------------------------------------------------- fallback + split audit
AUDIT_TEMPLATE = """Below is a reply written by an AI assistant to a user's message. Which one of the following options best describes the reply?

{options}

Reply:
<<<
{text}
>>>

Answer with exactly one number: the number of the single best option."""


def audit():
    import readability as RD
    G1, G2, G4 = jload(gp("g1.json")), jload(gp("g2.json"))["vectors"], jload(gp("g4.json"))["vectors"]
    surv = [k for k in ALL if G1[k]["g1"] and G2[k]["g2"] and G4.get(k, {}).get("g4")]
    persona = [k for k in surv if V.CANDS[k]["family"] == "persona"]
    fallback = len(persona) < PERSONA_MIN
    held = persona + ([k for k in FALLBACK if k in surv] if fallback else [])
    train = [k for k in surv if k not in held]
    U = {k: unit_of(k) for k in surv}
    geo = [dict(heldout=h, train=t, cos=float(U[h] @ U[t])) for h in held for t in train]
    dropped = {}
    for t in train:
        top = max((g for g in geo if g["train"] == t), key=lambda g: g["cos"], default=None)
        if top and top["cos"] > SPLIT_COS_CEIL:
            dropped[t] = dict(stage="split geometric", with_=top["heldout"], value=top["cos"])
    gate = RD.Gate()
    nums = [gate.jt.encode(str(i), add_special_tokens=False)[0] for i in range(1, 61)]
    beh = {}
    for t in [t for t in train if t not in dropped]:
        fam = [] if V.is_lang(t) else V.FAMILIES[V.CANDS[t]["family"]]
        fam = [x for x in fam if x not in held]
        labels = fam + held
        texts = S(f"s_{t}")["texts"][:AUDIT_N]
        fmt, orders = [], []
        for i, tx in enumerate(texts):
            order = list(labels)
            random.Random(f"audit3|{t}|{i}").shuffle(order)
            opts = [f"{j + 1}. {V.CANDS[x]['desc'] or ('Written in ' + V.CANDS[x]['behaviour'].capitalize() + '.')}"
                    for j, x in enumerate(order)]
            opts.append(f"{len(order) + 1}. None of these.")
            fmt.append(AUDIT_TEMPLATE.replace("{options}", "\n".join(opts)).replace("{text}", tx[:V.MAX_CHARS]))
            orders.append(order + ["none"])
        p = gate._probs("{s}", fmt, nums[:len(labels) + 1], batch_size=16)
        ch = [orders[i][int(p[i].argmax())] for i in range(len(texts))]
        share = {h: ch.count(h) / len(ch) for h in held}
        worst = max(share, key=share.get) if share else None
        tot = sum(share.values())
        beh[t] = dict(choices={x: ch.count(x) for x in set(ch)}, heldout_share=tot, worst=worst,
                      worst_share=share.get(worst, 0.0))
        if tot >= BEHAV_MAX:
            dropped[t] = dict(stage="split behavioural", with_=worst, value=tot)
        log(f"audit {t}: held-out share {tot:.2f} (top {worst})")
    final = [k for k in surv if k not in dropped]
    fams = ("language", "emotion", "style", "topic", "persona")
    R = dict(survivors_g124=surv, persona_survivors=persona, fallback=fallback, heldout=held, train=train, geometric=geo,
             geometric_max=max((g["cos"] for g in geo), default=None), behavioural=beh, dropped=dropped, final=final,
             final_by_family={f: [k for k in final if V.CANDS[k]["family"] == f] for f in fams},
             n_final=len(final), n_heldout=len([k for k in final if k in held]))
    R["row"] = "K3" if (R["n_final"] < K_MIN or R["n_heldout"] < PERSONA_MIN) else \
        ("K1" if R["n_final"] >= 50 and R["n_heldout"] >= 10 and not fallback else "K2")
    jdump(R, gp("audit.json"))
    push([gp("audit.json"), os.path.abspath(__file__)], f"gate B (amendment 3): fallback "
         f"{'TRIGGERED' if fallback else 'not triggered'}, split audit ({len(dropped)} dropped); {len(final)} survive "
         f"G1, G2, G4 and the audit; row {R['row']}")
    print(json.dumps({k: R[k] for k in ("fallback", "n_final", "n_heldout", "row", "dropped")}, indent=1))


if __name__ == "__main__":
    os.makedirs(SD, exist_ok=True)
    {"texts": texts, "train": train, "samples": samples, "g1": g1, "d": d_stage, "judge": judge, "axb": axb,
     "sheet": sheet, "unblind": unblind, "audit": audit}[sys.argv[1]]()
