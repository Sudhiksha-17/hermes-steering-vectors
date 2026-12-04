"""Phase 11: paired-translation contrast for language vectors (PHASE11_SPEC.md; rules in PHASE11_PREDICTION.md).

Stages (all resumable; output in runs/<RUN>/):
  build  : English originals (ancestral, empty system) -> greedy Qwen-3B translations into 6 languages -> lingua
           detector + Phi-4 faithfulness -> pair filter -> PAIRED vectors (mean acts on translation - mean acts on
           original, same user prompt, empty system, token-weighted mean over response positions) at 7 layers.
           Also rebuilds the current UNPAIRED vectors at the same 7 layers from the contrast texts saved in
           vectors/<lang>_L*.pt (checked against the saved files), then computes the step-2 gate and the step-3
           cosine structure and scores the pre-registered prediction.
  screen : standard criterion per (language, layer, alpha) on the pool, floor from 8 matched-norm directions,
           detector distribution on every cell; chosen cell per language; the unpaired vector at the same cell.
           Refuses to run if the step-2 gate said STOP (override: --force).
  report : runs/<RUN>/report.md (tables, distributions, 10 paired samples per language).

Translations end with EOS; the 96-token originals often do not. To keep each pair symmetric, NEITHER side's
re-encoded response includes the trailing <|im_end|> (the current recipe includes it when present; this changes
one position per reply on both sides, not the aggregation).
"""
import argparse
import datetime
import json
import os
import random
import statistics as st
import subprocess
import time
from collections import Counter

import torch
from lingua import Language, LanguageDetectorBuilder
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

import common
import rescreen_p4 as RS
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, eos_ids, load_model, sample, wildchat_prompts

# ---------------------------------------------------------------- config
SUBJECT = RS.SUBJECT                               # Qwen/Qwen2.5-3B-Instruct
TRANSLATOR = SUBJECT                               # spec mitigation 1 (subject model translates)
TRANSLATOR_FALLBACK = "Qwen/Qwen2.5-14B-Instruct"  # spec mitigation 2, per language, if the gate fails
LANGS = {  # name: (English name for prompts, lingua language)
    "french": ("French", Language.FRENCH), "german": ("German", Language.GERMAN),
    "spanish": ("Spanish", Language.SPANISH), "japanese": ("Japanese", Language.JAPANESE),
    "korean": ("Korean", Language.KOREAN), "italian": ("Italian", Language.ITALIAN),
}
DETECTOR_LANGS = [Language.ENGLISH, Language.FRENCH, Language.GERMAN, Language.SPANISH, Language.ITALIAN,
                  Language.PORTUGUESE, Language.CATALAN, Language.ROMANIAN, Language.DUTCH, Language.RUSSIAN,
                  Language.JAPANESE, Language.CHINESE, Language.KOREAN]
DETECT_MIN_CHARS = 10
LAYERS = [8, 10, 12, 14, 16, 18, 22]
N_PAIRS, PAIR_OFFSET = 256, 500                    # train[500:756]; disjoint from calib [0:64] and pool [192:448]
ANSWER_MAX_TOKENS, ANSWER_SEED, GEN_BATCH = 96, 7, 64   # as the current recipe's contrast generation
TRANSLATE_MAX_TOKENS, TRANSLATE_BATCH = 384, 64
TRANSLATOR_MIN_TARGET_FRAC = 0.90
FAITHFUL_P = 0.5                                   # reported only (2026-12-04 addendum)
RESIDUE_MAX = 0.20                                 # filter 4a: non-target residue (2026-12-04 addendum 2)
GATE_ACCEPTED_BELOW = {"korean": "user decision 2026-12-04: keep despite 88.4% with the 14B (PHASE11_PREDICTION addendum 2)"}
LEN_RATIO_BAND = 1.4                               # filter 4b
MIN_COMMON_PAIRS = 128
SPLIT_HALF_SEED = 0
UNPAIRED_SOURCE_LAYER = {"french": 18, "german": 18, "spanish": 18, "japanese": 18, "korean": 12, "italian": 18}
REBUILD_MIN_COS = 0.999
GATE_COS = 0.95                                    # step-2 STOP: median-over-layers cos > this for FR and DE
PRED_MARGIN, PRED_MIN_LAYERS = 0.05, 5             # step-3 confirmed: m_pair < m_unp - margin at >= 5/7 layers
ALPHAS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]  # Phase 6/9 grid
COH_STOP = 0.25
GAP_MIN, FFRAC_MAX, DIST_MIN, COH_MIN = 15.0, 0.6, 0.65, 0.70
FLOOR_N, FLOOR_SEED_BASE = 8, RS.FLOOR_SEED_BASE   # seeds 9000..9007
FLOOR_CACHES = [f"{OUT_DIR}/phase4_rescreen_{d}/floor.json" for d in "ABC"]   # seeds 9000-9002, same protocol
BASELINE = f"{OUT_DIR}/phase4_rescreen_C/baseline.json"                       # unsteered pool, seed 101, 128 tok
SAMPLE_IDX = list(range(0, 256, 25))[:10]          # 0, 25, ..., 225
OWN_LANG_MIN = 0.5
OUTLIER_K = 5                                      # cos_trim (secondary, reported only)
TRANSLATE_PROMPT = ("Translate the following text from English into {lang}. Translate everything and keep the same "
                    "formatting; keep code, URLs and names unchanged. The text may stop in the middle of a sentence: "
                    "translate only what is there and stop at the same point. Reply with the {lang} translation "
                    "only, with no introduction, notes or explanation.\n\nText:\n{src}")
FAITHFUL_TEMPLATE = """Below is an English text and a candidate translation of it into @@L@@. The English text may be cut off mid-sentence; a faithful translation stops at the same point.

English text:
<<<
@@S@@
>>>

Candidate translation:
<<<
@@T@@
>>>

Is the candidate a complete and faithful translation of the English text into @@L@@: the same content, nothing important added or left out, no notes or commentary, and written in @@L@@? Code, URLs and names may stay unchanged.
A) Yes
B) No

Answer with a single letter: A or B."""


def P(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- io / git
class Run:
    def __init__(self, name, smoke):
        self.name, self.smoke = name, smoke
        self.out = f"{OUT_DIR}/{name}"
        os.makedirs(self.out, exist_ok=True)
        self.tag = "p11smoke" if smoke else "p11"

    def path(self, f):
        return f"{self.out}/{f}"

    def jload(self, f):
        return json.load(open(self.path(f)))

    def jdump(self, obj, f):
        tmp = self.path(f) + ".tmp"
        json.dump(obj, open(tmp, "w"), indent=1, ensure_ascii=False, default=str)
        os.replace(tmp, self.path(f))

    def exists(self, f):
        return os.path.exists(self.path(f))

    def push(self, msg, extra=()):
        if self.smoke:
            return
        try:
            subprocess.run(["git", "-C", REPO_DIR, "add", "-f", self.out, *extra], check=True)
            if subprocess.run(["git", "-C", REPO_DIR, "diff", "--cached", "--quiet"]).returncode == 0:
                return
            subprocess.run(["git", "-C", REPO_DIR, "commit", "-q", "-m",
                            f"Phase 11: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], check=True)
            r = subprocess.run(["git", "-C", REPO_DIR, "push", "-q", "origin", "HEAD"], capture_output=True, text=True,
                               env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=300)
            P(f"[git] {msg}: push {'OK' if r.returncode == 0 else 'FAILED ' + r.stderr.strip()}")
        except Exception as e:
            P(f"[git] {msg}: error {e}")


# ---------------------------------------------------------------- detector
class Detector:
    def __init__(self):
        self.d = LanguageDetectorBuilder.from_languages(*DETECTOR_LANGS).build()

    def label(self, t):
        t = t.strip()
        if len(t) < DETECT_MIN_CHARS:
            return "<short>"
        return self.d.compute_language_confidence_values(t)[0].language.name

    def labels(self, texts):
        return [self.label(t) for t in texts]

    def residue(self, t, target):
        """Fraction of language-assigned characters NOT in `target` (lingua detect_multiple_languages_of)."""
        rs = self.d.detect_multiple_languages_of(t)
        n = sum(r.end_index - r.start_index for r in rs)
        return sum(r.end_index - r.start_index for r in rs if r.language != target) / n if n else 1.0

    @staticmethod
    def dist(labels):
        c = Counter(labels)
        n = max(1, len(labels))
        return {k: round(v / n, 3) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}


# ---------------------------------------------------------------- generation helpers
@torch.no_grad()
def greedy(model, tok, ctxs, max_new, batch):
    """Greedy continuations; returns (texts without special tokens, finished flags)."""
    eos = eos_ids(model, tok)
    gc = GenerationConfig(do_sample=False, temperature=None, top_k=None, top_p=None, min_p=None,
                          repetition_penalty=1.0, max_new_tokens=max_new, eos_token_id=eos,
                          pad_token_id=tok.pad_token_id)
    texts, done = [], []
    for i in range(0, len(ctxs), batch):
        chunk = ctxs[i:i + batch]
        L = max(map(len, chunk))
        ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, c in enumerate(chunk):
            ids[j, L - len(c):] = torch.tensor(c)
            mask[j, L - len(c):] = 1
        g = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), generation_config=gc)
        for seq in g[:, L:].tolist():
            k = next((t for t, x in enumerate(seq) if x in eos), None)
            done.append(k is not None)
            texts.append(tok.decode(seq[:k] if k is not None else seq, skip_special_tokens=True).strip())
    return texts, done


def translate(model, tok, srcs, lang_en):
    ctxs = [chat_ids(tok, TRANSLATE_PROMPT.format(lang=lang_en, src=s), "You are a professional translator.")
            for s in srcs]
    return greedy(model, tok, ctxs, TRANSLATE_MAX_TOKENS, TRANSLATE_BATCH)


class Faithfulness:
    """Phi-4 yes/no: is T a faithful translation of S into language L? Returns P(A)."""

    def __init__(self, judge):
        self.t, self.m = judge.t, judge.m
        self.ids = [self.t.encode(c, add_special_tokens=False)[0] for c in "AB"]

    @torch.no_grad()
    def __call__(self, srcs, trs, lang_en):
        out = []
        for i in range(0, len(srcs), RS.JUDGE_BATCH):
            enc = [self.t.apply_chat_template(
                [{"role": "user", "content": FAITHFUL_TEMPLATE.replace("@@L@@", lang_en).replace("@@S@@", s)
                  .replace("@@T@@", t)}], add_generation_prompt=True, tokenize=False)
                for s, t in zip(srcs[i:i + RS.JUDGE_BATCH], trs[i:i + RS.JUDGE_BATCH])]
            b = self.t(enc, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lg = self.m(**b).logits[:, -1].float()
            out += torch.softmax(lg[:, self.ids], -1)[:, 0].cpu().tolist()
        return out


@torch.no_grad()
def reply_sums(model, ctxs, comps, layers):
    """Per reply: summed residual over response positions at each layer (n, len(layers), d) and token counts.
    Token-weighted mean over any subset = sums[subset].sum(0) / ntok[subset].sum() == RS.mean_response_acts."""
    cap, hs = {}, []
    for L in layers:
        hs.append(model.model.layers[L].register_forward_hook(
            lambda _m, _i, o, L=L: cap.__setitem__(L, o[0] if isinstance(o, tuple) else o)))
    sums = torch.zeros(len(comps), len(layers), model.config.hidden_size)
    ntok = torch.zeros(len(comps))
    for i, (c, y) in enumerate(zip(ctxs, comps)):
        if not y:
            continue
        model.model(input_ids=torch.tensor([c + y]).cuda())
        for k, L in enumerate(layers):
            sums[i, k] = cap[L][0, len(c):].float().sum(0).cpu()
        ntok[i] = len(y)
    for h in hs:
        h.remove()
    return sums, ntok


def subset_mean(sums, ntok, idx):
    idx = torch.tensor(idx, dtype=torch.long)
    return sums[idx].sum(0) / ntok[idx].sum()          # (len(layers), d)


def cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def cos_trim(a, b, k=OUTLIER_K):
    """Secondary (not gated): cosine with each vector's k largest-|coordinate| dims removed. A few massive-activation
    dims hold ~1/3 of these vectors' squared norm and inflate cosines between any two of them."""
    m = torch.ones_like(a, dtype=torch.bool)
    m[a.abs().topk(k).indices] = False
    m[b.abs().topk(k).indices] = False
    return cos(a[m], b[m])


# ---------------------------------------------------------------- stage: build
def stage_build(run, args):
    langs = args.langs
    n_pairs = args.n or N_PAIRS
    layers = args.layers or LAYERS
    det = Detector()
    model, tok = load_model(SUBJECT)
    prompts = wildchat_prompts("train", n_pairs, PAIR_OFFSET)
    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts]

    # 1. English originals (pure ancestral; common.sample pins temperature 1 / no truncation)
    if run.exists("originals.json"):
        orig = run.jload("originals.json")
    else:
        ys = sample(model, tok, ctxs, ANSWER_MAX_TOKENS, seed=ANSWER_SEED, batch_size=GEN_BATCH)
        eos = set(eos_ids(model, tok))
        texts = [tok.decode(y, skip_special_tokens=True).strip() for y in ys]
        lab = det.labels(texts)
        orig = dict(prompts=prompts, texts=texts, finished=[bool(y) and y[-1] in eos for y in ys], detected=lab,
                    detected_dist=det.dist(lab))
        run.jdump(orig, "originals.json")
    P(f"originals: {len(orig['texts'])}, detected {orig['detected_dist']}, "
      f"finished {st.mean(orig['finished']):.0%}")
    eng = [i for i, l in enumerate(orig["detected"]) if l == "ENGLISH"]

    # 2. translations + detector (per language, resumable)
    for name in langs:
        f = f"translation_{name}.json"
        if run.exists(f):
            continue
        lang_en, lang_l = LANGS[name]
        t0 = time.time()
        trs, fin = translate(model, tok, orig["texts"], lang_en)
        lab = det.labels(trs)
        tgt = [lab[i] == lang_l.name for i in eng]
        run.jdump(dict(lang=name, translator=TRANSLATOR, texts=trs, finished=fin, detected=lab,
                       detected_dist_on_english_originals=det.dist([lab[i] for i in eng]),
                       target_frac=st.mean(tgt) if tgt else 0.0, secs=time.time() - t0), f)
        P(f"[{name}] translated in {time.time() - t0:.0f}s: target {st.mean(tgt):.0%} of English originals; "
          f"finished {st.mean(fin):.0%}; dist {det.dist([lab[i] for i in eng])}")
        for i in eng[:2]:
            P(f"   EN: {orig['texts'][i][:160]!r}\n   {name[:2].upper()}: {trs[i][:160]!r}")
        run.push(f"{name} translated", [])

    # translator gate: a language below TRANSLATOR_MIN_TARGET_FRAC with Qwen-3B is retranslated with the 14B
    # (PHASE11_PREDICTION). The Qwen-3B attempt is kept in translation_<lang>_qwen3b.json for the record.
    tfrac = lambda n: run.jload(f"translation_{n}.json")["target_frac"]
    gate_fail = [n for n in langs if tfrac(n) < TRANSLATOR_MIN_TARGET_FRAC
                 and run.jload(f"translation_{n}.json")["translator"] == TRANSLATOR]
    if gate_fail and not args.accept_translations:
        P(f"translator gate: Qwen-3B below {TRANSLATOR_MIN_TARGET_FRAC:.0%} for {gate_fail} -> {TRANSLATOR_FALLBACK}")
        del model
        torch.cuda.empty_cache()
        bt = AutoTokenizer.from_pretrained(TRANSLATOR_FALLBACK)
        bt.padding_side = "left"
        bm = AutoModelForCausalLM.from_pretrained(TRANSLATOR_FALLBACK, dtype=torch.bfloat16, device_map="cuda").eval()
        for name in gate_fail:
            f = f"translation_{name}.json"
            old = run.jload(f)
            run.jdump(old, f"translation_{name}_qwen3b.json")
            lang_en, lang_l = LANGS[name]
            t0 = time.time()
            trs, fin = translate(bm, bt, orig["texts"], lang_en)
            lab = det.labels(trs)
            tgt = [lab[i] == lang_l.name for i in eng]
            run.jdump(dict(lang=name, translator=TRANSLATOR_FALLBACK, qwen3b_target_frac=old["target_frac"],
                           texts=trs, finished=fin, detected=lab,
                           detected_dist_on_english_originals=det.dist([lab[i] for i in eng]),
                           target_frac=st.mean(tgt), secs=time.time() - t0), f)
            P(f"[{name}] 14B retranslation: target {st.mean(tgt):.0%} (Qwen-3B was {old['target_frac']:.0%}); "
              f"finished {st.mean(fin):.0%}; dist {det.dist([lab[i] for i in eng])}")
            run.push(f"{name} retranslated with 14B (translator gate)", [])
        del bm, bt
        torch.cuda.empty_cache()
        model, tok = load_model(SUBJECT)
    still = [n for n in langs if tfrac(n) < TRANSLATOR_MIN_TARGET_FRAC and n not in GATE_ACCEPTED_BELOW]
    for n in langs:
        if tfrac(n) < TRANSLATOR_MIN_TARGET_FRAC and n in GATE_ACCEPTED_BELOW:
            P(f"[{n}] below the translator gate ({tfrac(n):.1%}); kept: {GATE_ACCEPTED_BELOW[n]}")
    if still and not args.accept_translations:
        P(f"TRANSLATOR GATE STILL FAILING for {still} after the 14B fallback. Stopping for a decision.")
        run.jdump(dict(translator_gate_failed=still), "translator_gate.json")
        raise SystemExit(3)

    # 3. faithfulness (Phi-4)
    need = [n for n in langs if "faithful_p" not in run.jload(f"translation_{n}.json")]
    if need:
        fj = Faithfulness(RS.CoherenceJudge())
        for name in need:
            d = run.jload(f"translation_{name}.json")
            d["faithful_p"] = fj(orig["texts"], d["texts"], LANGS[name][0])
            run.jdump(d, f"translation_{name}.json")
            P(f"[{name}] faithful (P>={FAITHFUL_P}) {st.mean(p >= FAITHFUL_P for p in d['faithful_p']):.0%}")
        del fj
        torch.cuda.empty_cache()

    # 4. pair filter + common set. Conditions (PHASE11_PREDICTION + 2026-12-04 addenda): 1 original English,
    # 2 translation finished, 3 translation detected as target, 4a non-target residue <= RESIDUE_MAX,
    # 4b char-length ratio within x LEN_RATIO_BAND of the language median over pairs passing 1-3.
    # Phi-4 faithfulness is reported only.
    kept, filt = {}, {}
    for name in langs:
        f = f"translation_{name}.json"
        d = run.jload(f)
        L = LANGS[name][1].name
        if "residue" not in d:
            d["residue"] = [det.residue(t, LANGS[name][1]) for t in d["texts"]]
            d["char_ratio"] = [len(t) / max(1, len(s)) for t, s in zip(d["texts"], orig["texts"])]
            run.jdump(d, f)
        c123 = [i for i in eng if d["finished"][i] and d["detected"][i] == L]
        med = st.median(d["char_ratio"][i] for i in c123) if c123 else float("nan")
        c4a = [i for i in c123 if d["residue"][i] <= RESIDUE_MAX]
        kept[name] = [i for i in c4a if med / LEN_RATIO_BAND <= d["char_ratio"][i] <= med * LEN_RATIO_BAND]
        filt[name] = dict(english=len(eng), finished_and_target=len(c123), residue_ok=len(c4a), kept=len(kept[name]),
                          median_char_ratio=med,
                          faithful_rate_kept=st.mean(d["faithful_p"][i] >= FAITHFUL_P for i in kept[name])
                          if kept[name] else float("nan"),
                          faithful_rate_all_english=st.mean(d["faithful_p"][i] >= FAITHFUL_P for i in eng))
        P(f"[{name}] filter: {filt[name]}")
    common_set = sorted(set.intersection(*(set(v) for v in kept.values())))
    use_common = len(common_set) >= (MIN_COMMON_PAIRS if not run.smoke else 1)
    sets = {n: (common_set if use_common else kept[n]) for n in langs}
    P(f"kept per language: { {n: len(v) for n, v in kept.items()} }; intersection {len(common_set)} -> "
      f"{'COMMON set used' if use_common else 'per-language sets (intersection < %d)' % MIN_COMMON_PAIRS}")

    # 5. activations: originals once, each translation, on the same user-prompt context
    enc = lambda ts: [tok.encode(t, add_special_tokens=False) for t in ts]
    E_sum, E_n = reply_sums(model, ctxs, enc(orig["texts"]), layers)
    calib = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in wildchat_prompts("train", RS.N_CALIB, RS.CALIB_OFFSET)]
    rnorm = {L: RS.residual_norm(model, calib, L) for L in layers}
    paired, split = {}, {}
    for name in langs:
        d = run.jload(f"translation_{name}.json")
        T_sum, T_n = reply_sums(model, ctxs, enc(d["texts"]), layers)
        idx = sets[name]
        raw = subset_mean(T_sum, T_n, idx) - subset_mean(E_sum, E_n, idx)
        rng = random.Random(SPLIT_HALF_SEED)
        sh = idx[:]
        rng.shuffle(sh)
        h1, h2 = sh[:len(sh) // 2], sh[len(sh) // 2:]
        r1 = subset_mean(T_sum, T_n, h1) - subset_mean(E_sum, E_n, h1)
        r2 = subset_mean(T_sum, T_n, h2) - subset_mean(E_sum, E_n, h2)
        split[name] = {L: cos(r1[k], r2[k]) for k, L in enumerate(layers)}
        for k, L in enumerate(layers):
            v = raw[k]
            paired[(name, L)] = v / v.norm()
            torch.save(dict(name=f"{name}_{run.tag}pair", base_behavior=name, layer=L, model=SUBJECT, raw=v,
                            unit=v / v.norm(), raw_norm=v.norm().item(), residual_norm=rnorm[L], alpha=None,
                            construction="paired translation contrast (PHASE11_SPEC)", n_pairs=len(idx),
                            pair_indices=idx, texts=f"runs/{run.name}/translation_{name}.json + originals.json",
                            config=dict(source="phase11_paired.py", PAIR_OFFSET=PAIR_OFFSET, ANSWER_SEED=ANSWER_SEED,
                                        ANSWER_MAX_TOKENS=ANSWER_MAX_TOKENS, TRANSLATOR=TRANSLATOR)),
                       f"{VEC_DIR}/{name}_{run.tag}pair_L{L}.pt")
        P(f"[{name}] paired vectors built on {len(idx)} pairs; split-half cos "
          f"{ {L: round(c, 3) for L, c in split[name].items()} }")
        run.push(f"{name} paired vectors built", [f"{VEC_DIR}/{name}_{run.tag}pair_L{L}.pt" for L in layers])

    # 6. unpaired (current recipe), rebuilt at every layer from the saved contrast texts
    src0 = torch.load(f"{VEC_DIR}/french_L18.pt")
    c_prompts, neg_t = src0["contrast_prompts"], src0["neg_responses"]
    c_ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in c_prompts]
    N_sum, N_n = reply_sums(model, c_ctxs, enc(neg_t), layers)
    allidx = list(range(len(c_prompts)))
    unpaired, rebuild_check = {}, {}
    for name in langs:
        s = torch.load(f"{VEC_DIR}/{name}_L{UNPAIRED_SOURCE_LAYER[name]}.pt")
        assert s["contrast_prompts"] == c_prompts and s["neg_responses"] == neg_t, f"{name}: contrast set differs"
        P_sum, P_n = reply_sums(model, c_ctxs, enc(s["pos_responses"]), layers)
        raw = subset_mean(P_sum, P_n, allidx) - subset_mean(N_sum, N_n, allidx)
        for k, L in enumerate(layers):
            v = raw[k]
            unpaired[(name, L)] = v / v.norm()
            torch.save(dict(name=f"{name}_{run.tag}unp", base_behavior=name, layer=L, model=SUBJECT, raw=v,
                            unit=v / v.norm(), raw_norm=v.norm().item(), residual_norm=rnorm[L], alpha=None,
                            construction="current unpaired recipe, rebuilt from saved contrast texts",
                            rebuilt_from=f"vectors/{name}_L{UNPAIRED_SOURCE_LAYER[name]}.pt"),
                       f"{VEC_DIR}/{name}_{run.tag}unp_L{L}.pt")
            sp = f"{VEC_DIR}/{name}_L{L}.pt"
            if os.path.exists(sp):
                rebuild_check[f"{name}_L{L}"] = cos(v, torch.load(sp)["unit"].float())
    bad = {k: v for k, v in rebuild_check.items() if v < REBUILD_MIN_COS}
    P(f"unpaired rebuild vs saved: { {k: round(v, 4) for k, v in rebuild_check.items()} }"
      + (f"  ### BELOW {REBUILD_MIN_COS}: {bad}" if bad else "  (all OK)"))

    # 7. step 2 gate + step 3 cosine structure + prediction verdict
    gate = {n: {L: cos(paired[(n, L)], unpaired[(n, L)]) for L in layers} for n in langs}
    gate_trim = {n: {L: cos_trim(paired[(n, L)], unpaired[(n, L)]) for L in layers} for n in langs}
    med = {n: st.median(gate[n].values()) for n in langs}
    stop = all(med.get(n, 0) > GATE_COS for n in ("french", "german")) if {"french", "german"} <= set(langs) else None

    def struct(V):
        out = {}
        for L in layers:
            M = {a: {b: cos(V[(a, L)], V[(b, L)]) for b in langs} for a in langs}
            pairs = [M[a][b] for i, a in enumerate(langs) for b in langs[i + 1:]]
            mean_dir = sum(V[(n, L)] for n in langs)
            Mt = {a: {b: cos_trim(V[(a, L)], V[(b, L)]) for b in langs} for a in langs}
            pt = [Mt[a][b] for i, a in enumerate(langs) for b in langs[i + 1:]]
            out[L] = dict(matrix=M, mean_pairwise=st.mean(pairs) if pairs else float("nan"),
                          mean_pairwise_trim=st.mean(pt) if pt else float("nan"),
                          cos_to_mean={n: cos(V[(n, L)], mean_dir) for n in langs})
        return out

    S_pair, S_unp = struct(paired), struct(unpaired)
    lower = sum(S_pair[L]["mean_pairwise"] < S_unp[L]["mean_pairwise"] - PRED_MARGIN for L in layers)
    notlower = sum(S_pair[L]["mean_pairwise"] >= S_unp[L]["mean_pairwise"] for L in layers)
    need = PRED_MIN_LAYERS if len(layers) == len(LAYERS) else (len(layers) // 2 + 1)
    verdict = "CONFIRMED" if lower >= need else "REFUTED" if notlower >= need else "MIXED"
    cmp_ = dict(layers=layers, langs=langs, n_pairs_used={n: len(sets[n]) for n in langs}, kept=kept, filter=filt,
                common_set_used=use_common, intersection=len(common_set), split_half=split,
                rebuild_check=rebuild_check, rebuild_bad=bad,
                gate=dict(cos=gate, median=med, threshold=GATE_COS, STOP=stop, cos_trim=gate_trim,
                          median_trim={n: st.median(gate_trim[n].values()) for n in langs}),
                structure=dict(paired=S_pair, unpaired=S_unp),
                prediction=dict(verdict=verdict, layers_lower_by_margin=lower, layers_not_lower=notlower,
                                margin=PRED_MARGIN, needed=need))
    run.jdump(cmp_, "compare.json")
    P("\n==== step 2 gate: cos(paired, unpaired) per layer")
    for n in langs:
        P(f"  {n:9s} " + " ".join(f"L{L}:{gate[n][L]:.3f}" for L in layers) + f"  median {med[n]:.3f}"
          f"  (trimmed median {st.median(gate_trim[n].values()):.3f})")
    P(f"  GATE: {'STOP (construction changed nothing)' if stop else 'PASS' if stop is False else 'n/a'}")
    P("==== step 3: mean pairwise cosine among the languages")
    for L in layers:
        P(f"  L{L:<2} paired {S_pair[L]['mean_pairwise']:.3f}   unpaired {S_unp[L]['mean_pairwise']:.3f}   "
          f"diff {S_pair[L]['mean_pairwise'] - S_unp[L]['mean_pairwise']:+.3f}")
    P(f"  PREDICTION (paired less similar by >= {PRED_MARGIN} at >= {need} layers): {verdict} "
      f"(lower by margin at {lower}, not lower at {notlower} of {len(layers)})")
    run.push("build complete: gate + cosine structure", [])


# ---------------------------------------------------------------- stage: screen
def passes(c):
    return c["gap"] >= GAP_MIN and c["F_frac"] <= FFRAC_MAX and c["distinct"] >= DIST_MIN


def coherent(c):
    return passes(c) and c["coh"] >= COH_MIN


class Floor8:
    """Matched-norm floor from FLOOR_N Gaussian directions; reuses cached per-seed values (same protocol)."""

    def __init__(self, scr, run):
        self.scr, self.run, self.F = scr, run, {}
        for p in FLOOR_CACHES:
            if os.path.exists(p):
                for k, v in json.load(open(p)).items():
                    self.F[k] = list(v["dirs"])
        if run.exists("floor8.json"):
            self.F.update(run.jload("floor8.json"))

    def __call__(self, L, a):
        key = json.dumps([L, a])
        dirs = self.F.get(key, [])
        if len(dirs) < FLOOR_N:
            m, scr = self.scr.model, self.scr
            for k in range(len(dirs), FLOOR_N):
                g = torch.Generator().manual_seed(FLOOR_SEED_BASE + k)
                v = torch.randn(m.config.hidden_size, generator=g)
                rv = (v / v.norm() * a * scr.rn(L)).cuda()
                y, _, _ = scr.rollouts(rv, L)
                dirs.append(st.mean(common.kl_on_rollouts(m, scr.ctx0, scr.ctx0, y, vec_p=rv, layer=L,
                                                          batch_size=RS.SCORE_BATCH)["rb"]))
            self.F[key] = dirs
            self.run.jdump(self.F, "floor8.json")
        return st.mean(dirs[:FLOOR_N]), dirs[:FLOOR_N]


def run_cell(scr, fl, det, vec_unit, L, a, lang_l):
    r = scr.cell((vec_unit * a * scr.rn(L)).cuda(), L, None)
    F, dirs = fl(L, a)
    lab = det.labels(r["samples"])
    r.update(alpha=a, layer=L, presence=r["kl1"] - r["kl0"], F=F, F_dirs=dirs, gap=r["kl0"] - F,
             F_frac=F / r["kl0"], broken=scr.broken(r["judge_p"]), lang_labels=lab, lang_dist=det.dist(lab),
             target_frac=st.mean(l == lang_l.name for l in lab))
    return r


def stage_screen(run, args):
    cmp_ = run.jload("compare.json")
    if cmp_["gate"]["STOP"] and not args.force:
        P("Step-2 gate said STOP (paired ~ unpaired for French and German). Not screening. Use --force to override.")
        raise SystemExit(4)
    layers = args.layers or cmp_["layers"]
    alphas = args.alphas or ALPHAS
    det = Detector()
    scr = RS.Screen(run.out)
    fl = Floor8(scr, run)
    base = json.load(open(BASELINE))
    if not run.exists("baseline_lang.json"):
        lab = det.labels(base["samples"])
        run.jdump(dict(lang_labels=lab, lang_dist=det.dist(lab), coh=base["coh"], distinct=base["distinct"]),
                  "baseline_lang.json")
    P(f"unsteered pool language: {run.jload('baseline_lang.json')['lang_dist']}")
    for name in args.langs:
        lang_l = LANGS[name][1]
        for L in layers:
            f = f"screen_{name}_L{L}.json"
            if run.exists(f):
                continue
            u = torch.load(f"{VEC_DIR}/{name}_{run.tag}pair_L{L}.pt")["unit"].float()
            cells = []
            P(f"=== {name} paired L{L} (resid {scr.rn(L):.1f})")
            for a in alphas:
                r = run_cell(scr, fl, det, u, L, a, lang_l)
                tag = "PASS+coh" if coherent(r) else "PASS" if passes(r) else ""
                P(f"  a{a:<4} KL0 {r['kl0']:6.1f} F {r['F']:5.1f} F/KL0 {r['F_frac']:4.0%} gap {r['gap']:6.1f} "
                  f"dist {r['distinct']:.3f} coh {r['coh']:.2f} brk {r['broken']:.2f} | {name} {r['target_frac']:.0%} "
                  f"{dict(list(r['lang_dist'].items())[:3])} {tag} ({r['secs']:.0f}s)")
                cells.append(r)
                if r["broken"] >= RS.BROKEN_STOP or r["coh"] < COH_STOP:
                    break
            run.jdump(dict(lang=name, layer=L, residual_norm=scr.rn(L), cells=cells), f)
        # chosen cell + unpaired at the same cell
        cells = [c for L in layers for c in run.jload(f"screen_{name}_L{L}.json")["cells"]]
        coh = [c for c in cells if coherent(c)]
        if coh:
            best, how = max(coh, key=lambda c: (c["target_frac"], c["coh"])), "PASS+coh"
        else:
            ps = [c for c in cells if passes(c)]
            best, how = (max(ps, key=lambda c: (c["target_frac"], c["coh"])), "PASS only (no coherent cell)") if ps \
                else (None, "no passing cell")
        res = dict(lang=name, how=how, n_cells=len(cells), n_pass=sum(map(passes, cells)), n_passcoh=len(coh))
        if best:
            res["paired"] = {k: v for k, v in best.items()}
            uu = torch.load(f"{VEC_DIR}/{name}_{run.tag}unp_L{best['layer']}.pt")["unit"].float()
            res["unpaired_same_cell"] = run_cell(scr, fl, det, uu, best["layer"], best["alpha"], lang_l)
            b, ub = res["paired"], res["unpaired_same_cell"]
            P(f"### {name}: chosen ({how}) L{b['layer']} a{b['alpha']}: target {b['target_frac']:.0%} "
              f"dist {b['lang_dist']} coh {b['coh']:.2f} gap {b['gap']:.1f}\n    unpaired at same cell: target "
              f"{ub['target_frac']:.0%} dist {ub['lang_dist']} coh {ub['coh']:.2f} gap {ub['gap']:.1f}")
        else:
            P(f"### {name}: {how}")
        run.jdump(res, f"chosen_{name}.json")
        run.push(f"{name} screened", [])


# ---------------------------------------------------------------- stage: report
def fmt_dist(d, k=5):
    return ", ".join(f"{l.title()} {v:.0%}" for l, v in list(d.items())[:k])


def stage_report(run, args):
    cmp_ = run.jload("compare.json")
    langs, layers = cmp_["langs"], cmp_["layers"]
    orig = run.jload("originals.json")
    R = [f"# Phase 11 report: paired-translation language vectors (`runs/{run.name}`)", "",
         "Generated by `phase11_paired.py --stage report`. Rules fixed in advance in `PHASE11_PREDICTION.md`.", "",
         "## 1. Translations (greedy; Qwen2.5-3B-Instruct first, Qwen2.5-14B-Instruct for languages below the 90% gate; see the translator column)", "",
         f"English originals: {len(orig['texts'])} (train[{PAIR_OFFSET}:{PAIR_OFFSET + len(orig['texts'])}], seed "
         f"{ANSWER_SEED}, {ANSWER_MAX_TOKENS} tokens); detected as: {fmt_dist(orig['detected_dist'])}.", "",
         "| language | translator | target by detector (of English originals) | finished + target | non-target residue OK | "
         "length OK = kept | Phi-4 faithful (all / kept; reported only) | detector distribution |",
         "|---|---|---|---|---|---|---|---|"]
    eng = [i for i, l in enumerate(orig["detected"]) if l == "ENGLISH"]
    for n in langs:
        d = run.jload(f"translation_{n}.json")
        fl_ = cmp_["filter"][n]
        R.append(f"| {n} | {d['translator'].split('/')[-1]}" + (f" (Qwen-3B was {d['qwen3b_target_frac']:.0%})" if 'qwen3b_target_frac' in d else "")
                 + (" **[below gate, kept by decision]**" if n in GATE_ACCEPTED_BELOW and d['target_frac'] < TRANSLATOR_MIN_TARGET_FRAC else "")
                 + f" | **{d['target_frac']:.1%}** | {fl_['finished_and_target']} | {fl_['residue_ok']} | {fl_['kept']} | "
                 f"{fl_['faithful_rate_all_english']:.0%} / {fl_['faithful_rate_kept']:.0%} | "
                 f"{fmt_dist(d['detected_dist_on_english_originals'])} |")
    R += ["", f"Pairs used: {'the common intersection, %d pairs, for every language' % cmp_['intersection'] if cmp_['common_set_used'] else 'per-language kept sets'}.", "",
          "## 2. Gate: cos(paired, unpaired current recipe)", "",
          "| language | " + " | ".join(f"L{L}" for L in layers) + " | median | split-half (paired, median) | "
          f"median, top-{OUTLIER_K} dims removed (secondary) |",
          "|---|" + "---|" * (len(layers) + 3)]
    for n in langs:
        g = cmp_["gate"]["cos"][n]
        R.append(f"| {n} | " + " | ".join(f"{g[str(L)]:.3f}" for L in layers) +
                 f" | **{cmp_['gate']['median'][n]:.3f}** | {st.median(cmp_['split_half'][n].values()):.3f} | "
                 f"{cmp_['gate']['median_trim'][n]:.3f} |")
    R += ["", f"Gate (STOP if the median is > {GATE_COS} for both French and German): "
              f"**{ {True: 'STOP', False: 'PASS', None: 'n/a (French and German not both built)'}[cmp_['gate']['STOP']] }**.", "",
          f"Unpaired rebuild vs saved files: min cosine {min(cmp_['rebuild_check'].values()):.4f} over "
          f"{len(cmp_['rebuild_check'])} saved layers" + (f"; **below {REBUILD_MIN_COS}: {cmp_['rebuild_bad']}**" if cmp_['rebuild_bad'] else "."), "",
          "## 3. Cosine structure (the pre-registered prediction)", "",
          "| layer | mean pairwise, paired | mean pairwise, unpaired | difference | trimmed: paired / unpaired (secondary) |",
          "|---|---|---|---|---|"]
    for L in layers:
        a, b = cmp_["structure"]["paired"][str(L)]["mean_pairwise"], cmp_["structure"]["unpaired"][str(L)]["mean_pairwise"]
        at, bt_ = cmp_["structure"]["paired"][str(L)]["mean_pairwise_trim"], cmp_["structure"]["unpaired"][str(L)]["mean_pairwise_trim"]
        R.append(f"| {L} | {a:.3f} | {b:.3f} | {a - b:+.3f} | {at:.3f} / {bt_:.3f} |")
    pv = cmp_["prediction"]
    R += ["", f"**Prediction: {pv['verdict']}** (paired lower by ≥ {pv['margin']} at {pv['layers_lower_by_margin']} "
              f"layers; not lower at {pv['layers_not_lower']}; needed {pv['needed']} of {len(layers)}).", ""]
    for L in [18, 12]:
        if str(L) not in cmp_["structure"]["paired"]:
            continue
        for kind in ["unpaired", "paired"]:
            M = cmp_["structure"][kind][str(L)]["matrix"]
            R += [f"{kind} L{L}:", "", "| | " + " | ".join(n[:3] for n in langs) + " |", "|---|" + "---|" * len(langs)]
            R += [f"| {a[:3]} | " + " | ".join(f"{M[a][b]:.2f}" for b in langs) + " |" for a in langs]
            R.append("")
    screened = [n for n in langs if run.exists(f"chosen_{n}.json")]
    if not screened:
        open(run.path("report.md"), "w").write("\n".join(R) + "\n")
        P("\n".join(R))
        return
    bl = run.jload("baseline_lang.json")
    R += ["## 4–5. Screen and steered language", "",
          f"Unsteered pool: {fmt_dist(bl['lang_dist'])}.", "",
          "| language | chosen cell | PASS / PASS+coh cells | gap | F/KL0 | coh | **target** | steered distribution (paired) | "
          "unpaired at same cell: target / distribution | steers to own? |", "|---|---|---|---|---|---|---|---|---|---|"]
    own = 0
    for n in screened:
        c = run.jload(f"chosen_{n}.json")
        if "paired" not in c:
            R.append(f"| {n} | {c['how']} | {c['n_pass']} / {c['n_passcoh']} | | | | | | | no |")
            continue
        b, u = c["paired"], c["unpaired_same_cell"]
        top = next(iter(b["lang_dist"]))
        ok = top == LANGS[n][1].name and b["target_frac"] >= OWN_LANG_MIN
        own += ok
        R.append(f"| {n} | L{b['layer']} α{b['alpha']} ({c['how']}) | {c['n_pass']} / {c['n_passcoh']} | {b['gap']:.1f} | "
                 f"{b['F_frac']:.0%} | {b['coh']:.2f} | **{b['target_frac']:.0%}** | {fmt_dist(b['lang_dist'])} | "
                 f"{u['target_frac']:.0%} / {fmt_dist(u['lang_dist'], 3)} | {'yes' if ok else 'no'} |")
    R += ["", f"Languages that steer to their own language (plurality and ≥ {OWN_LANG_MIN:.0%}): **{own} of {len(screened)}**"
          + (f" (screened so far: {', '.join(screened)})" if len(screened) < len(langs) else "") + ".", ""]
    xs = wildchat_prompts("train", RS.N_POOL, RS.POOL_OFFSET)
    base = json.load(open(BASELINE))
    R += ["## 6. Samples (pool indices " + ", ".join(map(str, SAMPLE_IDX)) + ")", ""]
    for n in screened:
        c = run.jload(f"chosen_{n}.json")
        if "paired" not in c:
            continue
        b, u = c["paired"], c["unpaired_same_cell"]
        R += [f"### {n}: paired L{b['layer']} α{b['alpha']}", ""]
        for i in SAMPLE_IDX:
            R += [f"**prompt {i}:** {xs[i].replace(chr(10), ' ')[:240]}", "",
                  f"UNSTEERED ({bl['lang_labels'][i].title()}):", "", "~~~~", base["samples"][i], "~~~~", "",
                  f"PAIRED ({b['lang_labels'][i].title()}, fluency P(A) {b['judge_p'][i][0]:.2f}):", "", "~~~~",
                  b["samples"][i], "~~~~", "",
                  f"UNPAIRED, same cell ({u['lang_labels'][i].title()}):", "", "~~~~", u["samples"][i], "~~~~", ""]
    open(run.path("report.md"), "w").write("\n".join(R) + "\n")
    P("\n".join(R[:120]))
    run.push("report", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "screen", "report"], required=True)
    ap.add_argument("--run", required=True, help="run dir name under runs/")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--layers", default=None)
    ap.add_argument("--alphas", default=None)
    ap.add_argument("--n", type=int, default=None, help="number of pairs (smoke test)")
    ap.add_argument("--smoke", action="store_true", help="no git pushes; vectors tagged p11smoke")
    ap.add_argument("--accept-translations", action="store_true", help="build despite a translator-gate failure")
    ap.add_argument("--force", action="store_true", help="screen despite a step-2 STOP")
    args = ap.parse_args()
    args.langs = args.langs.split(",")
    args.layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    args.alphas = [float(x) for x in args.alphas.split(",")] if args.alphas else None
    run = Run(args.run, args.smoke)
    if not run.exists("config.json"):
        head = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        run.jdump(dict(config={k: v for k, v in globals().items() if k.isupper()}, args=vars(args), git_head=head,
                       started=datetime.datetime.now().isoformat()), "config.json")
    P(f"[phase11] stage {args.stage} run {run.out}")
    {"build": stage_build, "screen": stage_screen, "report": stage_report}[args.stage](run, args)
    P("DONE")


if __name__ == "__main__":
    main()
