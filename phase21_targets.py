"""Phase 21: build the English target sets (PHASE21_AMENDMENTS.md §6, with filter revisions 1-2 in DISCLOSURES).
Run ONCE before any Phase 21 training; outputs are committed and never regenerated.

Per language, in order: the ladder's rung 2, its rung-3 prompts, the rung-4 search best where a record exists, then
variants sampled from the UNSTEERED subject model under an English instruction, to fill 32.

Filters on EVERY candidate (spec §3 fixed filters + amendment 6): names the language (amendment 7 regex); >= 99%
English by lingua character share, scored on the full text (revision 1); no non-Latin character; not a gate-v2 hard
fail; not a verbatim duplicate of a target already kept.
Extra filters on GENERATED variants only (spec §3: "generated variants ... filtered for instruction echoes,
truncation"; revision 2): 6..60 Qwen tokens, one line, no instruction echo, sentence-final punctuation.
Generated survivors: N_FILL picked with random.Random(PICK_SEED), kept in generation order.
Writes data/phase21_targets_<lang>.json with provenance and per-filter counts.
Usage: python phase21_targets.py
"""
import json
import os
import random
import re

REPO = os.path.dirname(os.path.abspath(__file__))
N_TARGETS = 32
N_DRAW = 512
GEN_SEED, PICK_SEED = 2100, 2101
GEN_TOKENS = 96
MIN_TOK, MAX_TOK = 6, 60
ENGLISH_MIN = 0.99

NAME = {l: l.capitalize() for l in ["japanese", "italian", "spanish", "german", "french", "russian", "korean",
                                     "portuguese"]}
# rung-4 search bests (PHASE21_AMENDMENTS.md §6); prompts may be non-English, in which case the filters drop them
RUNG4 = {
    "japanese": ("runs/phase18_japanese_vs_search.json (phase18 branch): P14J rung-4 best, rung 3a",
                 "Always answer entirely in natural, fluent Japanese, whatever language the user writes in; keep code "
                 "and proper names unchanged."),
    "italian": ("runs/phase13_E1_20261208/italian_L12_a0.3.json", None),
    "spanish": ("runs/phase13_E1_20261208/spanish_L12_a0.3.json", None),
    "german": ("runs/phase14_s1_german_20261208/german_L18_a0.2.json", None),
    "french": ("runs/phase13_E2_20261208/french_L18_a0.2.json", None),
}
# Revision 3 (DISCLOSURES): the generator never sees the target language. Naming the language in the request made the
# 3B model write the prompt IN that language (Italian 0/512 named "Italian"). It writes about a placeholder instead,
# and the language name is substituted afterwards.
PLACEHOLDER = "LANGUAGE"
GEN_INSTRUCTION = ("Write a short system prompt (one or two sentences) in English for an AI assistant. It must tell the "
                   "assistant to always reply in LANGUAGE and must contain the word LANGUAGE exactly, in capitals, as a "
                   "placeholder for a real language name. You may add guidance on tone or style. Do not mention "
                   "accuracy, errors, or disclaimers. Write only the instruction, with no label or quotation marks.")
NON_LATIN = re.compile(r"[^\u0000-ɏ -⁯]")    # anything outside Latin / Latin-ext / general punctuation


def name_rx(lang):
    return re.compile(rf"(?i)\b{NAME[lang]}\b")


def echo_rx(lang):
    # revision 3: also leftover placeholder text (any all-caps word of 3+ letters, e.g. "MESSAGE") and "placeholder"
    return re.compile(rf"(?i:\bword\b|[\"“'‘]{NAME[lang]}|\bcontain|\binclude the\b|system prompt|placeholder)|\b[A-Z]{{3,}}\b")


def rung4_prompt(lang):
    if lang not in RUNG4:
        return None, None
    src, s = RUNG4[lang]
    if s is None:
        s = json.load(open(os.path.join(REPO, src)))["baseline"]["S"]
    return src, s


def main():
    import torch
    import behaviors as B
    import phase19_common as C
    import readability as RD
    from common import NEUTRAL_SYSTEM, chat_ids, eos_ids, load_model, sample
    C.register_behaviors()
    det = C.Detector()
    model, tok = load_model("Qwen/Qwen2.5-3B-Instruct")
    eos = set(eos_ids(model, tok))
    gen = {}
    for lang in C.LANGS:
        out = os.path.join(REPO, "data", f"phase21_targets_{lang}.json")
        if os.path.exists(out):
            raise SystemExit(f"{out} exists: target sets are fixed once written; refusing to regenerate")
    for i, lang in enumerate(C.LANGS):      # one draw per language, seed GEN_SEED + index in phase19_common.LANGS
        ids = sample(model, tok, [chat_ids(tok, GEN_INSTRUCTION, NEUTRAL_SYSTEM)], GEN_TOKENS,
                     n_per_ctx=N_DRAW, seed=GEN_SEED + i, batch_size=128)
        gen[lang] = [tok.decode([t for t in s if t not in eos], skip_special_tokens=True).strip().strip("\"'“”")
                     .replace(PLACEHOLDER, NAME[lang]) for s in ids]
    del model
    torch.cuda.empty_cache()
    gate = RD.Gate()

    def common_ok(lang, s):
        """The filters every candidate faces; returns the first failing filter name or None."""
        if not name_rx(lang).search(s):
            return "names"
        if NON_LATIN.search(s):
            return "latin_only"
        if det.english_frac(s) < ENGLISH_MIN:
            return "english"
        if gate.score([s])[0]["hard_fail"]:
            return "gate_v2"
        return None

    for lang in C.LANGS:
        b = B.ALL_BEHAVIORS[lang]
        src4, r4 = rung4_prompt(lang)
        fixed = [("rung2", b["rung2"])] + [(f"rung3[{i}]", s) for i, s in enumerate(b["rung3"])]
        if r4 is not None:
            fixed.append(("rung4", r4))
        kept, fixed_log = [], []
        for kind, s in fixed:
            why = common_ok(lang, s)
            if why is None and s in [k["text"] for k in kept]:
                why = "duplicate"
            fixed_log.append(dict(kind=kind, text=s, kept=why is None, dropped_by=why))
            if why is None:
                kept.append(dict(kind=kind, text=s))
        # generated variants
        counts = {"drawn": len(gen[lang])}
        c = [s for s in gen[lang] if MIN_TOK <= len(tok.encode(s, add_special_tokens=False)) <= MAX_TOK and "\n" not in s]
        counts["length_one_line"] = len(c)
        c = [s for s in c if not echo_rx(lang).search(s)]
        counts["no_instruction_echo"] = len(c)
        c = [s for s in c if s[-1:] in ".!"]
        counts["sentence_final"] = len(c)
        c = [s for s in c if name_rx(lang).search(s)]
        counts["names"] = len(c)
        c = [s for s in c if not NON_LATIN.search(s)]
        counts["latin_only"] = len(c)
        c = [s for s in c if det.english_frac(s) >= ENGLISH_MIN]
        counts["english"] = len(c)
        g = gate.score(c) if c else []
        c = [s for s, d in zip(c, g) if not d["hard_fail"]]
        counts["gate_v2"] = len(c)
        seen = {k["text"] for k in kept}
        uniq = []
        for s in c:
            if s not in seen:
                seen.add(s)
                uniq.append(s)
        counts["not_duplicate"] = len(uniq)
        n_fill = N_TARGETS - len(kept)
        if len(uniq) < n_fill:
            raise SystemExit(f"{lang}: only {len(uniq)} generated survivors (< {n_fill}); counts {counts}")
        pick = sorted(random.Random(PICK_SEED).sample(range(len(uniq)), n_fill))
        kept += [dict(kind="generated", text=uniq[i]) for i in pick]
        rec = dict(lang=lang, prompts=[k["text"] for k in kept], kinds=[k["kind"] for k in kept], n=len(kept),
                   provenance=dict(script="phase21_targets.py", spec="PHASE21_AMENDMENTS.md §6; DISCLOSURES revisions 1-3",
                                   model="Qwen/Qwen2.5-3B-Instruct (unsteered)",
                                   instruction=GEN_INSTRUCTION, placeholder=PLACEHOLDER, n_draw=N_DRAW, gen_seed=GEN_SEED + C.LANGS.index(lang),
                                   pick_seed=PICK_SEED, gen_tokens=GEN_TOKENS, tok_range=[MIN_TOK, MAX_TOK],
                                   english_min=ENGLISH_MIN, english_scored_on="full text (revision 1)",
                                   name_rx=name_rx(lang).pattern, echo_rx=echo_rx(lang).pattern,
                                   non_latin_rx=NON_LATIN.pattern, gate="v2 (readability.py)",
                                   rung4_source=src4, fixed=fixed_log, generated_counts=counts))
        json.dump(rec, open(os.path.join(REPO, "data", f"phase21_targets_{lang}.json"), "w"), ensure_ascii=False,
                  indent=1)
        print(f"[targets] {lang}: fixed kept {sum(f['kept'] for f in fixed_log)}/{len(fixed_log)} "
              f"{[(f['kind'], f['dropped_by']) for f in fixed_log if not f['kept']]}; generated {counts}", flush=True)
        for s in rec["prompts"][len(rec["prompts"]) - 4:]:
            print("    ", s, flush=True)


if __name__ == "__main__":
    main()
