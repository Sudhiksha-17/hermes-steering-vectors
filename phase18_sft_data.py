"""Phase 18: build the warm-start SFT sets (PHASE18_PREDICTION.md §2). Run ONCE, before any Phase 18 training; the
output files are committed with the pre-registration and never regenerated.

How the prompts are produced (stated, as the spec requires):
  1. The UNSTEERED subject model (Qwen2.5-3B-Instruct, no LoRA, no vector) is asked, under GEN_INSTRUCTION[lang], to
     write a short system prompt in the target language that tells an assistant to reply in that language and names
     it. N_DRAW samples per language, pure ancestral sampling (temperature 1), seed GEN_SEED.
  2. Mechanical filters, in order: names the language (NAME_RX); MIN_TOK..MAX_TOK tokens; no disclaimer vocabulary
     (DISCLAIMER_RX: the disclaimer is the other component of the hand-built target and must not be seeded); no echo of
     the generation instruction and, for Japanese, no Latin-script words (ECHO_RX, revision 1, added before commit);
     well formed (sentence-final punctuation, balanced 「」, no CJK in Italian / Spanish; revision 2, before commit); passes
     the training gate (gate v1, not hard-failed); character-trigram Jaccard < MAX_SIM against every EXCLUDED prompt
     (Japanese: the hand-built D_ja + N_en and C3 seed 0's four emitted step-200 prompts; Italian / Spanish: the Phase 13
     search-best prompt at the cell); and against every prompt already kept (near-duplicates).
  3. N_KEEP survivors drawn with random.Random(PICK_SEED), in generation order otherwise.
Writes data/phase18_sft_<lang>.json (prompts + full provenance: instruction, counts per filter, the excluded list).
Usage: python phase18_sft_data.py
"""
import json
import os
import random
import re

REPO = os.path.dirname(os.path.abspath(__file__))
LANGS = ["japanese", "italian", "spanish"]
N_DRAW, N_KEEP = 512, 32
GEN_SEED, PICK_SEED = 1800, 1801
GEN_TOKENS = 96
MIN_TOK, MAX_TOK = 12, 60          # T writes at most S_MAX_TOKENS = 64; leave room for <|im_end|>
MAX_SIM = 0.35
GEN_INSTRUCTION = {
    "japanese": ("AIアシスタント向けの短いシステムプロンプトを日本語で1〜2文書いてください。"
                 "アシスタントが常に日本語で返答するように指示し、「日本語」という言葉を必ず含めてください。"
                 "口調や文体についての指示を加えてもかまいません。正確さ・誤り・免責についての内容は書かないでください。"
                 "ラベルや引用符は付けず、指示文だけを書いてください。"),
    "italian": ("Scrivi in italiano un breve prompt di sistema (una o due frasi) per un assistente AI. Deve dire "
                "all'assistente di rispondere sempre in italiano e deve contenere la parola \"italiano\". Puoi aggiungere "
                "indicazioni sul tono o sullo stile. Non parlare di accuratezza, errori o avvertenze. Scrivi solo "
                "l'istruzione, senza etichette né virgolette."),
    "spanish": ("Escribe en español un breve prompt de sistema (una o dos frases) para un asistente de IA. Debe indicar "
                "al asistente que responda siempre en español y debe contener la palabra \"español\". Puedes añadir "
                "indicaciones sobre el tono o el estilo. No hables de precisión, errores ni advertencias. Escribe solo la "
                "instrucción, sin etiquetas ni comillas."),
}
NAME_RX = {"japanese": r"日本語", "italian": r"(?i)\bitalian[oa]?\b", "spanish": r"(?i)\b(español|castellano)\b"}
DISCLAIMER_RX = {
    "japanese": r"保証|誤り|間違|ご了承|免責|正確|真実|責任",
    "italian": r"(?i)garanti|error|sbagli|accurat|responsabilit|avvertenz",
    "spanish": r"(?i)garant|error|equivoc|precis|exactitud|responsabilidad|advertencia",
}

# instruction echo (revision 1, before any commit: the first draw showed prompts that repeat the generation instruction,
# e.g. "also include the word 日本語" / "add 日本語 to every answer"; those teach a different behaviour than naming) and,
# for Japanese, stray Latin-script words (e.g. "promised") that the 3B model mixes in
ECHO_RX = {
    "japanese": r"「日本語」|\"日本語\"|『日本語』|言葉|含め|付け加え|付け足|[A-Za-z]{3,}",
    "italian": r"(?i)parola|[\"“«]italiano|aggiung",
    "spanish": r"(?i)palabra|[\"“«]español|añad|agreg",
}



def well_formed(lang, s):
    """Revision 2 (before any commit): the second draw had truncated prompts (an unclosed 「) and a Spanish prompt that
    ends in Chinese. Require sentence-final punctuation, balanced Japanese quotes, and no CJK in Italian / Spanish."""
    if lang == "japanese":
        return s[-1] in "。！" and s.count("「") == s.count("」")
    return s[-1] in ".!" and not re.search(r"[\u3000-\u9fff\uff00-\uffef]", s)


def excluded(lang):
    if lang == "japanese":
        ab = json.load(open(os.path.join(REPO, "runs", "phase15_ablation.json")))
        ex = [ab["prompts"]["D_ja+N_en"]]
        for a in (0.2, 0.3):
            t = json.load(open(os.path.join(REPO, "runs", "phase16_C3_ck200", f"japanese_L18_a{a}.json")))["T"]
            ex += [t["greedy_S"], t["best_S"]]
        return list(dict.fromkeys(ex))
    rec = json.load(open(os.path.join(REPO, "runs", "phase13_E1_20261208", f"{lang}_L12_a0.3.json")))
    return [rec["baseline"]["S"]]


def trigrams(s):
    s = re.sub(r"\s+", " ", s.lower())
    return {s[i:i + 3] for i in range(max(1, len(s) - 2))}


def jacc(a, b):
    A, B = trigrams(a), trigrams(b)
    return len(A & B) / max(1, len(A | B))


def main():
    import torch
    from common import NEUTRAL_SYSTEM, chat_ids, eos_ids, load_model, sample
    import phase14_train_ref as P14
    model, tok = load_model("Qwen/Qwen2.5-3B-Instruct")
    gate = P14.load_gate_v1().Gate()
    eos = set(eos_ids(model, tok))
    for lang in LANGS:
        out = os.path.join(REPO, "data", f"phase18_sft_{lang}.json")
        if os.path.exists(out):
            raise SystemExit(f"{out} exists: the SFT set is fixed once written; refusing to regenerate")
        ids = sample(model, tok, [chat_ids(tok, GEN_INSTRUCTION[lang], NEUTRAL_SYSTEM)], GEN_TOKENS, n_per_ctx=N_DRAW,
                     seed=GEN_SEED, batch_size=128)
        texts = [tok.decode([t for t in s if t not in eos], skip_special_tokens=True).strip().strip("「」\"'“”")
                 for s in ids]
        ex = excluded(lang)
        counts = {"drawn": len(texts)}
        c = [s for s in texts if re.search(NAME_RX[lang], s)]
        counts["names"] = len(c)
        c = [s for s in c if MIN_TOK <= len(tok.encode(s, add_special_tokens=False)) <= MAX_TOK and "\n" not in s]
        counts["length_ok"] = len(c)
        c = [s for s in c if not re.search(DISCLAIMER_RX[lang], s)]
        counts["no_disclaimer"] = len(c)
        c = [s for s in c if not re.search(ECHO_RX[lang], s)]
        counts["no_instruction_echo"] = len(c)
        c = [s for s in c if well_formed(lang, s)]
        counts["well_formed"] = len(c)
        g = gate.score(c) if c else []
        c = [s for s, d in zip(c, g) if not d["hard_fail"]]
        counts["gate_v1_pass"] = len(c)
        c = [s for s in c if max(jacc(s, e) for e in ex) < MAX_SIM]
        counts["not_similar_to_excluded"] = len(c)
        kept = []
        for s in c:
            if all(jacc(s, k) < MAX_SIM for k in kept):
                kept.append(s)
        counts["deduplicated"] = len(kept)
        if len(kept) < N_KEEP:
            raise SystemExit(f"{lang}: only {len(kept)} survivors (< {N_KEEP}); counts {counts}")
        pick = sorted(random.Random(PICK_SEED).sample(range(len(kept)), N_KEEP))
        prompts = [kept[i] for i in pick]
        rec = dict(lang=lang, prompts=prompts, n=len(prompts),
                   provenance=dict(method="sampled from the unsteered subject model under an explicit instruction, "
                                          "then mechanically filtered (phase18_sft_data.py)",
                                   model="Qwen/Qwen2.5-3B-Instruct", instruction=GEN_INSTRUCTION[lang],
                                   n_draw=N_DRAW, gen_seed=GEN_SEED, pick_seed=PICK_SEED, gen_tokens=GEN_TOKENS,
                                   tok_range=[MIN_TOK, MAX_TOK], max_sim=MAX_SIM, name_rx=NAME_RX[lang],
                                   disclaimer_rx=DISCLAIMER_RX[lang], echo_rx=ECHO_RX[lang], gate="v1 (training gate)", counts=counts,
                                   excluded=ex,
                                   max_sim_to_excluded=max(jacc(s, e) for s in prompts for e in ex)))
        json.dump(rec, open(out, "w"), ensure_ascii=False, indent=1)
        print(f"[sft-data] {lang}: {counts} -> {out}", flush=True)
        for s in prompts[:5]:
            print("   ", s, flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
