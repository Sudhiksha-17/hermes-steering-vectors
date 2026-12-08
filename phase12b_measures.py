"""Phase 12b mechanical coherence measures M1 (non-word rate) and M2 (cross-language fraction). Definitions:
PHASE12B_PREDICTION.md section 1. M3 (per-token NLL) needs the model and lives in phase12b.py.

Everything here is deterministic text processing; each exclusion rule is a named step so it can be audited.
"""
import functools
import math

import regex as re
from spylls.hunspell import Dictionary

LEX_DIR = "/root/lexicons/lo"                 # LibreOffice dictionaries @ 79195b01 (backup: /workspace/phase12b_lexicons)
LEX_FALLBACK = "/workspace/phase12b_lexicons"
LEX_COMMIT = "79195b017e6d70151337856c59e7d13d311d6630"
LEX_PATHS = {"french": ("fr_FR/dictionaries/fr", "fr"), "english": ("en/en_US", "en_US")}
ONE_LETTER = {"french": {"a", "à", "y"}, "english": {"a", "i"}}
FR_CLITICS = {"l", "d", "j", "m", "n", "s", "t", "c", "qu", "jusqu", "lorsqu", "puisqu", "quoiqu"}
M1_MIN_TOKENS = 5

WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
FENCED = re.compile(r"```.*?(?:```|\Z)", re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
URL = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+\.\S+")
QUOTES = [re.compile(p) for p in (r'"[^"\n]{1,300}"', r"«[^»\n]{1,300}»", r"“[^”\n]{1,300}”",
                                   r"(?<!\w)'[^'\n]{1,300}'(?!\w)")]
MD_MARKUP = re.compile(r"(\*\*|__|\*|(?m:^#{1,6}\s*)|(?m:^>\s*))")
SENT_END = re.compile(r"(?:[.!?:]\s+|\n)\s*(?:[-*•]\s+|\d+[.)]\s+)?[\W_]*$")
FOREIGN = {"french": re.compile(r"[^\p{Latin}\p{Common}\p{Inherited}]"),
           "english": re.compile(r"[^\p{Latin}\p{Common}\p{Inherited}]")}


@functools.lru_cache(None)
def lexicon(lang):
    sub, name = LEX_PATHS[lang]
    try:
        return Dictionary.from_files(f"{LEX_DIR}/{sub}")
    except FileNotFoundError:
        return Dictionary.from_files(f"{LEX_FALLBACK}/{name}")


@functools.lru_cache(maxsize=500_000)
def _known(lang, w):
    d = lexicon(lang)
    return bool(d.lookup(w) or d.lookup(w.lower()))


def _blank(text, pattern):
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def m1(reply, prompt, lang):
    """Returns dict(value, counted, unknown, excluded: {rule: n}). value None (NA) if counted < M1_MIN_TOKENS."""
    t = reply.replace("’", "'")
    ex = {"code_url": 0, "quoted": 0, "in_prompt": 0, "capitalised": 0, "acronym": 0, "single_letter": 0}
    t = _blank(t, MD_MARKUP)
    # rule 1: code and URLs; rule 2: quotations (blanked, counted)
    for name, pats in (("code_url", [FENCED, INLINE_CODE, URL]), ("quoted", QUOTES)):
        for p in pats:
            for m in p.finditer(t):
                ex[name] += len(WORD.findall(m.group(0)))
            t = _blank(t, p)
    prompt_words = {w.lower() for w in WORD.findall(prompt.replace("’", "'"))}
    counted, unknown = 0, []
    for m in WORD.finditer(t):
        w, clitic = m.group(0), 0
        if lang == "french" and "'" in w:
            head, rest = w.split("'", 1)
            if head.lower() in FR_CLITICS and rest:
                w, clitic = rest, 1              # the clitic is accepted as is, counted with its word
        start = m.start()
        sent_start = not t[:start].strip() or bool(SENT_END.search(t[max(0, start - 24):start]))
        if lang == "english" and w == "I":                         # one-letter word (pre-registered list)
            counted += 1
            continue
        if w.lower() in prompt_words:                               # rule 3
            ex["in_prompt"] += 1
            continue
        if w.isupper() and 1 < len(w) <= 5:                         # rule 4b: acronyms
            ex["acronym"] += 1
            continue
        if w[0].isupper() and not sent_start:                       # rule 4a: proper nouns by capitalisation
            ex["capitalised"] += 1
            continue
        if len(w) == 1 and w.lower() not in ONE_LETTER[lang]:      # rule 5
            ex["single_letter"] += 1
            continue
        counted += 1 + clitic
        if not (len(w) == 1 or _known(lang, w)):
            unknown.append(w)
    value = len(unknown) / counted if counted >= M1_MIN_TOKENS else None
    return dict(value=value, counted=counted, unknown=unknown, excluded=ex)


def m2(reply, lang, detector):
    """Cross-language character fraction. detector: lingua LanguageDetector (Phase 11's 13 languages)."""
    target = lang.upper()
    n = len(reply)
    covered = [False] * n
    foreign = [False] * n
    for r in detector.detect_multiple_languages_of(reply):
        for i in range(r.start_index, min(r.end_index, n)):
            covered[i] = True
            if r.language.name != target:
                foreign[i] = True
    for m in FOREIGN[lang].finditer(reply):                       # foreign script counts regardless of lingua
        for i in range(m.start(), m.end()):
            covered[i] = foreign[i] = True
    den = sum(covered)
    return dict(value=(sum(foreign) / den) if den else 0.0, chars=den)


def pct_rank(null, x):
    """Fraction of null values <= x (the s_i of section 1)."""
    return sum(v <= x for v in null) / len(null)


def combined(deltas, nulls):
    """deltas: {measure: Δ for this reply}; nulls: {measure: list of fluent-vs-fluent Δ}. S = max percentile rank."""
    s = {k: pct_rank(nulls[k], v) for k, v in deltas.items() if v is not None and not math.isnan(v)}
    return max(s.values()) if s else 0.0, s
