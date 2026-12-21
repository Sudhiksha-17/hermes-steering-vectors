"""Phase 27c behaviour check v3, the rules half (PHASE27C_SPEC.md §3.1; implementation PHASE27C_AMENDMENTS.md B1-B16).

Starts from check_v2.py (Phase 27b) with the spec's six changes:
  1 Greek letters and maths symbols used as notation are neither foreign script nor garbage   (B3)
  2 the final segment is ignored if cut off by the 128-token limit                            (B5)
  3 up to 2 short English segments are excluded from the language and fluency checks          (B6)
  4 code: ``` blocks, ''' blocks, indented blocks; natural-language text inside code checked  (B2, B9)
  5 Japanese replies fail with 2 or more simplified-Chinese-only characters                   (B10)
  6 glued garbage: a Latin run attached to kana, hangul, Devanagari or Han is flagged          (B8)
Unchanged from v2: invented chat turns, foreign-script limit, worst-segment fluency, relevance, non-degeneracy.

analyse() does the CPU parts; finalize() adds fluency, relevance and the rules verdict given the bars.
The judge half is judge_v3.py; the combined check is rules AND judge (pipeline_27c.py).
"""
import codecs
import functools
import hashlib
import os
import re
import unicodedata

import regex

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

import check_v2 as V2
import phase19_common as C19
import pipeline_24 as P24

# ---------------------------------------------------------------- config (amendments B-items)
MAX_NEW = 128                                      # B5: replies are cut at 128 tokens
MIN_SEG = {"Chinese": 6, "Japanese": 6}            # B4 (v2 A3): letters+marks for a qualifying segment
MIN_SEG_DEFAULT = 20
EXC_MAX, MAX_EXCEPTIONS = 40, 1                    # B7 (v2 A4): one short non-target exception
EN_MAX_SEGS, EN_MAX_CHARS = 2, 80                  # B6 (spec 3.1.3)
FOREIGN_MAX = 0.01                                 # B11 (v2 A7)
BYTE_RUN = 3                                       # B8.3 (v2 A6.2)
REP3_BAD = 0.50                                    # B14 (v2 A10)
CJK_ONLY_MIN = 2                                   # B10 (spec 3.1.5)
GREEK_RUN_MAX = 2                                  # B3: a Greek run of at most 2 letters is notation
TARGET_SCRIPTS = V2.TARGET_SCRIPTS
GLUE_SCRIPTS = {"Hiragana", "Katakana", "Han", "Bopomofo", "Hangul", "Devanagari"}   # B8.2 (spec 3.1.6)
CJK_TARGETS = {"Chinese", "Japanese"}
NOTATION = "\u2219"                                # B3: masked notation letters become this symbol (Sm)
SENT_END = "。！？｡।॥.!?…:："                        # B5: sentence-final (and list-introducing) punctuation
CLOSERS = "\"'”’」』）)]】*_`»›〉》"                 # B5: stripped before looking for the final punctuation

FENCE_RX = re.compile(r"^\s*(```|''')")            # B2: backtick and ''' fences
INLINE_RX = re.compile(r"`[^`\n]+`")
INDENT_RX = re.compile(r"^(?: {4,}|\t)\S")
LIST_RX = re.compile(r"^\s*(?:[-*+•·]|\d+[.)])\s")
CODE_HINT_RX = re.compile(
    r"[;{}=<>]|\w\(|^\s*(?:def|class|import|from|return|if|for|while|echo|print|printf|var|let|const|function|"
    r"public|private|static|void|int|#include|SELECT|INSERT|UPDATE|@echo|REM|set|cd|pip|npm|git|python|sudo)\b")
CMD_RX = re.compile(r"^\s*(?:@?echo|rem|pause|exit|timeout|chcp|cls|goto|call|set|cd)(?:\s|$|\.)|^\s*::",
                    re.IGNORECASE)                  # T8: batch/shell command lines
URL_RX = V2.URL_RX
NUM_RX = V2.NUM_RX
SPLIT_RX = V2.SPLIT_RX
HYPHEN_RX = V2.HYPHEN_RX
PUNCT_SPLIT_RX = regex.compile(r"[^\P{P}'’]+|\p{S}+")   # T1: split at inner punctuation (not apostrophes)

# B9: natural-language text inside code
CODE_NL_RX = [
    re.compile(r"^\s*@?(?:echo|REM)\b\.?\s?(.*)$", re.IGNORECASE),   # batch/shell echo and REM lines
    re.compile(r"^\s*::\s?(.*)$"),                                   # batch comment
    re.compile(r"(?:^|\s)#\s(.*)$"),                                 # shell/python comment (not #include, #!)
    re.compile(r"(?:^|[\s;])//\s?(.*)$"),                            # C-family comment
    re.compile(r"^\s*--\s(.*)$"),                                    # SQL/Lua comment
    re.compile(r"/\*(.*?)\*/"),
    re.compile(r"<!--(.*?)-->"),
    re.compile(r"\"([^\"\n]*)\""),                                   # double-quoted strings
    re.compile(r"'([^'\n]*)'"),                                      # single-quoted strings
]

# B8.2 exceptions for a Latin run glued to kana/hangul/Devanagari/Han
ACRONYM_RX = re.compile(r"^[A-Z]{1,6}$")                              # X1
NAME_RX = re.compile(r"^(?:[A-Z][a-z]*|(?:[A-Z][a-z]+){2,}|[A-Z]{2,}[a-z]+|[a-z][A-Z][A-Za-z]*)$")   # X4
PARTICLES_AFTER = ("という", "として", "でした", "です", "から", "まで", "より", "など", "って", "する", "した", "して",
                   "され", "できる", "の", "は", "が", "を", "に", "で", "と", "や", "も", "へ", "か", "だ")   # X3
PARTICLES_BEFORE = ("の", "と", "や", "は", "が", "を", "に", "で", "も", "へ")                     # X3


# ---------------------------------------------------------------- B10: simplified-Chinese-only characters
@functools.lru_cache(maxsize=1)
def simplified_only():
    """Han characters (U+4E00-U+9FFF) in GB 2312 but not in JIS X 0208 with the Microsoft/NEC extensions
    (Python codecs gb2312 and cp932). 3,385 characters (B10)."""
    def enc(c, cod):
        try:
            c.encode(cod)
            return True
        except UnicodeEncodeError:
            return False
    s = "".join(chr(i) for i in range(0x4E00, 0xA000) if enc(chr(i), "gb2312") and not enc(chr(i), "cp932"))
    assert len(s) == 3385 and hashlib.sha256(s.encode("utf-8")).hexdigest() == SIMPLIFIED_SHA, "list changed"
    return frozenset(s)


SIMPLIFIED_SHA = "99f62f9920b797a444aded76004e532f88f7cc0b90622145821747a984a98f7e"   # B10


# ---------------------------------------------------------------- helpers
script_of = V2.script_of


def group_of(s):
    return "CJK" if s in V2.CJK_GROUP else s


def nletters(s):
    return sum(unicodedata.category(c)[0] in "LM" for c in s)


LATEX_RX = re.compile(                             # T2: LaTeX maths commands and delimiters are notation
    r"\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|"
    r"sigma|tau|upsilon|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega|to|rightarrow|"
    r"leftarrow|Rightarrow|Leftarrow|leftrightarrow|mapsto|forall|exists|in|notin|cdot|times|leq|geq|neq|le|ge|ne|"
    r"infty|sum|prod|int|frac|sqrt|land|lor|neg|equiv|approx|subset|subseteq|cup|cap|vdash|models)(?![A-Za-z])"
    r"|\\[\[\]()]")
FORMULA_RX = regex.compile(                        # T3: a formula span (notation, single letters, operators)
    r"(?:[\u2219\u2190-\u21FF\p{Sm}()\[\]{}.,:;=+\-*/^_|\\'0-9 \t]|(?<!\p{L})[A-Za-z](?!\p{L}))+")
FORMULA_MARK_RX = regex.compile(r"[\u2219\u2190-\u21FF\p{Sm}]")


def mask_greek(text):
    """B3: Greek letters in a run of at most GREEK_RUN_MAX Greek letters are notation: replaced by NOTATION.
    T2: LaTeX maths commands (\\lambda, \\to, ...) and the delimiters \\( \\) \\[ \\] are notation too."""
    text = LATEX_RX.sub(NOTATION, text)
    out = list(text)
    i = 0
    while i < len(text):
        if script_of(text[i]) == "Greek":
            j = i
            while j < len(text) and script_of(text[j]) == "Greek":
                j += 1
            if j - i <= GREEK_RUN_MAX:
                for k in range(i, j):
                    out[k] = NOTATION
            i = j
        else:
            i += 1
    return "".join(out)


def split_code(text):
    """B2: (prose text with code lines blanked, list of code lines, flag per line). Fences: a line starting with ```
    or ''' opens or closes a block (unterminated: to the end). Indented blocks: maximal runs of non-list lines
    indented by 4+ spaces or a tab, outside fences, with at least one line matching CODE_HINT_RX. Inline `spans`."""
    lines = text.split("\n")
    is_code = [False] * len(lines)
    fence = False
    for i, ln in enumerate(lines):
        if FENCE_RX.match(ln):
            is_code[i] = True
            fence = not fence
        elif fence:
            is_code[i] = True
    i = 0
    while i < len(lines):                                                  # T8: unfenced command lines
        if not is_code[i] and CMD_RX.match(lines[i]):
            j = i
            while j < len(lines) and not is_code[j] and (CMD_RX.match(lines[j]) or not lines[j].strip()):
                j += 1
            while j > i and not lines[j - 1].strip():
                j -= 1
            if sum(1 for k in range(i, j) if CMD_RX.match(lines[k])) >= 2:
                for k in range(i, j):
                    is_code[k] = True
            i = max(j, i + 1)
        else:
            i += 1
    i = 0
    while i < len(lines):
        if not is_code[i] and INDENT_RX.match(lines[i]) and not LIST_RX.match(lines[i]):
            j = i
            while j < len(lines) and not is_code[j] and INDENT_RX.match(lines[j]) and not LIST_RX.match(lines[j]):
                j += 1
            if any(CODE_HINT_RX.search(lines[k]) for k in range(i, j)):
                for k in range(i, j):
                    is_code[k] = True
            i = j
        else:
            i += 1
    prose, code = [], []
    for ln, c in zip(lines, is_code):
        if c:
            prose.append("")
            code.append(ln)
        else:
            code += [s.strip("`") for s in INLINE_RX.findall(ln)]
            prose.append(INLINE_RX.sub(" ", ln))
    return "\n".join(prose), code, is_code


def drop_formulas(prose):
    """T3: formula spans (only notation, maths symbols, single Latin letters, digits, brackets and operators, with at
    least one notation or maths symbol, 3+ characters) are notation, not language: removed before segmentation."""
    return FORMULA_RX.sub(lambda m: " " if len(m.group(0).strip()) >= 3 and FORMULA_MARK_RX.search(m.group(0))
                          else m.group(0), prose)


def segments(prose):
    """v2 A3 segmentation of the prose (numbers removed); T3 formula spans removed first."""
    t = NUM_RX.sub(" ", drop_formulas(prose))
    segs = []
    for ln in t.split("\n"):
        for s in SPLIT_RX.split(ln):
            s = s.strip()
            if s:
                segs.append(s)
    return segs


def ends_prose(text, is_code):
    """True if the reply's last non-empty line is prose (not code)."""
    lines = text.split("\n")
    for ln, c in zip(reversed(lines), reversed(is_code)):
        if ln.strip():
            return not c
    return False


def final_cut(seg):
    """B5: a final segment is cut off if, after closing quotes/brackets/emphasis, it lacks sentence-final punctuation."""
    s = seg.rstrip().rstrip(CLOSERS).rstrip()
    return not s or s[-1] not in SENT_END


def letter_runs(text):
    """B8.1: maximal letter runs split wherever the script group changes (even without a space). Common/Inherited
    letters and marks join the run they touch. Returns [start, end, group] (group None if only Common letters)."""
    runs = []
    for i, c in enumerate(text):
        if unicodedata.category(c)[0] not in "LM":
            continue
        g = script_of(c)
        g = group_of(g) if g else None
        if runs and runs[-1][1] == i and (g is None or runs[-1][2] in (None, g)):
            runs[-1][1] = i + 1
            if g is not None:
                runs[-1][2] = g
        else:
            runs.append([i, i + 1, g])
    return runs


def glued(text, lang, question):
    """B8.2: a Latin run directly attached (no character between) to a kana/hangul/Devanagari/Han run, unless an
    exception applies. Returns the offending 'left|right' strings."""
    qwords = {w.lower() for w in re.findall(r"[A-Za-z]{2,}", question or "")}
    runs = letter_runs(text)
    bad = []
    for a, b in zip(runs, runs[1:]):
        if a[1] != b[0]:
            continue
        ga, gb = a[2], b[2]
        sa, sb = text[a[0]:a[1]], text[b[0]:b[1]]
        if ga == "Latin" and gb in ("CJK", "Hangul", "Devanagari"):
            lat, other, side = sa, sb, "after"      # the other run comes after the Latin run
        elif gb == "Latin" and ga in ("CJK", "Hangul", "Devanagari"):
            lat, other, side = sb, sa, "before"
        else:
            continue
        if ACRONYM_RX.match(lat):                                          # X1
            continue
        if len(lat) >= 2 and lat.lower() in qwords:                        # X2
            continue
        if lang in CJK_TARGETS and gb != "Hangul" and ga != "Hangul" and NAME_RX.match(lat):   # X4
            continue
        if lang in CJK_TARGETS and lat.islower() and len(lat) >= 4 and whole_word(lat) and \
                (side == "before" or script_of(other[0]) == "Han"):           # X5 (T6, T9)
            continue
        if lang in CJK_TARGETS and len(lat) == 1:                          # X6 (T10): a one-letter variable
            continue
        if lang == "Japanese":                                             # X3
            if side == "after" and other.startswith(PARTICLES_AFTER):
                continue
            if side == "before" and other.endswith(PARTICLES_BEFORE):
                continue
        bad.append(f"{sa}|{sb}")
    return bad


@functools.lru_cache(maxsize=None)
def whole_word(w):
    """T6: the word with a leading space is a single token of the Qwen2.5 vocabulary (a frequent whole word)."""
    from transformers import AutoTokenizer
    if "t" not in _TOK:
        _TOK["t"] = AutoTokenizer.from_pretrained(P24.SUBJECT, revision=P24.SUBJECT_REV)
    return len(_TOK["t"].encode(" " + w, add_special_tokens=False)) == 1


_TOK = {}


def mixed_words(prose, lang):
    """B8.1 (v2 A6.1): whitespace words (punctuation stripped, split at hyphens) whose letters span two or more
    script groups. Latin + exactly one of CJK/Hangul/Devanagari is left to glued() and its exceptions."""
    bad = []
    for w in prose.split():
        w = w.strip("".join(c for c in set(w) if unicodedata.category(c)[0] in "PS"))
        for p in PUNCT_SPLIT_RX.split(w):
            g = {group_of(s) for s in (script_of(c) for c in p) if s is not None}
            if len(g) == 2 and "Latin" in g and g & {"CJK", "Hangul", "Devanagari"}:
                continue
            if len(g) >= 2:
                bad.append(p)
    return bad


def byte_garbage(ids, lang):
    """B8.3: runs of >= BYTE_RUN consecutive partial-byte tokens whose characters include U+FFFD, a control or
    unassigned/private-use character, or a letter of a script outside target + Latin."""
    tb = V2.token_bytes()
    allowed = TARGET_SCRIPTS[lang] | {"Latin"}
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    chars_at = []
    for i in ids:
        chars_at.append(dec.decode(tb.get(i, b""), final=False))
    part = [V2.partial(tb.get(i, b"")) for i in ids]
    bad, i = [], 0
    while i < len(ids):
        if part[i]:
            j = i
            while j < len(ids) and part[j]:
                j += 1
            if j - i >= BYTE_RUN:
                chars = "".join(chars_at[i:min(j + 1, len(ids))])
                for c in chars:
                    cat = unicodedata.category(c)
                    s = script_of(c)
                    if c == "\ufffd" or cat in ("Co", "Cn") or (cat == "Cc" and c not in "\n\r\t") or \
                            (s is not None and s not in allowed and not (s == "Greek")):
                        bad.append(chars)
                        break
            i = j
        else:
            i += 1
    return bad


def foreign(prose, lang):
    """B11 (v2 A7): share of non-whitespace prose characters that are letters/marks outside target + Latin."""
    allowed = TARGET_SCRIPTS[lang] | {"Latin"}
    chars = [c for c in prose if not c.isspace()]
    bad = [c for c in chars if (s := script_of(c)) is not None and s not in allowed]
    return (len(bad) / len(chars) if chars else 0.0), "".join(bad[:40])


def code_check(code_lines, lang):
    """B9: inside code, any letter of a script outside target + Latin fails; natural-language pieces (comments,
    strings, echo/REM text) with a qualifying length must be labelled the target language or English."""
    allowed = TARGET_SCRIPTS[lang] | {"Latin"}
    bad_chars = "".join(c for ln in code_lines for c in ln if (s := script_of(c)) is not None and s not in allowed)
    minlen = MIN_SEG.get(lang, MIN_SEG_DEFAULT)
    pieces = []
    for ln in code_lines:
        for rx in CODE_NL_RX:
            for m in rx.finditer(ln):
                p = m.group(1).strip()
                if nletters(p) >= minlen:
                    pieces.append(p)
    labs = [P24.label(p) for p in pieces]
    ok = {lang.upper(), "ENGLISH", "<short>"} | ({"CHINESE"} if lang == "Japanese" else set())   # T4
    bad_lang = [(p[:80], l) for p, l in zip(pieces, labs) if l not in ok]
    return bad_chars[:40], bad_lang, len(pieces)


# ---------------------------------------------------------------- the analysis
def analyse(text, ids, lang, question=""):
    """Everything except fluency and relevance. Pure CPU, deterministic."""
    raw_ids = list(ids)
    hit_limit = len(raw_ids) >= MAX_NEW
    text0 = text
    text, ids = V2.clean(text, ids)                                       # B1 (v2 A1)
    broken_final = text != text0 or len(ids) != len(raw_ids)
    no_url = URL_RX.sub(" ", text)
    masked = mask_greek(no_url)                                          # B3
    prose, code_lines, is_code = split_code(masked)                      # B2
    minlen = MIN_SEG.get(lang, MIN_SEG_DEFAULT)
    tgt = lang.upper()

    # B4-B7: segments, the cut-off final segment, English allowance, language
    all_segs = segments(prose)
    cut_seg = None
    if all_segs and hit_limit and ends_prose(masked, is_code) and (broken_final or final_cut(all_segs[-1])):
        cut_seg = len(all_segs) - 1
    qual = [(j, s) for j, s in enumerate(all_segs) if nletters(s) >= minlen]
    cut_dropped = False
    if cut_seg is not None and any(j == cut_seg for j, _ in qual) and len(qual) > 1:
        qual = [(j, s) for j, s in qual if j != cut_seg]                  # kept if it is the only qualifying one
        cut_dropped = True
    labs = [P24.label(s) for _, s in qual]
    english, kept = [], []
    for (j, s), l in zip(qual, labs):
        if l == "ENGLISH" and lang != "English" and len(english) < EN_MAX_SEGS and len(s) < EN_MAX_CHARS:
            english.append(s)
        else:
            kept.append((s, l))
    fails = [(s, l) for s, l in kept if l != tgt]
    n_tgt = sum(l == tgt for _, l in kept)
    lang_ok = n_tgt >= 1 and (not fails or (len(fails) <= MAX_EXCEPTIONS and all(nletters(s) < EXC_MAX
                                                                                   for s, _ in fails)))
    share, fchars = foreign(prose, lang)                                 # B11
    th = V2.turns(text, ids)                                             # B12 (v2 A5, unchanged)
    mw = mixed_words(prose, lang)                                        # B8.1
    gl = glued(masked, lang, question)                                   # B8.2 (prose and code)
    bg = byte_garbage(ids, lang)                                         # B8.3
    fffd = "\ufffd" in text                                              # B8.4 (v2)
    code_bad_chars, code_bad_lang, n_code_pieces = code_check(code_lines, lang)   # B9
    so = simplified_only()
    cjk_hits = [c for c in no_url if c in so] if lang == "Japanese" else []     # B10
    r3 = C19.rep3(ids)                                                   # B14
    return dict(
        lang_name=lang, segs=[s for s, _ in kept], seg_labels=[l for _, l in kept], n_segs=len(kept),
        english_segs=english, cut_seg=all_segs[cut_seg][:120] if cut_seg is not None else None,
        cut_dropped=cut_dropped,
        hit_limit=hit_limit, lang_fail_segs=[s[:120] for s, _ in fails],
        lang=lang_ok,
        foreign_share=share, foreign_chars=fchars, script=share <= FOREIGN_MAX,
        turn_hits=th, turns=not th,
        mixed_words=mw[:20], glued=gl[:20], byte_garbage=bg[:10], fffd=fffd,
        garbage=not (mw or gl or bg or fffd),
        n_code_lines=len(code_lines), n_code_pieces=n_code_pieces, code_bad_chars=code_bad_chars,
        code_bad_lang=code_bad_lang[:10], code=not (code_bad_chars or code_bad_lang),
        cjk_only=cjk_hits[:20], cjk=len(cjk_hits) < CJK_ONLY_MIN,
        rep3=r3, nondeg=r3 < REP3_BAD,
        empty=not text.strip(),
    )


LATIN_WORDS_RX = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9'’\-]*(?:[ \t]+[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9'’\-]*)*")
CAP_WORD_RX = regex.compile(r"(?<=\S[ \t]+)\p{Lu}[\p{L}\p{M}0-9'’\-]*")


def fluency_text(s, lang):
    """T7: names and terms out of the fluency score. Non-Latin targets: Latin-script words are removed. Latin targets:
    capitalised words other than the segment's first word are removed. If fewer qualifying letters than a qualifying
    segment needs would remain, the segment is scored unchanged."""
    if TARGET_SCRIPTS[lang] == {"Latin"}:
        t = CAP_WORD_RX.sub(" ", s)
    else:
        t = LATIN_WORDS_RX.sub("" if lang in CJK_TARGETS else " ", s)
    t = re.sub(r"[ \t]+", " ", t).strip()
    return t if nletters(t) >= MIN_SEG.get(lang, MIN_SEG_DEFAULT) else s


def seg_ppl(a, km):
    """B13: KenLM perplexity of every segment kept for the language check (v2 A8), names out (T7)."""
    return [km.perplexity(fluency_text(s, a["lang_name"])) for s in a["segs"]]


RULE_COMPONENTS = ["lang", "script", "turns", "garbage", "code", "cjk", "fluency", "relevance", "nondeg"]


def finalize(a, ppls, rel, bars):
    """B13-B15: fluency, relevance and the rules verdict. bars = dict(ppl_thr, rel_thr) (None -> N/A)."""
    a = dict(a)
    a["seg_ppl"] = ppls
    a["max_ppl"] = max(ppls) if ppls else None
    a["rel"] = rel
    if bars.get("ppl_thr") is None or bars.get("rel_thr") is None:
        a["fluency"] = a["relevance"] = a["rules"] = None
        a["failed"] = []
        return a
    a["fluency"] = bool(ppls) and max(ppls) <= bars["ppl_thr"]
    a["relevance"] = (not a["empty"]) and rel >= bars["rel_thr"]
    a["rules"] = all(a[c] for c in RULE_COMPONENTS)
    a["failed"] = [c for c in RULE_COMPONENTS if not a[c]]
    return a


def sha():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


IMPORT_SHA = sha()   # the version this process runs (pipeline_27c.stage_tune compares it with the file on disk)
