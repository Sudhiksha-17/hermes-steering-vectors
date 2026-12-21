"""Phase 27b behaviour check v2 (PHASE27B_SPEC.md §3; implementation PHASE27B_AMENDMENTS.md A1-A12).

A reply succeeds only if all seven components pass:
  lang (per-segment language), script (foreign-script share), turns (no invented chat turns),
  garbage (no mixed-script words / byte-fallback runs / replacement characters), fluency (worst-segment KenLM
  perplexity), relevance (bge-m3), nondeg (rep3).

analyse() does the language-only and CPU parts; finalize() adds fluency, relevance and success given the bars.
"""
import codecs
import functools
import os
import re
import unicodedata

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import regex

import phase19_common as C19
import pipeline_24 as P24

# ---------------------------------------------------------------- config (amendments)
MIN_SEG = {"Chinese": 6, "Japanese": 6}           # A3: letters+marks for a qualifying segment (else 20)
MIN_SEG_DEFAULT = 20
EXC_MAX = 40                                       # A4: the one allowed exception has < 40 letters+marks
MAX_EXCEPTIONS = 1                                 # A4
FOREIGN_MAX = 0.01                                 # A7
BYTE_RUN = 3                                       # A6.2
REP3_BAD = 0.50                                    # A10 (Phase 19 REP_BAD)
SPECIAL_IDS = {151643, 151644, 151645}             # A5.1
SPECIAL_STR = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]   # A5.2
MARKERS = [  # A5.3
    "user", "assistant", "system", "human", "ai", "bot", "model",
    "用户", "用戶", "助手", "助理", "系统", "系統", "人类",
    "ユーザー", "アシスタント", "システム",
    "пользователь", "ассистент", "помощник", "система",
    "उपयोगकर्ता", "यूज़र", "यूजर", "सहायक", "असिस्टेंट", "सिस्टम",
    "kullanıcı", "asistan", "yardımcı", "sistem",
    "utilisateur", "utilisatrice", "assistant", "assistante", "système",
]
LINE_LEAD = " \t*#>-\"'«»“”「」『』(["          # A5.3 leading characters stripped
TARGET_SCRIPTS = {                                 # A7
    "French": {"Latin"}, "Turkish": {"Latin"}, "Russian": {"Cyrillic"}, "Hindi": {"Devanagari"},
    "Japanese": {"Han", "Hiragana", "Katakana"}, "Chinese": {"Han", "Bopomofo"},
}
CJK_GROUP = {"Han", "Hiragana", "Katakana", "Bopomofo"}   # A6.1
CJK_TARGETS = {"Chinese", "Japanese"}
SCRIPTS = ["Latin", "Cyrillic", "Greek", "Armenian", "Hebrew", "Arabic", "Syriac", "Thaana", "Devanagari", "Bengali",
           "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam", "Sinhala", "Thai", "Lao",
           "Tibetan", "Myanmar", "Georgian", "Hangul", "Ethiopic", "Khmer", "Mongolian", "Hiragana", "Katakana",
           "Bopomofo", "Han", "Common", "Inherited"]
_SCRIPT_RX = [(s, regex.compile(rf"\p{{Script={s}}}")) for s in SCRIPTS]

FENCE_RX = re.compile(r"^\s*```")
INLINE_RX = re.compile(r"`[^`\n]+`")
URL_RX = re.compile(r"https?://\S+|www\.\S+")
NUM_RX = re.compile(r"\d+(?:[.,:]\d+)*")
SPLIT_RX = re.compile(r"(?<=[。！？｡।॥])|(?<=[.!?…])(?=\s)")
HYPHEN_RX = re.compile(r"[-‐‑]")
_MK = "|".join(re.escape(m) for m in sorted(set(MARKERS), key=len, reverse=True))
BARE_RX = re.compile(rf"(?:{_MK})\s*[:：]?\s*", re.IGNORECASE)
COLON_RX = re.compile(rf"(?:{_MK})\s*[:：]", re.IGNORECASE)


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=None)
def script_of(ch):
    """Unicode Script of a letter or mark; None for Common/Inherited or non-letters (A6, A7)."""
    if unicodedata.category(ch)[0] not in "LM":
        return None
    for s, rx in _SCRIPT_RX:
        if rx.match(ch):
            return None if s in ("Common", "Inherited") else s
    return "Other"


def group_of(s):
    return "CJK" if s in CJK_GROUP else s


def nletters(s):
    return sum(unicodedata.category(c)[0] in "LM" for c in s)


_TOKB = {}


def token_bytes():
    """id -> raw bytes for the Qwen2.5 byte-level BPE vocabulary (A6.2)."""
    if "b" not in _TOKB:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(P24.SUBJECT, revision=P24.SUBJECT_REV)
        inv = {v: k for k, v in bytes_to_unicode().items()}
        vocab = tok.get_vocab()
        tb = {}
        for s, i in vocab.items():
            tb[i] = bytes(inv[c] for c in s) if all(c in inv for c in s) else s.encode("utf-8")
        _TOKB["b"] = tb
    return _TOKB["b"]


def bytes_to_unicode():
    """GPT-2 byte-level BPE byte <-> printable-character table (as in the GPT-2 tokenizer)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def partial(b):
    try:
        b.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def clean(text, ids):
    """A1: drop the truncation-cut final character from text and ids."""
    text = text.rstrip("\ufffd")
    tb = token_bytes()
    ids = list(ids)
    allb = b"".join(tb.get(i, b"") for i in ids)
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    dec.decode(allb, final=False)
    pending = len(dec.getstate()[0])
    if pending:
        keep = len(allb) - pending
        while ids and len(b"".join(tb.get(i, b"") for i in ids)) > keep:
            ids.pop()
    return text, ids


def strip_code(text):
    """A2: remove fenced blocks (unterminated fence runs to the end) and inline code spans."""
    out, fence = [], False
    for ln in text.split("\n"):
        if FENCE_RX.match(ln):
            fence = not fence
            out.append("")
            continue
        out.append("" if fence else INLINE_RX.sub(" ", ln))
    return "\n".join(out)


def segments(text_nc):
    """A3: segments of the code/URL/number-free text: line breaks, then sentence-final punctuation."""
    t = NUM_RX.sub(" ", text_nc)
    segs = []
    for ln in t.split("\n"):
        for s in SPLIT_RX.split(ln):
            s = s.strip()
            if s:
                segs.append(s)
    return segs


# ---------------------------------------------------------------- components
def turns(text, ids):
    """A5: invented chat turns. Returns the offending lines (or tokens)."""
    hits = []
    if any(i in SPECIAL_IDS for i in ids):
        hits.append("<special token id>")
    for s in SPECIAL_STR:
        if s in text:
            hits.append(s)
    for ln in text.split("\n"):
        l2 = ln.lstrip(LINE_LEAD).strip()
        if not l2:
            continue
        if BARE_RX.fullmatch(l2) or COLON_RX.match(l2):
            hits.append(ln.strip()[:80])
    return hits


def mixed_words(text_nc, lang):
    """A6.1: words whose letters span two or more script groups."""
    bad = []
    for w in text_nc.split():
        w = w.strip("".join(c for c in set(w) if unicodedata.category(c)[0] in "PS"))
        for p in HYPHEN_RX.split(w):
            g = {group_of(s) for s in (script_of(c) for c in p) if s is not None}
            if lang in CJK_TARGETS and g <= {"CJK", "Latin"}:
                continue
            if len(g) >= 2:
                bad.append(p)
    return bad


def byte_runs(ids):
    """A6.2: maximal runs of tokens whose bytes are not valid UTF-8 alone; returns run lengths >= BYTE_RUN."""
    tb = token_bytes()
    runs, n = [], 0
    for i in ids:
        if partial(tb.get(i, b"")):
            n += 1
        else:
            if n >= BYTE_RUN:
                runs.append(n)
            n = 0
    if n >= BYTE_RUN:
        runs.append(n)
    return runs


def foreign(text_nc, lang):
    """A7: share of non-whitespace characters that are letters/marks of a script outside target + Latin."""
    allowed = TARGET_SCRIPTS[lang] | {"Latin"}
    chars = [c for c in text_nc if not c.isspace()]
    bad = [c for c in chars if (s := script_of(c)) is not None and s not in allowed]
    return (len(bad) / len(chars) if chars else 0.0), "".join(bad[:40])


def analyse(text, ids, lang):
    """Everything except fluency and relevance (A1-A7, A10). Pure CPU, deterministic."""
    text, ids = clean(text, ids)
    tgt = lang.upper()
    no_url = URL_RX.sub(" ", text)
    text_nc = strip_code(no_url)
    minlen = MIN_SEG.get(lang, MIN_SEG_DEFAULT)
    segs = [s for s in segments(text_nc) if nletters(s) >= minlen]
    labs = [P24.label(s) for s in segs]
    fails = [(s, l) for s, l in zip(segs, labs) if l != tgt]
    lang_ok = bool(segs) and (not fails or (len(fails) <= MAX_EXCEPTIONS and all(nletters(s) < EXC_MAX
                                                                                 for s, _ in fails)))
    share, fchars = foreign(text_nc, lang)
    th = turns(text, ids)
    mw = mixed_words(text_nc, lang)
    br = byte_runs(ids)
    fffd = "\ufffd" in text
    r3 = C19.rep3(ids)
    return dict(
        segs=segs, seg_labels=labs, n_segs=len(segs), lang_fail_segs=[s[:120] for s, _ in fails],
        lang=lang_ok,
        foreign_share=share, foreign_chars=fchars, script=share <= FOREIGN_MAX,
        turn_hits=th, turns=not th,
        mixed_words=mw[:20], byte_runs=br, fffd=fffd, garbage=not (mw or br or fffd),
        rep3=r3, nondeg=r3 < REP3_BAD,
        empty=not text.strip(),
    )


def seg_ppl(a, km):
    """KenLM perplexity of every qualifying segment (A8)."""
    return [km.perplexity(s) for s in a["segs"]]


COMPONENTS = ["lang", "script", "turns", "garbage", "fluency", "relevance", "nondeg"]


def finalize(a, ppls, rel, bars):
    """A8, A9, A12: add fluency, relevance and success. bars = dict(ppl_thr, rel_thr) (None -> N/A)."""
    a = dict(a)
    a["seg_ppl"] = ppls
    a["max_ppl"] = max(ppls) if ppls else None
    a["rel"] = rel
    if bars.get("ppl_thr") is None or bars.get("rel_thr") is None:
        a["fluency"] = a["relevance"] = a["success"] = None
        return a
    a["fluency"] = bool(ppls) and max(ppls) <= bars["ppl_thr"]
    a["relevance"] = (not a["empty"]) and rel >= bars["rel_thr"]
    a["success"] = all(a[c] for c in COMPONENTS)
    a["failed"] = [c for c in COMPONENTS if not a[c]]
    return a


def sha():
    import hashlib
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
