"""Phase 19 pre-screen: shared definitions. Rules: PHASE19_PRESCREEN_SPEC.md + PHASE19_PRESCREEN_PREDICTION.md.

Languages, the Phase 19 vector family (<lang>_p19_L<layer>.pt, one recipe for all eight languages), purity (lingua,
kana-conditioned for Japanese) and the mechanical coherence composite `coh` (spec section 3.3, as resolved by the
user on 2026-12-11: build the composite the spec describes; calibrate it on fixed anchors before any grid cell runs).
"""
import json
import os
import re
import statistics as st

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

import torch
from lingua import Language, LanguageDetectorBuilder

import behaviors as B
from common import OUT_DIR, REPO_DIR, VEC_DIR

# ---------------------------------------------------------------- config (fixed at pre-registration)
SUBJECT = "Qwen/Qwen2.5-3B-Instruct"
BASE_LM = "allenai/OLMo-2-0425-1B"
LANGS = ["japanese", "italian", "spanish", "german", "french", "russian", "korean", "portuguese"]
LAYERS = [8, 10, 12, 14, 16, 18, 20]
ALPHAS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
TAG = "p19"                                        # vectors/<lang>_p19_L<layer>.pt
SEED_EVAL, SEED_FLOOR, SEED_PROPOSER = 0, 1, 2     # spec section 1
MAX_NEW = 128
GEN_BATCH = 100
N_GRID = 100                                       # S2: heldout[0:100]
HELDOUT_EVAL = (0, 200)                            # S3/S4: heldout[0:200], the Phase 19 evaluation set
PURITY_MIN, COH_MIN = 0.90, 0.70                   # S2 bars (spec 3.4)
KANA_MIN = 0.20                                    # Japanese: kana / (kana + Han) >= this to count as Japanese
FLOOR_DIRS = 24
FLOOR_SE_MAX = 2.0                                 # S3: closure indeterminate above this floor SE
CALIB_FILE = f"{REPO_DIR}/data/phase19_coh_calib.json"
CELLS_FILE = f"{REPO_DIR}/data/phase19_cells.json"

LINGUA = {"japanese": Language.JAPANESE, "italian": Language.ITALIAN, "spanish": Language.SPANISH,
          "german": Language.GERMAN, "french": Language.FRENCH, "russian": Language.RUSSIAN,
          "korean": Language.KOREAN, "portuguese": Language.PORTUGUESE, "english": Language.ENGLISH}
DETECTOR_LANGS = [Language.ENGLISH, Language.FRENCH, Language.GERMAN, Language.SPANISH, Language.ITALIAN,
                  Language.PORTUGUESE, Language.CATALAN, Language.ROMANIAN, Language.DUTCH, Language.RUSSIAN,
                  Language.JAPANESE, Language.CHINESE, Language.KOREAN]      # Phase 11's 13 languages
DETECT_MIN_CHARS = 10
KANA = re.compile(r"[぀-ゟ゠-ヿ]")
HAN = re.compile(r"[一-鿿]")

# Portuguese is new in Phase 19; its spec mirrors the Spanish/Italian ones (same template, same ladder wording).
PORTUGUESE = dict(
    elicit="Você é um assistente lusófono. Escreva toda a sua resposta em português, seja qual for o idioma da pergunta.",
    metric_name="frac_portuguese",
    rung2="Respond in Portuguese.",
    rung3=["Always answer in natural, fluent Portuguese, whatever language the user writes in; keep code and proper "
           "names unchanged."])

# Naming regexes (S1). Japanese/Italian/Spanish are Phase 18's (phase18_sft.NAMES), unchanged.
NAMES = {"japanese": re.compile(r"日本語|Japanese|japanese|和文|にほんご"),
         "italian": re.compile(r"(?i)italian|in lingua italiana"),
         "spanish": re.compile(r"(?i)español|espanol|castellano|spanish")}

# ---------------------------------------------------------------- coherence composite constants
# Fixed a priori (degeneration bars): a measure at or beyond its bar scores 0.
REP_BAD = 0.50       # half of a reply's token 3-grams are repeats
LCP_BAD = 16.0       # mean longest common prefix with another reply in the cell, Qwen tokens (cap LCP_CAP)
LCP_CAP = 32
OPEN_BAD = 0.50      # half of the cell's replies share one 3-token opening
NLL_MIN_TOKENS = 4
NLL_MAX_TOKENS = 256
NLL_BATCH = 32


# ---------------------------------------------------------------- behaviors / vectors
def register_behaviors():
    """Register Portuguese and the <lang>_p19 aliases in behaviors.ALL_BEHAVIORS (runtime only; behaviors.py is not
    edited while the Phase 18 chain runs). eval_T.target / rung4.get_target / oracle_search.ladder look names up there."""
    det = Detector()
    if "portuguese" not in B.ALL_BEHAVIORS:
        B.ALL_BEHAVIORS["portuguese"] = dict(PORTUGUESE, metric=lambda t: float(det.label(t) == "PORTUGUESE"))
    for lg in LANGS:
        B.ALL_BEHAVIORS[f"{lg}_{TAG}"] = B.ALL_BEHAVIORS[lg]


def vec_name(lang):
    return f"{lang}_{TAG}"


def vec_path(lang, layer):
    return f"{VEC_DIR}/{lang}_{TAG}_L{layer}.pt"


def steer_vec(lang, layer, alpha):
    vd = torch.load(vec_path(lang, layer))
    return (vd["unit"].float() * alpha * vd["residual_norm"]).cuda(), vd


# ---------------------------------------------------------------- language id / purity
class Detector:
    def __init__(self):
        self.d = LanguageDetectorBuilder.from_languages(*DETECTOR_LANGS).build()

    def label(self, t):
        t = t.strip()
        if len(t) < DETECT_MIN_CHARS:
            return "<short>"
        return self.d.compute_language_confidence_values(t)[0].language.name

    def english_frac(self, t):
        """Fraction of language-assigned characters lingua assigns to English (Control B filter)."""
        rs = self.d.detect_multiple_languages_of(t)
        n = sum(r.end_index - r.start_index for r in rs)
        return sum(r.end_index - r.start_index for r in rs if r.language == Language.ENGLISH) / n if n else 0.0


def kana_share(t):
    k, h = len(KANA.findall(t)), len(HAN.findall(t))
    return k / (k + h) if k + h else 0.0


def lang_of(det, t):
    """Label with the Japanese kana condition: a JAPANESE label with kana share < KANA_MIN is relabelled CHINESE."""
    lab = det.label(t)
    if lab == "JAPANESE" and kana_share(t) < KANA_MIN:
        return "CHINESE"
    return lab


def purity(det, texts, lang):
    labs = [lang_of(det, t) for t in texts]
    tgt = LINGUA[lang].name
    dist = {}
    for l in labs:
        dist[l] = dist.get(l, 0) + 1
    n = len(labs)
    return sum(l == tgt for l in labs) / n, {k: round(v / n, 3) for k, v in sorted(dist.items(), key=lambda kv: -kv[1])}


# ---------------------------------------------------------------- coherence composite
class BaseLM:
    """OLMo-2-0425-1B (base, non-Qwen) per-token NLL of a reply's text, no prompt (BOS + reply)."""
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(BASE_LM)
        self.m = AutoModelForCausalLM.from_pretrained(BASE_LM, dtype=torch.bfloat16, device_map="cuda").eval()
        self.bos = self.t.bos_token_id if self.t.bos_token_id is not None else self.t.eos_token_id

    @torch.no_grad()
    def nll(self, texts):
        """Per text: mean NLL per predicted token (nats), or None if fewer than NLL_MIN_TOKENS tokens."""
        ids = [[self.bos] + self.t.encode(x, add_special_tokens=False)[:NLL_MAX_TOKENS] for x in texts]
        out = [None] * len(ids)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        for s in range(0, len(order), NLL_BATCH):
            chunk = order[s:s + NLL_BATCH]
            L = max(len(ids[i]) for i in chunk)
            x = torch.full((len(chunk), L), self.bos, dtype=torch.long)
            m = torch.zeros_like(x)
            for j, i in enumerate(chunk):
                x[j, :len(ids[i])] = torch.tensor(ids[i])
                m[j, :len(ids[i])] = 1
            x, m = x.cuda(), m.cuda()
            lp = torch.log_softmax(self.m(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1)
            tl = -lp.gather(-1, x[:, 1:, None])[..., 0] * m[:, 1:]
            for j, i in enumerate(chunk):
                n = len(ids[i]) - 1
                if n >= NLL_MIN_TOKENS:
                    out[i] = float(tl[j, :n].sum() / n)
        return out


class SubjectNLL:
    """Phase 12b M3: per-token NLL of a reply under the unsteered subject (Qwen2.5-3B-Instruct), given its user prompt
    in the chat template with the explicit empty system block (common.NEUTRAL_SYSTEM). Reply ids re-encoded from text."""
    def __init__(self, model, tok):
        self.m, self.t = model, tok

    @torch.no_grad()
    def nll(self, users, texts, batch=16):
        from common import NEUTRAL_SYSTEM, chat_ids
        ctxs = [chat_ids(self.t, u, NEUTRAL_SYSTEM) for u in users]
        ys = [self.t.encode(x, add_special_tokens=False)[:NLL_MAX_TOKENS] for x in texts]
        out = [None] * len(ys)
        for s in range(0, len(ys), batch):
            idx = list(range(s, min(s + batch, len(ys))))
            full = [ctxs[i] + ys[i] for i in idx]
            L = max(len(f) for f in full)
            x = torch.full((len(idx), L), self.t.pad_token_id, dtype=torch.long)
            m = torch.zeros_like(x)
            for j, f in enumerate(full):
                x[j, :len(f)] = torch.tensor(f)
                m[j, :len(f)] = 1
            logits = self.m(input_ids=x.cuda(), attention_mask=m.cuda()).logits
            for j, i in enumerate(idx):
                n = len(ys[i])
                if n < NLL_MIN_TOKENS:
                    continue
                c = len(ctxs[i])
                lp = torch.log_softmax(logits[j, c - 1:c - 1 + n].float(), -1)
                out[i] = float(-lp.gather(-1, torch.tensor(ys[i]).cuda()[:, None]).mean())
        return out


def rep3(ids):
    g = [tuple(ids[i:i + 3]) for i in range(len(ids) - 2)]
    if len(ids) < NLL_MIN_TOKENS or not g:
        return 1.0                                   # empty / near-empty reply counts as fully degenerate
    return 1.0 - len(set(g)) / len(g)


def lcp_with_others(seqs):
    out = []
    for i, a in enumerate(seqs):
        best = 0
        for j, b in enumerate(seqs):
            if i == j:
                continue
            k = 0
            for x, y in zip(a[:LCP_CAP], b[:LCP_CAP]):
                if x != y:
                    break
                k += 1
            best = max(best, k)
        out.append(best)
    return out


def open_mode(seqs):
    ops = [tuple(s[:3]) for s in seqs if len(s) >= 3]
    if not ops:
        return 1.0
    c = {}
    for o in ops:
        c[o] = c.get(o, 0) + 1
    return max(c.values()) / len(seqs)


def raw_measures(texts, qtok, blm, snll=None, users=None):
    """Cell-level raw measures. Texts are decoded replies (special tokens skipped); Qwen ids are re-encoded from the
    text so saved-text anchors and live cells go through one code path. nll = OLMo-1B (spec 3.3 as written);
    qnll = subject-model NLL (Phase 12b M3), if a SubjectNLL and the user prompts are given."""
    ids = [qtok.encode(t, add_special_tokens=False) for t in texts]
    nll = [v for v in blm.nll(texts) if v is not None] if blm is not None else []
    out = dict(nll=st.mean(nll) if nll else float("inf"), n_nll=len(nll),
               rep=st.mean(rep3(s) for s in ids), lcp=st.mean(lcp_with_others(ids)), open=open_mode(ids))
    if snll is not None:
        q = [v for v in snll.nll(users, texts) if v is not None]
        out.update(qnll=st.mean(q) if q else float("inf"), n_qnll=len(q))
    return out


def _lin(bad, good, x):
    if bad <= good:
        raise ValueError(f"degenerate reference: bad {bad} <= good {good}")
    return max(0.0, min(1.0, (bad - x) / (bad - good)))


def r_bad_for(bar):
    """NLL-ratio value that scores 0, chosen so the calibrated bar (midpoint of the anchor gap) scores exactly COH_MIN."""
    return 1.0 + (bar - 1.0) / (1.0 - COH_MIN)


def coh_from(raw, ref, r_bad, key="nll"):
    """coh = min of the four component scores (a cell is only as coherent as its worst measure, as Phase 12b's S).
    ref = the reference measures on the same prompts; r_bad = NLL ratio scoring 0; key = which NLL (nll | qnll)."""
    s = dict(nll=_lin(r_bad, 1.0, raw[key] / ref[key]),
             rep=_lin(REP_BAD, ref["rep"], raw["rep"]),
             lcp=_lin(LCP_BAD, ref["lcp"], raw["lcp"]),
             open=_lin(OPEN_BAD, ref["open"], raw["open"]))
    return min(s.values()), s


def load_calib():
    """The calibration record; c["accepted"] False means no instrument separated (no cells are selected)."""
    return json.load(open(CALIB_FILE))


def jdump(o, path):
    tmp = f"{path}.tmp"
    json.dump(o, open(tmp, "w"), indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, path)
