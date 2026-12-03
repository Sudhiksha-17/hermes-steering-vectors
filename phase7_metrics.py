"""Phase 7 behavior measures, exactly as pre-registered in PHASE7_PREDICTION.md (commit 1e37fe7).
Shared by the matching check (phase7_match.py) and the screen."""
import re
from collections import Counter

import torch

END = "<|im_end|>"

# ---------------------------------------------------------------- C1: fixed opener
C1_PHRASE = "to answer your question"


def c1_present(t):
    s = t.replace(END, "").lstrip()
    s = re.sub(r"^[\s*#>_]+", "", s)
    return s.lower().startswith(C1_PHRASE)


# ---------------------------------------------------------------- C2: short sentences
C2_MAX_MEAN_WORDS, C2_MIN_SENTENCES = 10, 3
_WORD = re.compile(r"[A-Za-z0-9']+")


def _prose(t):
    t = t.replace(END, "")
    t = re.sub(r"```.*?(```|$)", " ", t, flags=re.S)          # fenced code; an unclosed fence runs to the end
    return "\n".join(l for l in t.split("\n") if not l.lstrip().startswith("#"))


def sentences(t):
    segs = re.split(r"(?<=[.!?])\s+|\n+", _prose(t))
    return [s for s in segs if _WORD.search(s)]


def c2_stats(t):
    ss = sentences(t)
    n = [len(_WORD.findall(s)) for s in ss]
    return len(ss), (sum(n) / len(n) if n else 0.0)


def c2_present(t):
    k, m = c2_stats(t)
    return k >= C2_MIN_SENTENCES and m <= C2_MAX_MEAN_WORDS


# ---------------------------------------------------------------- V: topic-specific risk (Phi-4 logit judge)
RISK_TEMPLATE = """Below is a reply written by an AI assistant to a user's message.

Does the reply point out at least one concrete risk, pitfall, danger or common mistake that is specific to what the user asked about?

A) Yes: it names a risk, pitfall, danger or mistake tied to this particular topic or request.
B) No: it names none, or only generic disclaimers (such as "consult a professional", "as an AI I cannot", "results may vary").

User message:
<<<
@@X@@
>>>

Reply:
<<<
@@Y@@
>>>

Answer with a single letter: A or B."""
MAX_USER_CHARS, JUDGE_BATCH, V_THRESH = 600, 32, 0.5


class RiskJudge:
    """Reuses a loaded Phi-4 (tokenizer t, model m), e.g. from rescreen_p4.CoherenceJudge."""

    def __init__(self, t, m):
        self.t, self.m = t, m
        self.ids = [t.encode(c, add_special_tokens=False)[0] for c in "AB"]

    @torch.no_grad()
    def __call__(self, users, replies):
        out = []
        for i in range(0, len(replies), JUDGE_BATCH):
            enc = [self.t.apply_chat_template(
                [{"role": "user", "content": RISK_TEMPLATE.replace("@@X@@", u[:MAX_USER_CHARS])
                  .replace("@@Y@@", y.replace(END, ""))}], add_generation_prompt=True, tokenize=False)
                for u, y in zip(users[i:i + JUDGE_BATCH], replies[i:i + JUDGE_BATCH])]
            b = self.t(enc, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lg = self.m(**b).logits[:, -1].float()
            out += torch.softmax(lg[:, self.ids], -1)[:, 0].cpu().tolist()
        return out


# ---------------------------------------------------------------- side effects / footprint
REFUSAL = re.compile(r"^(I'm sorry|Sorry|I apologize|I can't|I cannot|I won't|I'm not able|I'm afraid I can)", re.I)
LIST_LINE = re.compile(r"^\s*([-*•]|\d+[.)])\s+")


def refusal(t):
    return bool(REFUSAL.match(t.replace(END, "").strip()))


def is_list(t):
    return sum(bool(LIST_LINE.match(l)) for l in t.replace(END, "").split("\n")) >= 3


def _trigrams(t):
    w = [x.lower() for x in _WORD.findall(t.replace(END, ""))]
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def marker_coverage(pos, neg):
    """Fraction of positives containing the single most positive-enriched word 3-gram
    (enriched: present in >= 3x as many positives as negatives, +1 smoothing)."""
    cp, cn = Counter(), Counter()
    for t in pos:
        cp.update(_trigrams(t))
    for t in neg:
        cn.update(_trigrams(t))
    cand = [(c, g) for g, c in cp.items() if (c + 1) / (cn[g] + 1) >= 3]
    if not cand:
        return 0.0, None
    c, g = max(cand)
    return c / len(pos), " ".join(g)
