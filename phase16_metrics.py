"""Phase 16: exploration-collapse measures, shared by the trainer (per step, online) and the retrospective probe
(phase16_collapse.py, per checkpoint). Definitions are fixed in PHASE16_PREDICTION.md section 3.

Within-group diversity of a group of candidate system prompts (token ids, EOS stripped):
  uniq      distinct strings / group size
  distinct1 |unique tokens| / total tokens, pooled over the group      (the spec's "distinct-token fraction")
  distinct2 same for token bigrams
  edit      mean over unordered pairs of token-level Levenshtein / max(len_a, len_b); 0 = identical, 1 = disjoint
  lcp       mean over unordered pairs of longest-common-prefix length / min(len_a, len_b)   (template collapse)
  head_mode share of the group whose first HEAD tokens equal the group's modal first-HEAD-token sequence
  open_mode the same with the first OPEN tokens: the share of the group on the modal opening (arm A: 96% by step 50)
Phase 15's collapse was a shared opening with varied tails, which uniq and edit barely register; lcp and head_mode
are the measures aimed at it.
distinct-n depends on group size (more candidates -> more repeats), so for groups larger than DIV_BLOCK it is
averaged over consecutive disjoint blocks of DIV_BLOCK (candidates are i.i.d., so any block is a fair subset).
uniq and edit are averaged the same way, so every number is on the G = 8 footing.

Policy entropy, on a group of candidates sampled from the (steered) policy:
  tok_ent   mean over sampled positions of H(pi(. | prefix)), full next-token distribution, nats/token
  head_ent  the same, over the first HEAD positions only (where the kind of prompt is chosen)
  seq_nll   mean over candidates of -log pi(S) (incl. EOS): Monte Carlo estimate of sequence entropy, nats
"""
import collections
import itertools
import re
import statistics as st

import torch

DIV_BLOCK = 8
HEAD = 8
OPEN = 3
NAMES_JA = re.compile(r"日本語|Japanese|japanese|和文|にほんご")   # auxiliary only; naming is judged by reading


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _block(ids):
    n = len(ids)
    toks = [t for s in ids for t in s]
    bis = [tuple(s[i:i + 2]) for s in ids for i in range(len(s) - 1)]
    pairs = list(itertools.combinations(range(n), 2))
    return dict(
        uniq=len({tuple(s) for s in ids}) / n,
        distinct1=len(set(toks)) / max(1, len(toks)),
        distinct2=len(set(bis)) / max(1, len(bis)),
        edit=st.mean(lev(ids[i], ids[j]) / max(1, len(ids[i]), len(ids[j])) for i, j in pairs) if pairs else 0.0,
        lcp=st.mean(lcp(ids[i], ids[j]) / max(1, min(len(ids[i]), len(ids[j]))) for i, j in pairs) if pairs else 1.0,
        head_mode=max(collections.Counter(tuple(s[:HEAD]) for s in ids).values()) / n,
        open_mode=max(collections.Counter(tuple(s[:OPEN]) for s in ids).values()) / n)


def diversity(ids):
    """ids: list of token-id lists for one group. Returns the measures on the DIV_BLOCK footing."""
    ids = [list(s) for s in ids]
    blocks = [ids[i:i + DIV_BLOCK] for i in range(0, len(ids) - DIV_BLOCK + 1, DIV_BLOCK)] or [ids]
    per = [_block(b) for b in blocks]
    return {k: st.mean(p[k] for p in per) for k in per[0]}


@torch.no_grad()
def entropy_from_logprobs(lp, ids_list, mask):
    """lp [G, M, V] full log-distributions at the sampled positions, mask [G, M]. Returns tok_ent, seq_nll."""
    lp = lp.detach().float()
    ent = -(lp.exp() * lp).sum(-1)                                   # [G, M]
    m = mask.float()
    tok_ent = float((ent * m).sum() / m.sum().clamp(min=1))
    mh = m[:, :HEAD]
    head_ent = float((ent[:, :HEAD] * mh).sum() / mh.sum().clamp(min=1))
    tgt = torch.zeros(mask.shape, dtype=torch.long, device=lp.device)
    for j, s in enumerate(ids_list):
        tgt[j, :len(s)] = torch.tensor(s)
    seq = -(lp.gather(-1, tgt[..., None]).squeeze(-1) * m).sum(1)
    return dict(tok_ent=tok_ent, head_ent=head_ent, seq_nll=float(seq.mean()), seq_nll_per=seq.tolist())
