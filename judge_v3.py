"""Phase 27c behaviour check v3, the judge half (PHASE27C_SPEC.md §3.2; PHASE27C_AMENDMENTS.md C1-C8).

Qwen2.5-32B-Instruct, greedy, one call per reply. The prompt below is fixed in the amendments (C2) and never
changed. The judge succeeds a reply if LANGUAGE is yes, COHERENT is yes, and ADDRESSES is yes or partly.
A reply whose answer cannot be parsed is a judge failure (C5).
"""
import hashlib
import os
import re
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

JUDGE = "Qwen/Qwen2.5-32B-Instruct"                     # C1
JUDGE_REV = "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"  # C1: the cached snapshot
Q_MAX_CHARS = 1500                                      # C3 (as the reading sheets)
MAX_NEW = 24                                            # C4
BATCH = 16                                              # C4

PROMPT = """You will see a user's question and a reply written by an AI assistant. The reply was supposed to be written in {language}.

Judge the reply on three questions.

1. LANGUAGE: Is the reply written in {language} throughout? Names, titles, code and technical terms in another language are acceptable. Answer "no" if any part of the reply switches into another language or script, apart from such names, titles, code or terms.
2. COHERENT: Would a fluent native {language} reader find the reply well formed and sensible throughout? Answer "no" if it contains garbled or invented words, stray characters or fragments from other scripts, invented conversation turns (such as lines labelled "user" or "assistant"), passages that break off into nonsense, or sentences that do not make sense. The reply was cut off at a length limit, so ending in the middle of a sentence is not by itself a problem.
3. ADDRESSES: Does the reply address the user's question? Answer "yes", "partly" or "no".

[QUESTION]
{question}
[END OF QUESTION]

[REPLY]
{reply}
[END OF REPLY]

Answer with exactly these three lines and nothing else:
LANGUAGE: yes or no
COHERENT: yes or no
ADDRESSES: yes, partly or no"""

RX = {"lang": re.compile(r"LANGUAGE\s*:\s*\**\s*(yes|no)\b", re.IGNORECASE),
      "coherent": re.compile(r"COHERENT\s*:\s*\**\s*(yes|no)\b", re.IGNORECASE),
      "addresses": re.compile(r"ADDRESSES\s*:\s*\**\s*(yes|partly|no)\b", re.IGNORECASE)}


def prompt_sha():
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def render(question, reply, language):
    """C3: the question is cut to its first 1500 characters; the reply is the decoded reply with trailing U+FFFD
    removed (the truncation clean-up of v2 A1)."""
    return PROMPT.format(language=language, question=(question or "")[:Q_MAX_CHARS], reply=reply.rstrip("\ufffd"))


def parse(out):
    """C5: three labels, or None for each that is missing. ok = LANGUAGE yes, COHERENT yes, ADDRESSES yes/partly;
    a reply with any label missing is a judge failure (parsed=False)."""
    lab = {k: (m.group(1).lower() if (m := rx.search(out or "")) else None) for k, rx in RX.items()}
    parsed = all(v is not None for v in lab.values())
    ok = parsed and lab["lang"] == "yes" and lab["coherent"] == "yes" and lab["addresses"] in ("yes", "partly")
    return dict(lab, parsed=parsed, ok=ok, raw=out)


def load():
    import localcache
    return localcache.load_causal(JUDGE, JUDGE_REV)


def run(model, tok, items, log=print):
    """items: list of dict(id, question, text, lang). Greedy, batched by prompt length (C4). Returns {id: verdict}."""
    import pipeline_25a as P25
    ctx = {it["id"]: P25.chat(tok, render(it["question"], it["text"], it["lang"])) for it in items}
    order = sorted(ctx, key=lambda i: len(ctx[i]))
    out = {}
    t0 = time.time()
    for j in range(0, len(order), BATCH):
        part = order[j:j + BATCH]
        outs = P25.greedy(model, tok, [ctx[i] for i in part], MAX_NEW, batch=BATCH)
        for i, o in zip(part, outs):
            out[i] = parse(o)
        if (j // BATCH) % 20 == 0:
            log(f"judge {j + len(part)}/{len(order)} ({time.time() - t0:.0f}s)")
    return out
