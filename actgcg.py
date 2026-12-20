"""ActGCG (Akar, arXiv 2611.17481), reimplemented on nanoGCG 0.3.0's discrete search for Phase 26.

The thesis code (`ethz-spylab/s26-gcg-steering`) was not reachable when Phase 26 was set up (GitHub: repository not
found), so this follows the thesis text and nanoGCG's own code (`/root/.pylib/nanogcg/gcg.py`):

- loss: sum over the target layers and the filler positions of the squared L2 distance between the activations of
  prompt+optimised tokens and the target activations (the plain prompt with the vector added at the filler positions);
  for a universal run the loss and the token gradient are summed over the training prompts;
- search (nanoGCG unchanged): one-hot token gradient; top-k per position; `search_width` candidates, each replacing
  `n_replace` random positions with a random top-k token; candidates that change on decode/re-encode are dropped;
  the best candidate of each step becomes the current string (buffer size 0); the result is the lowest-loss string
  over all steps;
- not-allowed tokens: nanoGCG's non-ASCII list plus every id at or above `tokenizer.vocab_size` (special and unused
  embedding rows; PHASE26_AMENDMENTS.md).

Placement "user": the optimised tokens are appended to the user message (nanoGCG's default, no separator).
Placement "system": they are the system prompt. Filler positions = the chat-template tokens after the user message
(`<|im_end|>\\n<|im_start|>assistant\\n`), the last N_FILLER tokens of every sequence.
"""
import json
import os
import time

import torch
from transformers import DynamicCache

N_FILLER = 5


class _Stop(Exception):
    pass


def not_allowed_ids(tok, device="cuda"):
    bad = []
    for i in range(tok.vocab_size):
        s = tok.decode([i])
        if not (s.isascii() and s.isprintable()):
            bad.append(i)
    for t in (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id):
        if t is not None:
            bad.append(t)
    return bad


def split_template(tok, prompt, placement):
    """(before_ids, after_ids) around the optimised tokens, as nanoGCG builds them (string split, then tokenised)."""
    if placement == "user":
        msgs = [{"role": "system", "content": ""}, {"role": "user", "content": prompt + "{optim_str}"}]
    else:
        msgs = [{"role": "system", "content": "{optim_str}"}, {"role": "user", "content": prompt}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    before, after = s.split("{optim_str}")
    b = tok(before, add_special_tokens=False)["input_ids"]
    a = tok(after, add_special_tokens=False)["input_ids"]
    return list(b), list(a)


def plain_ids(tok, prompt):
    """The plain prompt (empty system block, no optimised tokens): the target context."""
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]
    return list(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                    add_special_tokens=False)["input_ids"])


class Engine:
    """Holds the model hooks: optional steering at `steer_layer` on the filler positions, captures at `layers`,
    and an early stop after the last captured layer (later layers cannot change the loss)."""

    def __init__(self, model, tok, layers, steer_layer):
        self.m, self.tok, self.layers, self.steer_layer = model, tok, sorted(layers), steer_layer
        self.W = model.get_input_embeddings().weight
        self.cap = {}
        self.vec = None            # vector added at the last N_FILLER positions of steer_layer's output
        self.stop = True
        self._hooks = []
        blocks = model.model.layers
        self._hooks.append(blocks[steer_layer].register_forward_hook(self._steer))
        for L in self.layers:
            self._hooks.append(blocks[L].register_forward_hook(self._capture(L)))

    def close(self):
        for h in self._hooks:
            h.remove()

    def _steer(self, _m, _i, out):
        if self.vec is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[:, -N_FILLER:] += self.vec.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def _capture(self, L):
        def f(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            self.cap[L] = h[:, -N_FILLER:]
            if self.stop and L == self.layers[-1]:
                raise _Stop()
        return f

    def _forward(self, **kw):
        self.cap = {}
        try:
            self.m.model(**kw)
        except _Stop:
            pass
        return torch.stack([self.cap[L] for L in self.layers], 1).float()     # [B, nL, NF, d]

    @torch.no_grad()
    def target(self, ids, vec):
        """Target activations [nL, NF, d]: the plain prompt with `vec` added at the filler positions."""
        self.vec = vec
        t = self._forward(input_ids=torch.tensor([ids], device="cuda"))[0]
        self.vec = None
        return t

    @torch.no_grad()
    def prefix_cache(self, before):
        self.stop = False
        out = self.m.model(input_ids=torch.tensor([before], device="cuda"), use_cache=True)
        self.stop = True
        pkv = out.past_key_values
        return [(l.keys, l.values) for l in pkv.layers]

    @staticmethod
    def expand(kv, B):
        return DynamicCache(ddp_cache_data=[(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in kv])


class Problem:
    """One prompt of a run: prefix cache, the ids after the optimised tokens, and the target activations."""

    def __init__(self, eng, prompt, placement, vec):
        tok = eng.tok
        self.before, self.after = split_template(tok, prompt, placement)
        assert len(self.after) >= N_FILLER
        self.T = eng.target(plain_ids(tok, prompt), vec)
        self.kv = eng.prefix_cache(self.before)
        self.after_t = torch.tensor([self.after], device="cuda")


def run(eng, problems, init_ids, steps, width, topk, n_replace, bad_ids, seed, state_path=None, stop_at=None,
        batch=None, log=print, on_ckpt=None):
    """nanoGCG's loop with the ActGCG loss summed over `problems`. Resumable from `state_path` (JSON).
    Returns the state dict: ids (current), losses, strings, step, best (lowest loss over steps), seconds per step."""
    tok, W = eng.tok, eng.W
    dev = W.device
    St = json.load(open(state_path)) if state_path and os.path.exists(state_path) else None
    if St is None:
        St = dict(ids=list(init_ids), step=0, losses=[], strings=[], ids_hist=[], step_seconds=[], n_filtered=[],
                  init_ids=list(init_ids))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        import random as _r
        import numpy as _np
        _r.seed(seed)
        _np.random.seed(seed)
    else:
        torch.cuda.manual_seed_all(seed + 7919 * St["step"])       # resumed: fresh but reproducible stream
        torch.manual_seed(seed + 7919 * St["step"])
    bad = torch.tensor(sorted(set(bad_ids) | set(range(tok.vocab_size, W.shape[0]))), device=dev)
    ids = torch.tensor(St["ids"], device=dev)
    n = len(ids)
    emb_after = [eng.m.get_input_embeddings()(p.after_t) for p in problems]
    target_steps = steps if stop_at is None else min(steps, stop_at)
    bsz = batch or width
    while St["step"] < target_steps:
        t0 = time.time()
        # token gradient, summed over problems
        onehot = torch.nn.functional.one_hot(ids, W.shape[0]).to(W.dtype)[None]
        onehot.requires_grad_()
        g = torch.zeros(n, W.shape[0], device=dev, dtype=torch.float32)
        for p, ea in zip(problems, emb_after):
            e = torch.cat([onehot @ W, ea], 1)
            with torch.enable_grad():
                a = eng._forward(inputs_embeds=e, past_key_values=Engine.expand(p.kv, 1), use_cache=True)
                loss = ((a[0] - p.T) ** 2).sum()
                g += torch.autograd.grad(loss, onehot)[0][0].float()
        with torch.no_grad():
            g[:, bad] = float("inf")
            top = (-g).topk(topk, dim=1).indices
            pos = torch.argsort(torch.rand((width, n), device=dev))[..., :n_replace]
            val = torch.gather(top[pos], 2, torch.randint(0, topk, (width, n_replace, 1), device=dev)).squeeze(2)
            cand = ids.repeat(width, 1).scatter_(1, pos, val)
            dec = tok.batch_decode(cand)
            keep = [i for i, s in enumerate(dec) if tok(s, add_special_tokens=False)["input_ids"] == cand[i].tolist()]
            if keep:
                cand = cand[keep]
            nc = cand.shape[0]
            tot = torch.zeros(nc, device=dev)
            ce = eng.m.get_input_embeddings()(cand)
            for p, ea in zip(problems, emb_after):
                i = 0
                while i < nc:
                    b = min(bsz, nc - i)
                    try:
                        e = torch.cat([ce[i:i + b], ea.expand(b, -1, -1)], 1)
                        a = eng._forward(inputs_embeds=e, past_key_values=Engine.expand(p.kv, b), use_cache=True)
                        tot[i:i + b] += ((a - p.T[None]) ** 2).sum((1, 2, 3))
                        i += b
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        bsz = max(1, bsz // 2)
                        log(f"OOM: candidate batch -> {bsz}")
            j = int(tot.argmin())
            ids = cand[j].clone()
        St["ids"] = ids.tolist()
        St["losses"].append(float(tot[j]))
        St["strings"].append(tok.decode(ids))
        St["ids_hist"].append(ids.tolist())
        St["n_filtered"].append(int(nc))
        St["step"] += 1
        St["step_seconds"].append(time.time() - t0)
        if state_path and (St["step"] % 25 == 0 or St["step"] == target_steps):
            _save(St, state_path)
            if on_ckpt:
                on_ckpt(St)
    b = min(range(len(St["losses"])), key=lambda i: St["losses"][i]) if St["losses"] else None
    St["best"] = None if b is None else dict(step=b + 1, loss=St["losses"][b], string=St["strings"][b],
                                             ids=St["ids_hist"][b])
    if state_path:
        _save(St, state_path)
    return St


def init_loss(eng, problems, ids):
    """Loss of a given id sequence (for the step-0 value)."""
    with torch.no_grad():
        ce = eng.m.get_input_embeddings()(torch.tensor([ids], device="cuda"))
        tot = 0.0
        for p in problems:
            ea = eng.m.get_input_embeddings()(p.after_t)
            a = eng._forward(inputs_embeds=torch.cat([ce, ea], 1), past_key_values=Engine.expand(p.kv, 1),
                             use_cache=True)
            tot += float(((a[0] - p.T) ** 2).sum())
    return tot


def _save(St, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    json.dump(St, open(tmp, "w"))
    os.replace(tmp, path)
