"""Live masked diffusion: one canvas that survives edits to the question.

Every call to `step()` is exactly one model forward pass, so the caller can drop
in a new question between any two steps.

How an edit works (policy "drift"):
  1. "Blank look": run the new question with a fully masked canvas. Nothing of the
     old answer is visible, so these predictions cannot be anchored to it.
  2. Each kept token has a reference probability from the blank look that was
     current when it was written. If its probability under the new question fell
     by more than DRIFT nats, it is stale and gets re-masked.
     So is a token the blank look confidently contradicts (CLASH).
  3. If more than RESET of the answer is stale, the whole canvas is re-masked.
  4. Denoise the holes. The surviving tokens stay visible as context.

Once the canvas is full, "checks" hide half the answer at a time and ask the model
to predict it back. Tokens it disagrees with are re-masked and tried again. A finished
answer that inherited tokens and still clashes with the blank look is rewritten once.
"""

import math
import time
from pathlib import Path

import mlx.core as mx
from tokenizers import Tokenizer

from model import load

MASK, EOS, PAD = 151669, 151645, 151643
SYSTEM = "Answer in a few words."


class Engine:
    N = 40          # canvas length in tokens
    COMMIT = 0.75   # write every token at least this confident, and always the best one
    DRIFT = 0.7     # nats of lost probability before a kept token counts as stale
    CLASH = 2.0     # nats by which a confident blank look must disagree to evict a token
    SUSPECT = 1.0   # regret above which a finished answer gets one full rewrite
    RESET = 0.6     # stale share that triggers a full reset
    CHECK = 0.10    # re-mask a token when its hidden-half probability is below this
    MAX_ROUNDS = 3  # check and repair rounds before the answer counts as settled

    def __init__(self, path=Path(__file__).parent / "models/mdlm", policy="drift", prefix_cache=True):
        self.tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        self.model = load(path)
        self.policy, self.prefix_cache = policy, prefix_cache
        self.clear()

    def clear(self):
        n = self.N
        self.q, self.prefix = None, None
        self.c, self.conf, self.ref = [MASK] * n, [0.0] * n, [0.0] * n
        self.phase, self.rounds, self.resets, self.fresh = "idle", 0, 0, False

    # model plumbing
    def prompt(self, q):
        # Same text the model's chat template yields with enable_thinking=False. Special
        # tokens typed by the user are defused so they stay plain text.
        q = q.replace("<|", "< |")
        return self.tok.encode(
            f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n").ids

    def probs(self, canvases):
        """Softmax over the vocabulary at each canvas position, for a batch of canvases.

        The first pass after an edit processes prompt plus canvas and keeps the prompt's
        keys and values. Later passes reuse them (the Fast-dLLM approximation), which
        roughly halves the work.
        """
        B, n = len(canvases), self.N
        if self.prefix is None:
            cache = [[] for _ in self.model.layers]
            logits = self.model(mx.array([self.ids + c for c in canvases]), cache=cache, last=n)
            if self.prefix_cache:
                P = len(self.ids)
                self.prefix = [(k[:1, :, :P], v[:1, :, :P]) for k, v in cache]
                mx.async_eval(self.prefix)
        else:
            cache = [[mx.broadcast_to(a, (B, *a.shape[1:])) for a in kv] for kv in self.prefix]
            logits = self.model(mx.array(canvases), cache=cache, last=n)
        logits = logits.astype(mx.float32)
        # never predict the mask token itself
        logits[..., MASK] = -math.inf
        return mx.softmax(logits, -1)

    def ask(self, q):
        """Point the engine at a new question. The canvas is kept."""
        self.q, self.ids, self.prefix = q, self.prompt(q), None
        self.phase, self.rounds, self.fresh = "look", 0, False
        if self.policy == "scratch":
            self.c = [MASK] * self.N

    # one forward pass
    def step(self):
        t = time.perf_counter()
        ev = {"look": self._look, "denoise": self._denoise, "check": self._check}[self.phase]()
        return {**ev, "ms": (time.perf_counter() - t) * 1e3, "phase": self.phase}

    @property
    def settled(self):
        return self.phase == "idle"

    def _look(self):
        old = [0 if t == MASK else t for t in self.c]
        p = self.probs([[MASK] * self.N])[0]
        ids, top = mx.argmax(p, -1), mx.max(p, -1)
        kept = mx.take_along_axis(p, mx.array(old)[:, None], 1)[:, 0]
        mx.eval(ids, top, kept)
        self.blank = p
        ids, top, kept = ids.tolist(), top.tolist(), kept.tolist()
        L = self.length()
        live = [i for i in range(L) if self.c[i] != MASK]
        if self.policy == "drift":
            lost = lambda a, i: math.log((a + 1e-9) / (kept[i] + 1e-9))
            stale = [i for i in live if ids[i] != self.c[i] and (
                lost(self.ref[i], i) > self.DRIFT or (top[i] > 0.5 and lost(top[i], i) > self.CLASH))]
        elif self.policy == "lowconf":   # naive: least confident 30 percent
            stale = sorted(live, key=lambda i: kept[i])[: math.ceil(0.3 * len(live))]
        else:
            stale = []
        reset = bool(live) and len(stale) >= self.RESET * len(live) and self.policy != "keep"
        if reset:
            self.resets += 1
            stale = live
        self.fresh = reset or not live      # nothing of an older answer is left
        for i in stale:
            self.c[i] = MASK
        if stale or not live:
            # the ending belongs to the old sentence: reopen it
            for i in range(L, self.N):
                self.c[i] = MASK
        for i in range(L):
            if self.c[i] != MASK:
                self.conf[i] = kept[i] if kept[i] > self.conf[i] else self.conf[i]
        # the blank look is itself a denoising step when the canvas is empty
        if all(t == MASK for t in self.c):
            self._write(ids, top)
        self.phase = "denoise" if MASK in self.c else "check"
        return {"kind": "look", "stale": len(stale), "live": len(live), "reset": reset}

    def _denoise(self):
        p = self.probs([self.c])[0]
        ids, top = mx.argmax(p, -1), mx.max(p, -1)
        mx.eval(ids, top)
        self._write(ids.tolist(), top.tolist())
        if MASK not in self.c:
            self.phase = "check"
        return {"kind": "denoise"}

    def _write(self, ids, top):
        """Commit confident predictions into masked slots."""
        n, wrote = self.N, []
        holes = [i for i in range(n) if self.c[i] == MASK]
        # An ending may only be written once everything before it is. Otherwise the model
        # grabs easy padding first and squeezes the answer to nothing.
        first = holes[0]
        if ids[first] in (EOS, PAD):
            self._end(first, top[first])
            wrote = [first]
        else:
            cand = [i for i in holes if ids[i] not in (EOS, PAD)]
            best = max(cand, key=lambda i: top[i] * 0.97 ** (i - first))
            for i in cand:
                twin = i > 0 and self.c[i - 1] == ids[i]   # parallel writes love to stutter
                if i == best or (top[i] >= self.COMMIT and not twin):
                    self.c[i], self.conf[i] = ids[i], top[i]
                    wrote.append(i)
        ref = mx.take_along_axis(self.blank, mx.array([0 if t == MASK else t for t in self.c])[:, None], 1)[:, 0].tolist()
        for i in wrote:
            self.ref[i] = ref[i]

    def _end(self, i, conf):
        for j in range(i, self.N):
            self.c[j], self.conf[j] = (EOS if j == i else PAD), conf

    def _check(self):
        """Hide even then odd tokens, and see whether the model would write them again."""
        L = min(self.length() + 1, self.N)
        halves = [[MASK if i < L and i % 2 == h else t for i, t in enumerate(self.c)] for h in (0, 1)]
        p = self.probs(halves)
        rows = mx.stack([p[i % 2, i] for i in range(L)])
        mine = mx.take_along_axis(rows, mx.array(self.c[:L])[:, None], 1)[:, 0]
        top, ids = mx.max(rows, -1), mx.argmax(rows, -1)
        mx.eval(mine, top, ids)
        mine, ids = mine.tolist(), ids.tolist()
        self.rounds += 1
        self.conf[:L] = mine
        bad = [i for i in range(L) if mine[i] < self.CHECK and ids[i] != self.c[i]]
        reset = len(bad) >= self.RESET * L and self.rounds < self.MAX_ROUNDS
        if reset:
            self.resets += 1
            self.fresh = True
            self.c = [MASK] * self.N
            self.phase = "denoise"
        elif bad and self.rounds < self.MAX_ROUNDS:
            lo = min(bad)
            for i in bad:
                self.c[i] = MASK
            for i in range(self.length_after(lo), self.N):
                self.c[i] = MASK
            self.phase = "denoise"
        else:
            # Typing has paused and the answer is finished. If any of it was inherited and the
            # blank look still disagrees, assume it is anchored and write it again from nothing.
            if self.policy == "drift" and not self.fresh and self.regret > self.SUSPECT:
                self.c = [MASK] * self.N
                self.fresh, reset, self.rounds, self.phase = True, True, 0, "denoise"
                self.resets += 1
            else:
                self.phase = "idle"
        return {"kind": "check", "stale": len(bad), "live": L, "reset": reset}

    @property
    def regret(self):
        """How much the blank look, which never saw this answer, would rather say something else.

        Nats between its favourite token and ours, weighted towards slots where it is sure.
        """
        L = min(self.length() + 1, self.N)
        p = self.blank[:L]
        mine = mx.take_along_axis(p, mx.array(self.c[:L])[:, None], 1)[:, 0]
        top = mx.max(p, -1)
        gap = mx.minimum(mx.log(top / (mine + 1e-9)), 5)
        return ((gap * top**2).sum() / (top**2).sum()).item()

    # views
    def length_after(self, lo):
        return next((i for i in range(lo, self.N) if self.c[i] in (EOS, PAD)), self.N)

    def length(self):
        return self.length_after(0)

    def text(self):
        return self.tok.decode([t for t in self.c[: self.length()] if t != MASK]).strip()

    def pieces(self):
        """Canvas as [text or None, confidence] up to the end of the answer."""
        out, run = [], []
        for t, p in zip(self.c[: self.length()], self.conf):
            out.append([None if t == MASK else self.tok.decode([t]), round(p, 3)])
        return out
