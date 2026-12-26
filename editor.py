"""Edit an existing text with masked diffusion, in place.

The canvas starts as the original text, not as blanks. One edit is:
  1. look:  hide every other token (twice, so all get a turn) and also the whole text.
            Tokens the model would no longer write under the instruction are suspects.
  2. fill:  mask the suspects and predict them. Most come back unchanged. The rest are edits.
  3. fit:   a replacement can need more or fewer tokens than the original, so holes of
            several widths are filled side by side and the most natural one is kept.

Every call to `step()` is one forward pass (a small batch in look and fit).
"""

import math
import time

import mlx.core as mx

from engine import EOS, MASK, PAD

SYSTEM = "You edit text. Apply the instruction and return the full edited text, changing nothing else."


FORM = "Text:\n{text}\n\nInstruction: {ins}"


AR_FORM = "{text}\n\n{ins}"      # each model gets the wording it scored best with


def prompt(tok, text, instruction, form=None):
    text, instruction = (s.replace("<|", "< |") for s in (text, instruction))
    return tok.encode(
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{(form or FORM).format(text=text, ins=instruction)}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n").ids


class Editor:
    COMMIT = 0.75       # write every token at least this confident, and always the best one
    KEEP = 0.8          # a visible-context probability below this makes a token a suspect
    LOYAL = 20          # the original token wins unless another is this many times likelier
                        # (words that appear in the instruction are exempt)
    WIDTHS = (1, 2)     # hole sizes to try, relative to the original
    GROUPS = 2          # at most this many different phrases get the width search
    FINE = -0.7         # accept a replacement as is if no token in or beside it scores below this
    GAIN = 0.25         # nats per token a new width must win by

    def __init__(self, engine):
        self.tok, self.model = engine.tok, engine.model
        self.done, self.c = True, []

    def ask(self, text, instruction):
        self.ids = prompt(self.tok, text, instruction)
        self.src = self.tok.encode(text, add_special_tokens=False).ids
        self.asked = {t for s in (instruction, " " + instruction) for t in self.tok.encode(s, add_special_tokens=False).ids} - set(self.src)
        self.c = self.src + [EOS]
        self.conf = [1.0] * len(self.c)
        self.prefix, self.phase, self.done = None, "look", False

    def _probs(self, rows):
        """Rows may differ in length; short ones are padded after their end token."""
        n = max(map(len, rows))
        x = [r + [PAD] * (n - len(r)) for r in rows]
        if self.prefix is None:
            cache = [[] for _ in self.model.layers]
            y = self.model(mx.array([self.ids + r for r in x]), cache=cache, last=n)
            P = len(self.ids)
            self.prefix = [(k[:1, :, :P], v[:1, :, :P]) for k, v in cache]
        else:
            cache = [[mx.broadcast_to(a, (len(x), *a.shape[1:])) for a in kv] for kv in self.prefix]
            y = self.model(mx.array(x), cache=cache, last=n)
        y = y.astype(mx.float32)
        for t in (MASK, EOS, PAD):      # the end is placed by us, never predicted
            y[..., t] = -math.inf
        return mx.softmax(y, -1)

    def _best(self, p):
        ids, top = mx.argmax(p, -1), mx.max(p, -1)
        mx.eval(ids, top, self.prefix)
        return ids.tolist(), top.tolist()

    def step(self):
        t = time.perf_counter()
        phase = self.phase
        getattr(self, "_" + phase)()
        return {"phase": phase, "ms": (time.perf_counter() - t) * 1e3}

    def _look(self):
        c, n = self.c, len(self.src)
        # The blank canvas goes first, so the cached prompt has never seen the old text.
        blank = self._probs([[MASK] * n + [EOS]])[0, :n]
        halves = [[MASK if i < n and i % 2 == h else t for i, t in enumerate(c)] for h in (0, 1)]
        p = self._probs(halves)
        near = mx.stack([p[i % 2, i] for i in range(n)])
        mine = mx.array(self.src)[:, None]
        near_own = mx.take_along_axis(near, mine, 1)[:, 0]
        far_own = mx.take_along_axis(blank, mine, 1)[:, 0]
        mx.eval(near_own, far_own)
        far, far_top = self._best(blank)
        near_own, far_own = near_own.tolist(), far_own.tolist()
        self.holes = [i for i in range(n) if near_own[i] < self.KEEP
                      or (far[i] != self.src[i] and far_top[i] > 0.3)]
        for i in self.holes:
            c[i] = MASK
        self.phase = "fill"
        self._finish(not self.holes)

    def _write(self, c, conf, ids, top):
        holes = [i for i, t in enumerate(c) if t == MASK]
        if holes:
            best = max(holes, key=lambda i: top[i])
            for i in holes:
                if i == best or top[i] >= (self.COMMIT if self.phase == "fill" else 0.4):
                    c[i], conf[i] = ids[i], top[i]

    def _fill(self):
        p = self._probs([self.c])[0]
        n = len(self.src)
        own = mx.take_along_axis(p[:n], mx.array(self.src)[:, None], 1)[:, 0]
        mx.eval(own)
        ids, top = self._best(p)
        for i, o in enumerate(own.tolist()):      # when in doubt, the original word stays
            if ids[i] not in self.asked and o * self.LOYAL > top[i]:
                ids[i], top[i] = self.src[i], max(o, self.COMMIT)
        self._write(self.c, self.conf, ids, top)
        if MASK not in self.c:
            self.phase = "proof"
            self._finish(self.c[:-1] == self.src)

    def _proof(self):
        """Hide each replacement with its neighbours. If it does not read well, try other widths."""
        self._plan()
        if self.done:
            return
        s = self._score(self.rows[:1], self.meta[:1])[0]
        self.scores = self.worst
        if self.worst > self.FINE:
            self._finish(True)

    def _plan(self):
        """Group the real changes by what they replaced and set up the width search."""
        spans, i = [], 0
        while i < len(self.src):
            j = i
            while j < len(self.src) and self.c[j] != self.src[j]:
                j += 1
            if j > i:
                spans.append((i, j))
            i = max(j, i + 1)
        # Only phrases that got a word from the instruction can need more room.
        kinds = list(dict.fromkeys(tuple(self.src[a:b]) for a, b in spans if self.asked & set(self.c[a:b])))[:self.GROUPS]
        if not kinds:
            return self._finish(True)
        self.rows, self.meta = [], []
        for kind, d in [(None, 0)] + [(k, d) for k in kinds for d in self.WIDTHS if len(k) + d > 0]:
            row, conf, at, last = [], [], [], 0
            for a, b in spans:
                row += self.c[last:a]
                conf += self.conf[last:a]
                hit = tuple(self.src[a:b]) == kind
                w = b - a + (d if hit else 0)
                at.append((len(row), w))
                row += [MASK] * w if hit else self.c[a:b]
                conf += [0.0] * w if hit else self.conf[a:b]
                last = b
            self.rows.append(row + self.c[last:])
            self.meta.append((kind, d, conf + self.conf[last:], at))
        self.spans = spans
        self.phase = "fit"

    def _fit(self):
        rows = self.rows
        if any(MASK in r for r in rows):
            p = self._probs(rows)
            ids, top = self._best(p)
            for r, m, i, t in zip(rows, self.meta, ids, top):
                self._write(r, m[2], i, t)
            return
        self._choose(self._score(rows, self.meta))

    def _score(self, rows, meta):
        hid = []
        for r, (_, _, _, at) in zip(rows, meta):
            h = list(r)
            for a, w in at:
                for i in range(max(0, a - 1), min(len(r) - 1, a + w + 1)):
                    h[i] = MASK
            hid.append(h)
        p = self._probs(hid)
        s = []
        for k, (r, h) in enumerate(zip(rows, hid)):
            at = [i for i, t in enumerate(h) if t == MASK]
            s.append(mx.log(p[k, mx.array(at), mx.array([r[i] for i in at])] + 1e-9))
            if k == 0:
                self.worst = s[0].min().item()
            s[-1] = s[-1].mean()
        return mx.stack(s).tolist()

    def _choose(self, s):
        rows = self.rows
        pick = {}
        for k in range(1, len(rows)):
            kind = self.meta[k][0]
            if s[k] > s[0] + self.GAIN and s[k] > s[pick.get(kind, 0)]:
                pick[kind] = k
        c, conf, last = [], [], 0
        for n, (a, b) in enumerate(self.spans):
            k = pick.get(tuple(self.src[a:b]), 0)
            x, w = self.meta[k][3][n]
            c += self.c[last:a] + rows[k][x:x + w]
            conf += self.conf[last:a] + self.meta[k][2][x:x + w]
            last = b
        self.c, self.conf = c + self.c[last:], conf + self.conf[last:]
        self._finish(True)

    def _finish(self, yes):
        if yes:
            self.phase, self.done = "idle", True

    def text(self):
        return self.tok.decode([t for t in self.c if t not in (MASK, EOS, PAD)])

    def pieces(self):
        return [[None if t == MASK else self.tok.decode([t]), round(p, 3)]
                for t, p in zip(self.c, self.conf) if t not in (EOS, PAD)]
