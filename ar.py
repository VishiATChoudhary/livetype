"""Autoregressive baseline: stock Qwen3 0.6B, greedy, restarted on every keystroke.

Same architecture, same prompt, same MLX code as the diffusion side. It gets a normal
KV cache, plus the prompt prefix shared with the previous question is reused, so the
baseline is not handicapped.
"""

import time
from pathlib import Path

import mlx.core as mx

from model import load


class AR:
    MAX = 40
    EOS = (151645, 151643)

    def __init__(self, engine, path=Path(__file__).parent / "models/ar"):
        self.e, self.model = engine, load(path)
        self.cache, self.ids, self.out, self.done = None, [], [], True

    def ask(self, q):
        self.start(self.e.prompt(q))

    def start(self, new, limit=None):
        self.limit = limit or self.MAX
        k = 0
        if self.cache:
            while k < min(len(new) - 1, len(self.ids)) and new[k] == self.ids[k]:
                k += 1
            for kv in self.cache:
                kv[:] = [a[:, :, :k] for a in kv] if k else []
        else:
            self.cache = [[] for _ in self.model.layers]
        self.ids, self.todo = new, new[k:]
        self.out, self.done = [], False

    def step(self):
        t = time.perf_counter()
        p = mx.softmax(self.model(mx.array([self.todo]), causal=True, cache=self.cache, last=1)[0, -1].astype(mx.float32))
        tok = mx.argmax(p)
        mx.eval(tok, p, self.cache)
        tok, conf = tok.item(), p[tok].item()
        if tok in self.EOS or len(self.out) >= self.limit:
            self.done = True
        else:
            self.out.append([self.e.tok.decode([tok]), round(conf, 3)])
            self.todo = [tok]
        return (time.perf_counter() - t) * 1e3
