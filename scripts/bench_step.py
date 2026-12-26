"""Interleaved timing of forward pass variants, so background GPU load hits all of them equally."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
from engine import Engine, MASK
e = Engine(); e.ask("What is the capital of Australia?")
c = [MASK] * e.N
def full():
    e.prefix = None; e.prefix_cache = False; return e.probs([c])
def fullargs():
    return mx.argmax(e.model(mx.array([e.ids + c]), last=e.N), -1)
def cached(): return e.probs([c])
def cached2(): return e.probs([c, c])
e.prefix_cache = True; mx.eval(e.probs([c])); pf = e.prefix
T = {}
for r in range(40):
    for f in (fullargs, full, cached, cached2):
        e.prefix = pf; e.prefix_cache = True
        t = time.perf_counter(); p = f(); mx.eval(p if f is fullargs else (mx.argmax(p, -1), mx.max(p, -1))); T.setdefault(f.__name__, []).append((time.perf_counter() - t) * 1e3)
print("prompt", len(e.ids), "canvas", e.N)
for k, v in T.items(): v = sorted(v[5:]); print(f"{k:9} min {v[0]:.1f}  median {v[len(v)//2]:.1f}  p90 {v[int(len(v)*.9)]:.1f}")
