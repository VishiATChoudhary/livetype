"""Type questions at the engine, a few steps per keystroke, and score the settled answer.

usage: simulate.py policy [steps_per_key] [cache|nocache]
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import Engine, MASK

A, B = "What is the capital of Austria?", "What is the capital of Australia?"
def edit(a, b):
    """Backspace from a to the common prefix, then type b."""
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    return [a[:i] for i in range(len(a) - 1, k - 1, -1)] + [b[:i] for i in range(k + 1, len(b) + 1)]
def jump(a, b): return [b]                       # paste: hardest case for anchoring
CASES = [  # start, edited, expected word in final answer, how
    (A, B, "Canberra", edit), (B, A, "Vienna", edit), (A, B, "Canberra", jump), (B, A, "Vienna", jump),
    ("Who wrote Hamlet?", "Who wrote Harry Potter?", "Rowling", edit),
    ("What color is the sky?", "What color is a banana?", "yellow", jump),
    ("What is the opposite of hot?", "What is the opposite of happy?", "sad", edit),
    ("What is the largest planet?", "What is the smallest planet?", "Mercury", jump),
    ("What is the capital of France?", "What is the currency of Japan?", "yen", edit),
    ("What do bees make?", "What do cows eat?", "grass", edit),
]
if __name__ == "__main__":
    policy = sys.argv[1]; per = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    e = Engine(policy=policy, prefix_cache=(sys.argv[3:] or ["cache"])[0] == "cache")
    ok = tot = 0; ms = {}; settle = []; keep = []
    def run(q, limit):
        n = 0
        e.ask(q)
        while not e.settled and n < limit:
            s = e.step(); n += 1
            ms.setdefault(s["kind"], []).append(s["ms"])
            if s["kind"] == "look" and s["live"]: keep.append(1 - s["stale"] / s["live"])
        return n
    for a, b, want, how in CASES:
        e.clear(); run(a, 80); first = e.text(); r0 = e.resets
        for q in how(a, b)[:-1]: run(q, per)
        n = run(b, 80); settle.append(n)
        got = e.text(); hit = want.lower() in got.lower(); ok += hit; tot += 1
        print(f"{'ok ' if hit else 'BAD'} {how.__name__:4} {first!r} -> {got!r}  settle={n} resets={e.resets-r0}")
    med = lambda v: sorted(v)[len(v) // 2]
    print(f"== {policy}: {ok}/{tot}, median settle steps {med(settle)}, tokens kept per edit {sum(keep)/len(keep):.0%},",
          ", ".join(f"{k} {med(v):.0f} ms" for k, v in ms.items()))
