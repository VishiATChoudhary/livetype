"""Speed and quality of from-scratch denoising at several step counts."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import mlx.core as mx
from tokenizers import Tokenizer
from model import load

MASK = 151669
tok = Tokenizer.from_file(str(ROOT / "models/mdlm/tokenizer.json"))
m = load(ROOT / "models/mdlm")
SYS = "You are a helpful AI assistant."

def prompt(q, sys_=SYS):
    return tok.encode(f"<|im_start|>system\n{sys_}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").ids

def gen(q, n=40, steps=8, sys_=SYS):
    p = prompt(q, sys_); c = [MASK] * n; ts = []
    for s in range(steps):
        t = time.perf_counter()
        pr = mx.softmax(m(mx.array([p + c]), last=n)[0].astype(mx.float32), -1)
        ids, conf = mx.argmax(pr, -1), mx.max(pr, -1)
        mx.eval(ids, conf); ids, conf = ids.tolist(), conf.tolist()
        ts.append((time.perf_counter() - t) * 1e3)
        masked = [i for i in range(n) if c[i] == MASK]
        k = -(-len(masked) // (steps - s))
        for i in sorted(masked, key=lambda i: -conf[i])[:k]: c[i] = ids[i]
    return tok.decode(c, skip_special_tokens=False), ts

if __name__ == "__main__":
    QS = ["What is the capital of Austria?", "What is the capital of Australia?", "What is the capital of Au", "Why is the sky blue?",
          "How do I boil an egg?", "Who wrote Hamlet?", "What do bees eat?", "Name three planets."]
    gen(QS[0])
    for steps in (4, 10, 40):
        for q in QS:
            out, ts = gen(q, steps=steps)
            print(f"[{steps:2} steps, {sorted(ts)[len(ts)//2]:.1f} ms] {q} => {out.replace('<|endoftext|>','_')!r}")
