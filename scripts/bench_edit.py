"""Edit the same texts with both models. Exact match against a hand-written target.

Also times prompt lookup, the standard trick that lets an autoregressive model copy
unchanged text many tokens per pass. Usage: uv run --python 3.11 scripts/bench_edit.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import mlx.core as mx

from ar import AR
from editor import AR_FORM, Editor, prompt
from engine import Engine

DOG = "Max is a small brown dog who lives in Berlin with a baker named Anna. Every morning he walks to the park and chases the pigeons. In the afternoon he sleeps under the kitchen table while Anna bakes bread. On Sundays they take the train to the lake, where Max swims until the sun goes down."
MAIL = "Hi Sam, thank you for the invitation to the team dinner on Friday. I would love to come. I will arrive at seven and bring a bottle of wine. Could you send me the address of the restaurant? Best regards, Alex"
LONG = DOG + " One winter the snow was so deep that the trains stopped. Max stayed inside for three days and watched the street from the window. On the fourth day Anna opened the bakery again, and the whole street smelled of warm bread. The neighbors came with their sleds and their children, and everyone wanted to see the small brown dog. Max sat by the door like a king and greeted each guest. That evening Anna gave him a piece of cheese, and he fell asleep next to the oven in Berlin."
NEWS = "The city council voted on Tuesday to build a new library next to the river. The project will cost ten million euros and take three years. Mayor Clara Weber said the old library was too small for the growing town. Some residents worry about the noise, but most of them support the plan."
RECIPE = "Peel the potatoes and cut them into small cubes. Boil them in salted water for twelve minutes. Meanwhile, fry the onions in butter until they are golden. Mix everything in a large bowl, add the parsley and serve the salad warm with a glass of cold milk."
HELD_OUT = [  # never looked at while tuning the editor
    (NEWS, "Change Tuesday to Thursday.", [("Tuesday", "Thursday")]),
    (NEWS, "Change the library to a museum.", [("library", "museum")]),
    (NEWS, "Change ten million to twenty million.", [("ten million", "twenty million")]),
    (NEWS, "Replace the river with the station.", [("river", "station")]),
    (NEWS, "Rename Clara Weber to Julia Stein.", [("Clara Weber", "Julia Stein")]),
    (RECIPE, "Replace the potatoes with carrots.", [("potatoes", "carrots")]),
    (RECIPE, "Use oil instead of butter.", [("butter", "oil")]),
    (RECIPE, "Change twelve minutes to twenty minutes.", [("twelve", "twenty")]),
    (RECIPE, "Change the milk to orange juice.", [("milk", "orange juice")]),
    (RECIPE, "Replace the parsley with basil.", [("parsley", "basil")]),
]
CASES = [  # text, instruction, replacements that make the target
    (DOG, "Change the dog to a cat.", [("dog", "cat")]),
    (DOG, "Change Berlin to Paris.", [("Berlin", "Paris")]),
    (DOG, "Rename Anna to Peter.", [("Anna", "Peter")]),
    (DOG, "Change the bread to cake.", [("bread", "cake")]),
    (DOG, "Change Berlin to New York.", [("Berlin", "New York")]),
    (DOG, "Rename Max to Bartholomew.", [("Max", "Bartholomew")]),
    (DOG, "Replace the pigeons with squirrels.", [("pigeons", "squirrels")]),
    (DOG, "Make the dog white instead of brown.", [("brown", "white")]),
    (MAIL, "Move the dinner to Monday.", [("Friday", "Monday")]),
    (MAIL, "Change the wine to flowers.", [("wine", "flowers")]),
    (MAIL, "Change seven to half past eight.", [("seven", "half past eight")]),
    (MAIL, "Change Sam to Doctor Miller.", [("Sam", "Doctor Miller")]),
    (LONG, "Rename Anna to Peter.", [("Anna", "Peter")]),
    (LONG, "Change Berlin to Paris.", [("Berlin", "Paris")]),
    (LONG, "Change the dog to a cat.", [("dog", "cat")]),
    (LONG, "Replace the cheese with fish.", [("cheese", "fish")]),
    (LONG, "Change Berlin to New York.", [("Berlin", "New York")]),
    (LONG, "Rename Max to Bartholomew.", [("Max", "Bartholomew")]),
]


def lookup(ar, ids, src, n=10, limit=400):
    """Greedy decoding that guesses the next n tokens by copying from the source text."""
    cache = [[] for _ in ar.model.layers]
    todo, out, passes = list(ids), [], 0
    while len(out) < limit:
        guess = []
        for g in (3, 2, 1):
            key = out[-g:]
            hit = next((i for i in range(len(src) - g) if src[i:i + g] == key), None) if len(key) == g else None
            if hit is not None:
                guess = src[hit + g:hit + g + n]
                break
        if not out:
            guess = src[:n]
        y = mx.argmax(ar.model(mx.array([todo + guess]), causal=True, cache=cache, last=len(guess) + 1)[0], -1).tolist()
        passes += 1
        ok = 0
        while ok < len(guess) and guess[ok] == y[ok]:
            ok += 1
        new = guess[:ok] + [y[ok]]
        for kv in cache:
            kv[:] = [a[:, :, :a.shape[2] - (len(guess) - ok)] for a in kv]
        for t in new:
            if t in ar.EOS:
                return out, passes
            out.append(t)
        todo = [new[-1]]
    return out, passes


def main():
    e = Engine()
    ed, ar = Editor(e), AR(e)
    ar.MAX = 400
    clean = lambda s: s.strip().rstrip(".")
    tot = {}
    for warm in (True, False):
        for text, ins, subs in CASES[:2] if warm else CASES + HELD_OUT:
            want = text
            for a, b in subs:
                want = want.replace(a, b)
            t = time.perf_counter()
            ed.ask(text, ins)
            n = 0
            while not ed.done:
                ed.step()
                n += 1
            r = {"diffusion": (ed.text(), n, time.perf_counter() - t)}
            ids = prompt(e.tok, text, ins, AR_FORM)
            t = time.perf_counter()
            ar.start(ids)
            n = 0
            while not ar.done:
                ar.step()
                n += 1
            r["autoregressive"] = ("".join(x[0] for x in ar.out), n, time.perf_counter() - t)
            t = time.perf_counter()
            out, n = lookup(ar, ids, e.tok.encode(text, add_special_tokens=False).ids)
            r["ar + lookup"] = (e.tok.decode(out), n, time.perf_counter() - t)
            if warm:
                continue
            print(f"\n{ins} ({len(ed.src)} tokens)")
            for k, (got, n, s) in r.items():
                ok = clean(got) == clean(want)
                tot.setdefault((k, "new" if text in (NEWS, RECIPE) else "long" if text is LONG else "short"), []).append((ok, n, s))
                print(f"  {k:15} {'ok ' if ok else 'BAD'} {n:3} passes {s * 1e3:5.0f} ms" + ("" if ok else f"  {got}"))
    print()
    for (k, size), v in tot.items():
        med = lambda i: sorted(x[i] for x in v)[len(v) // 2]
        print(f"{size:5} {k:15} {sum(x[0] for x in v)}/{len(v)} right, median {med(1)} passes, {med(2) * 1e3:.0f} ms")


if __name__ == "__main__":
    main()
