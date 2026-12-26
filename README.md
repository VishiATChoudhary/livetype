# livetype

An LLM answer that rewrites itself while you are still typing the question. The answer is
a fixed canvas of 40 tokens that a text diffusion model keeps editing in place.

![Typing](docs/typing.jpg)

## Run

```
./run.sh
```

Then open http://127.0.0.1:8737. The first run downloads about 3 GB of weights. Needs an
Apple silicon Mac and [uv](https://docs.astral.sh/uv/). Add `?autoplay` to the URL to start
the self-typing script, and `?compare` to show the autoregressive model next to it.

## What happens on a keystroke

1. **Blank look.** The new question is run with a fully masked canvas. The old answer is not
   visible to the model, so it cannot bias this pass.
2. **Evict.** A kept token is re-masked if its probability fell since it was written, or if
   the blank look confidently wants something else there. If 60% go, everything goes.
3. **Denoise.** Each pass writes every token above 75% confidence, and at least one.
4. **Check.** Once full, half the tokens are hidden at a time and predicted back. Weak ones
   are re-masked and tried again.
5. **Rewrite.** If typing has paused and the answer still clashes with the blank look, it is
   assumed to be anchored to an old question and is written again from nothing, once.

Every step is one forward pass, and a new keystroke takes over between passes. All answers
come from the model. Autoplay only types.

## Measured on a MacBook with M5 (10 GPU cores, 24 GB)

Real key events at about 9 per second, in headless Chrome, with other apps also using the GPU.

| | median | p90 | best |
|---|---|---|---|
| One denoising step | 28 ms | 38 ms | 26 ms |
| Keystroke to first visible change | 60 ms | 76 ms | 32 ms |
| Last keystroke to settled answer | 95 ms | 1510 ms | 82 ms |

"First visible change" is timed from the input event to the next animation frame, only for
keystrokes that changed the answer (149 samples). The settle row has 11 samples. During
heavier GPU load, steps took 45 to 95 ms. Repeat with `uv run scripts/measure_browser.py`
while the server is running (it needs Google Chrome).

## Does re-masking work?

`uv run scripts/simulate.py <policy>` types 20 questions (10 of them edits of the previous
one) with 3 steps per keystroke, and looks for an expected word in the settled answer.
`scratch` was run with 1 step per keystroke, which does not affect its final answers.

| Policy | Correct | Median steps to settle | Tokens kept per edit |
|---|---|---|---|
| Final (`drift`) | 19/20 | 9 | 71% |
| Start over each time (`scratch`) | 19/20 | 6 | 0% |
| First version, before steps 2b and 5 above | 15/20 | 11 | 73% |

The first version used a slightly different system prompt. Its failures were stale anchors,
such as "The answer to the question is not specified" surviving into "What color is the sky?".
Keeping every token was worse still: "Cowfs eat milk". The thresholds were tuned on these
same questions, so expect somewhat worse on others.

Morphing does not reach the final answer in fewer steps than starting over. What it buys
is a readable answer on screen that changes in place while you type.

## Honest notes

- **Short factual questions are good.** Capitals, authors, colors and opposites flip correctly.
- **It gets facts wrong.** It says Greek is the language of Egypt, and that Jupiter has 77% of
  Earth's mass. The planets pair was dropped from autoplay for that reason.
- **Longer answers are clumsy.** "The sky blue because atmosphere scatters..." is typical.
- **Half-typed questions often give junk**, such as "I'm sorry, but I't assist".
- **Long answers can visibly reset** after you stop typing, and take 1 to 2 seconds to settle.
- **The autoregressive model holds up well.** Stock Qwen3 0.6B takes about 14 ms per token here,
  so a short answer finishes between keystrokes, and its text is often cleaner. The difference
  shows on longer answers, where it keeps restarting from the first word. In compare mode the
  two models take turns on one GPU, so it reuses the cached prompt but waits on the other.
- One browser tab at a time. The newest tab takes over.

## Model and code

- Diffusion: [dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1), Apache 2.0, from the [dLLM](https://github.com/ZHZisZZ/dllm) project.
- Autoregressive: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
- The checkpoint is Qwen3 without the causal mask, so `model.py` runs both in MLX. No PyTorch,
  and none of the model's remote code is executed.
- Prompt keys and values are reused between steps of the same question, the approximation
  used by Fast-dLLM. It took the best-case step from 75 to 42 ms under load, with the same
  19/20 score.
- MLX is pinned to 0.31.2. Version 0.33.0 fails to compile its M5 kernels on macOS 26.1.
