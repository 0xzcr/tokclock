# tokclock

How long will a request to a local LLM take, before you send it?

The usual guess is output tokens divided by tokens per second. That ignores the prompt, and on a CPU the prompt is often most of the wait. tokclock times a small grid of requests through Ollama and fits a cost model with two parts:

```
prefill(P)    = a0 + a1·P + a2·P²        P = prompt tokens actually run (attention makes this super-linear)
decode(P, N)  = b1·N + b2·N·(P + N/2)    N = output tokens; each new token attends over a growing context
latency       = overhead + prefill + decode   (+ load time when the model is cold)
```

It checks the fitted model on held-out requests against two baselines, both calibrated on one request:
- **decode only:** N / decode rate;
- **two rates:** P / prefill rate + N / decode rate.

It also measures how much Ollama's prefix cache saves, and when it can't help.

## Results

`qwen2.5:3b` through Ollama, CPU only. The model was calibrated on 10 requests (5 prompt lengths × 2 output lengths), then tested on 10 held-out requests of random length (251 to 1,317 prompt tokens, 20 to 99 output tokens).

| Method | Mean absolute error on held-out requests |
|---|---|
| decode only (output tokens ÷ tokens/s) | 48.8% |
| two rates (prefill rate + decode rate) | 12.3% |
| **tokclock cost model** | **3.7%** |

The fitted machine: prefill runs at about 187 tokens/s at a 1,000-token prompt, and decode at about 20 tokens/s at the same context. So a 1,500-token prompt costs about 8 seconds before the first output token, as long as generating 160 tokens. That is why the usual decode-only guess is off by half. With 64 output tokens, `max_prompt` says the longest prompt that answers within 10 seconds is 1,232 tokens.

**Prefix cache**, with a 1,525-token prompt:

| Request | Prefill |
|---|---|
| first time | 8.31 s |
| same prompt, new question added at the end | 0.22 s |
| same prompt, first word changed | 8.26 s |

Ollama reuses the cache only for an identical prefix, so one changed word at the start costs the whole prompt again. Put stable content (instructions, documents) first and the part that changes last. Ollama still reports the full prompt length in `prompt_eval_count` for a cached request, so `predict` overestimates cached requests; it models a cold prefix.

## Use it

```python
from tokclock.model import CostModel
model = CostModel.fit(measurements)        # dicts from tokclock.ollama.generate
model.predict(prompt_tokens=1800, output_tokens=200)    # seconds, warm model
model.max_prompt(budget_s=10, output_tokens=64)          # longest prompt that fits a latency budget
```

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install numpy pytest
.venv/bin/python -m pytest -q tests     # the fit recovers known costs from synthetic timings; no model needed
.venv/bin/python -m eval.run_eval       # needs Ollama with qwen2.5:3b on localhost:11434, nothing else running on it
```

| File | What it does |
|---|---|
| `tokclock/ollama.py` | One request, with Ollama's own timings (load, prefill, decode) |
| `tokclock/model.py` | The baselines, the cost model, `max_prompt` |
| `tokclock/prompts.py` | Prompts of a chosen length, each with a unique start so they can't share a cached prefix |
| `eval/run_eval.py` | Calibration grid, held-out check, prefix-cache experiment |
