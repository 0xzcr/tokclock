"""
One request to a local Ollama model, with the timings Ollama reports for it.

Ollama's /api/generate reply carries:
  load_duration         loading the model (only when it was not already in memory)
  prompt_eval_count     prompt tokens actually run through the model
  prompt_eval_duration  time spent on them (prefill)
  eval_count            tokens generated
  eval_duration         time spent generating them (decode)
All durations are in nanoseconds.
"""

import json
import urllib.request

NANOSECONDS = 1e9


def generate(prompt, output_tokens, model="qwen2.5:3b", host="http://localhost:11434"):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": output_tokens, "temperature": 0, "seed": 0},
    }
    request = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        reply = json.load(response)
    return {
        "prompt_tokens": reply.get("prompt_eval_count", 0),
        "output_tokens": reply.get("eval_count", 0),
        "load_s": reply.get("load_duration", 0) / NANOSECONDS,
        "prefill_s": reply.get("prompt_eval_duration", 0) / NANOSECONDS,
        "decode_s": reply.get("eval_duration", 0) / NANOSECONDS,
        "total_s": reply.get("total_duration", 0) / NANOSECONDS,
    }
