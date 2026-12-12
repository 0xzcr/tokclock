"""
Can you know how long a local LLM request will take before sending it?

1. Warm up the model once (its load time is reported separately).
2. Calibrate on a grid of prompt lengths x output lengths.
3. Predict a set of held-out requests (random lengths, never seen in calibration) with
   the two simple baselines and the fitted cost model; report the error of each.
4. Prefix cache: send a long prompt, then the same prompt with a new question appended,
   then the same prompt with its first word changed. Ollama only re-runs the tokens after
   the longest cached prefix, so the order of a prompt's parts decides what you pay.

Writes eval/results.json and prints the tables used in the README.

    python -m eval.run_eval
"""

import itertools
import json
import random
from pathlib import Path

from tokclock.model import CostModel, decode_only, mean_absolute_percentage_error, two_rates
from tokclock.ollama import generate
from tokclock.prompts import make_prompt

RESULTS = Path("eval/results.json")
CALIBRATION_WORDS = [40, 200, 500, 900, 1400]
CALIBRATION_OUTPUTS = [8, 64]
HELD_OUT = 10


def measure(words, output_tokens, tag):
    result = generate(make_prompt(words, tag), output_tokens)
    result["words"] = words
    result["requested_output"] = output_tokens
    print(f"  P={result['prompt_tokens']:>5}  N={result['output_tokens']:>3}  "
          f"prefill {result['prefill_s']:6.2f}s  decode {result['decode_s']:6.2f}s  total {result['total_s']:6.2f}s")
    return result


def predictions(model, calibration, request):
    p = request["prompt_tokens"]
    n = request["output_tokens"]
    return {
        "decode_only": decode_only(calibration, p, n),
        "two_rates": two_rates(calibration, p, n),
        "cost_model": model.predict(p, n),
    }


def error_row(method, guesses, actual):
    """How far one method's guesses were from the measured times."""
    predicted = [guess[method] for guess in guesses]
    return {"method": method, "mape_percent": round(mean_absolute_percentage_error(predicted, actual), 1)}


def prefix_cache_experiment():
    base = make_prompt(1400, "cache")
    first = generate(base, 8)
    appended = generate(base + "\nAlso give the story a title.", 8)
    changed_start = generate("Now: " + base, 8)
    rows = [("first request", first), ("same prompt + new question at the end", appended),
            ("same prompt, first word changed", changed_start)]
    return [{"request": name, "prompt_tokens_run": r["prompt_tokens"], "prefill_s": round(r["prefill_s"], 2)}
            for name, r in rows]


def main():
    print("warm-up")
    warm_up = measure(20, 4, "warm-up")

    print("calibration grid")
    grid = list(itertools.product(CALIBRATION_WORDS, CALIBRATION_OUTPUTS))
    calibration = [measure(words, output, f"cal-{words}-{output}") for words, output in grid]
    model = CostModel.fit(calibration)
    # the single request the baselines get: a mid-sized one, as someone would measure by hand
    single = calibration[CALIBRATION_WORDS.index(500) * len(CALIBRATION_OUTPUTS) + 1]

    print("held-out requests")
    generator = random.Random(7)
    plan = [(generator.randint(100, 1300), generator.randint(16, 120)) for _ in range(HELD_OUT)]
    held_out = [measure(words, output, f"held-{index}") for index, (words, output) in enumerate(plan)]

    guesses = [predictions(model, single, request) for request in held_out]
    actual = [request["total_s"] - request["load_s"] for request in held_out]
    methods = ["decode_only", "two_rates", "cost_model"]
    errors = [error_row(method, guesses, actual) for method in methods]

    print("prefix cache")
    cache = prefix_cache_experiment()

    summary = {
        "model": "qwen2.5:3b (Ollama, CPU)",
        "load_s_when_cold": round(warm_up["load_s"], 2),
        "prefill_coefficients": [float(c) for c in model.prefill_coefficients],
        "decode_coefficients": [float(c) for c in model.decode_coefficients],
        "overhead_s": round(model.overhead_s, 3),
        "prefill_tokens_per_s_at_1000": round(1000 / model.prefill(1000), 1),
        "decode_tokens_per_s_at_p1000": round(64 / model.decode(1000, 64), 1),
        "errors": errors,
        "max_prompt_tokens_for_10s_with_64_output": model.max_prompt(10.0, 64),
        "prefix_cache": cache,
    }
    RESULTS.write_text(json.dumps({"summary": summary, "calibration": calibration, "held_out": held_out,
                                   "predictions": guesses}, indent=1))

    print()
    print(json.dumps(summary, indent=1))
    print()
    print("| Method | Mean abs. error on held-out requests |")
    print("|---|---|")
    for row in errors:
        print(f"| {row['method']} | {row['mape_percent']}% |")


if __name__ == "__main__":
    main()
