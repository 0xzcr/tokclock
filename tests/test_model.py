"""
The fit recovers known costs from synthetic timings, the baselines do what they say,
and prompts are unique per tag. No model needed.
"""

import pytest

from tokclock.model import CostModel, decode_only, mean_absolute_percentage_error, two_rates
from tokclock.prompts import make_prompt

# a made-up machine: 10 ms fixed + 4 ms per prompt token + a little attention cost,
# 50 ms per output token plus 2 microseconds per token of context
PREFILL = (0.010, 0.004, 1e-7)
DECODE = (0.050, 2e-6)


def synthetic(prompt_tokens, output_tokens):
    prefill = PREFILL[0] + PREFILL[1] * prompt_tokens + PREFILL[2] * prompt_tokens ** 2
    decode = DECODE[0] * output_tokens + DECODE[1] * output_tokens * (prompt_tokens + output_tokens / 2)
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "load_s": 0.0,
        "prefill_s": prefill,
        "decode_s": decode,
        "total_s": prefill + decode + 0.02,
    }


GRID = [synthetic(p, n) for p, n in [(100, 8), (500, 8), (1000, 8), (2000, 8), (100, 64), (500, 64), (1000, 64), (2000, 64)]]


def test_fit_recovers_the_costs():
    model = CostModel.fit(GRID)
    assert model.prefill_coefficients == pytest.approx(PREFILL, rel=1e-6)
    assert model.decode_coefficients == pytest.approx(DECODE, rel=1e-6)
    assert model.overhead_s == pytest.approx(0.02)
    held_out = synthetic(1500, 40)
    assert model.predict(1500, 40) == pytest.approx(held_out["total_s"], rel=1e-6)


def test_max_prompt_inverts_predict():
    model = CostModel.fit(GRID)
    longest = model.max_prompt(budget_s=5.0, output_tokens=32)
    assert model.predict(longest, 32) <= 5.0 < model.predict(longest + 1, 32)


def test_baselines():
    calibration = synthetic(500, 64)
    assert decode_only(calibration, 9999, 64) == pytest.approx(calibration["decode_s"])
    assert two_rates(calibration, 500, 64) == pytest.approx(calibration["prefill_s"] + calibration["decode_s"])


def test_error_metric():
    assert mean_absolute_percentage_error([110, 90], [100, 100]) == pytest.approx(10)


def test_prompts_are_unique_per_tag_and_sized():
    first = make_prompt(50, "a")
    assert first == make_prompt(50, "a")
    assert first != make_prompt(50, "b")
    assert len(make_prompt(200, "a").split()) > len(first.split()) + 100
