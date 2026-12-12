"""
How long will a request take? Three ways to guess, from simplest to tokclock's own.

  decode_only     output tokens / tokens-per-second, from one calibration request.
                  The usual back-of-the-envelope; it ignores the prompt entirely.
  two_rates       prompt tokens / prefill rate + output tokens / decode rate,
                  both rates from the same single calibration request.
  CostModel       fitted on a small grid of requests:
                    prefill = a0 + a1*P + a2*P^2        (attention makes long prompts super-linear)
                    decode  = b1*N + b2*N*(P + N/2)     (each new token attends over a growing context)
                  where P = prompt tokens and N = output tokens.
"""

from dataclasses import dataclass

import numpy as np


def decode_only(calibration, prompt_tokens, output_tokens):
    rate = calibration["output_tokens"] / calibration["decode_s"]
    return output_tokens / rate


def two_rates(calibration, prompt_tokens, output_tokens):
    prefill_rate = calibration["prompt_tokens"] / calibration["prefill_s"]
    decode_rate = calibration["output_tokens"] / calibration["decode_s"]
    return prompt_tokens / prefill_rate + output_tokens / decode_rate


def prefill_features(prompt_tokens):
    p = float(prompt_tokens)
    return [1.0, p, p * p]


def decode_features(prompt_tokens, output_tokens):
    p = float(prompt_tokens)
    n = float(output_tokens)
    return [n, n * (p + n / 2)]


@dataclass
class CostModel:
    prefill_coefficients: np.ndarray
    decode_coefficients: np.ndarray
    overhead_s: float   # the part of total_duration that is neither prefill nor decode (median)

    @staticmethod
    def fit(measurements):
        """Least squares on warm requests (load time is reported separately and left out)."""
        prefill_x = np.array([prefill_features(m["prompt_tokens"]) for m in measurements])
        prefill_y = np.array([m["prefill_s"] for m in measurements])
        decode_x = np.array([decode_features(m["prompt_tokens"], m["output_tokens"]) for m in measurements])
        decode_y = np.array([m["decode_s"] for m in measurements])
        prefill_coefficients = np.linalg.lstsq(prefill_x, prefill_y, rcond=None)[0]
        decode_coefficients = np.linalg.lstsq(decode_x, decode_y, rcond=None)[0]
        overheads = [m["total_s"] - m["load_s"] - m["prefill_s"] - m["decode_s"] for m in measurements]
        return CostModel(prefill_coefficients, decode_coefficients, float(np.median(overheads)))

    def prefill(self, prompt_tokens):
        return float(np.dot(self.prefill_coefficients, prefill_features(prompt_tokens)))

    def decode(self, prompt_tokens, output_tokens):
        return float(np.dot(self.decode_coefficients, decode_features(prompt_tokens, output_tokens)))

    def predict(self, prompt_tokens, output_tokens):
        """Seconds for a warm request (model already loaded)."""
        return self.overhead_s + self.prefill(prompt_tokens) + self.decode(prompt_tokens, output_tokens)

    def max_prompt(self, budget_s, output_tokens):
        """The longest prompt that still answers within `budget_s`, found by bisection on P."""
        low = 0
        high = 200_000
        if self.predict(low, output_tokens) > budget_s:
            return 0
        while high - low > 1:
            middle = (low + high) // 2
            if self.predict(middle, output_tokens) <= budget_s:
                low = middle
            else:
                high = middle
        return low


def mean_absolute_percentage_error(predicted, actual):
    errors = [abs(p - a) / a for p, a in zip(predicted, actual)]
    return 100 * sum(errors) / len(errors)
