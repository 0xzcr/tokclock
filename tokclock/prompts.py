"""
Prompts of a chosen length. Each starts with a unique tag, so no request can reuse
another's cached prefix by accident (Ollama reuses the KV cache of a matching prefix).
"""

import random

VOCABULARY = (
    "river stone window market lantern garden copper winter signal harbor meadow thunder "
    "pencil orbit canyon velvet compass ember glacier paper violin desert anchor feather "
    "bridge candle forest marble rocket saddle tunnel whistle zebra quartz island ladder"
).split()


def make_prompt(words, tag):
    """`words` filler words after a unique `tag`, ending with an open-ended instruction."""
    generator = random.Random(tag)
    filler = " ".join(generator.choice(VOCABULARY) for _ in range(words))
    return f"[{tag}] Notes: {filler}\n\nWrite a long story that uses these words."
