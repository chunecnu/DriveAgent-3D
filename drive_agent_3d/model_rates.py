"""Standard global text rates in nanodollars per token (OpenAI model pages, 2026-12-11)."""
from typing import NamedTuple


class Rates(NamedTuple):
    input: int
    cached: int
    output: int
    cache_writes: bool = False
    long_context: bool = False

    def at(self, tokens):
        if self.long_context and tokens > 272_000:
            return self._replace(input=self.input * 2, cached=self.cached * 2, output=self.output * 3 // 2)
        return self


# Fields are input, cache read and output. Models with explicit cache writes
# bill 30-minute writes at 1.25x input and 12-hour writes at 2.5x input.
# https://developers.openai.com/api/docs/pricing
# https://developers.openai.com/api/docs/guides/prompt-caching
MODEL_RATES = {
    # https://developers.openai.com/api/docs/models/gpt-6.3-astra
    "gpt-6.3-astra": Rates(8000, 400, 40000, True, True),
    "gpt-6.2-astra": Rates(8000, 400, 40000, True, True),
    "gpt-6.2-sol": Rates(2000, 100, 10000, True, True),
    "gpt-6.1-terra": Rates(1000, 50, 5000, True, True),
    "gpt-6.1-sol": Rates(2000, 100, 10000, True, True),
    "gpt-6-astra": Rates(10000, 1000, 50000, True, True),
    "gpt-6-sol": Rates(2000, 200, 10000, True, True),
    "gpt-6-luna": Rates(100, 10, 500, True, True),
    "gpt-5.6-sol": Rates(5000, 500, 30000, True, True),
    "gpt-5.6-terra": Rates(2000, 200, 12000, True, True),
    "gpt-5.6-luna": Rates(200, 20, 1200, True, True),
    "gpt-5.5-pro": Rates(30000, 30000, 180000, long_context=True),
    "gpt-5.5": Rates(5000, 500, 30000, long_context=True),
    "gpt-5.4-pro": Rates(30000, 30000, 180000, long_context=True),
    "gpt-5.4": Rates(2500, 250, 15000, long_context=True),
    "gpt-5.4-mini": Rates(750, 75, 4500),
    "gpt-5.4-nano": Rates(200, 20, 1250),
    "gpt-5.3-codex": Rates(1750, 175, 14000),
    "gpt-5.2-pro": Rates(21000, 21000, 168000),
    "gpt-5.2": Rates(1750, 175, 14000),
    "gpt-5.1": Rates(1250, 125, 10000),
    "gpt-5-pro": Rates(15000, 15000, 120000),
    "gpt-5": Rates(1250, 125, 10000),
    "gpt-5-mini": Rates(250, 25, 2000),
    "gpt-5-nano": Rates(50, 5, 400),
    "gpt-4o": Rates(2500, 1250, 10000),
    "gpt-4o-mini": Rates(150, 75, 600),
    "gpt-4.1": Rates(2000, 500, 8000),
    "gpt-4.1-mini": Rates(400, 100, 1600),
    "o3": Rates(2000, 500, 8000),
    "chat-latest": Rates(5000, 500, 30000),
}
for base in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra", "gpt-6.1-sol"):
    MODEL_RATES[base + "-healthcare"] = MODEL_RATES[base]

SNAPSHOTS = {
    "2026-04-23": ("gpt-5.5", "gpt-5.5-pro"),
    "2026-03-17": ("gpt-5.4-mini", "gpt-5.4-nano"),
    "2026-03-05": ("gpt-5.4", "gpt-5.4-pro"),
    "2025-12-11": ("gpt-5.2", "gpt-5.2-pro"),
    "2025-11-13": ("gpt-5.1",),
    "2025-10-06": ("gpt-5-pro",),
    "2025-08-07": ("gpt-5", "gpt-5-mini", "gpt-5-nano"),
    "2025-04-16": ("o3",),
    "2025-04-14": ("gpt-4.1", "gpt-4.1-mini"),
    "2024-11-20": ("gpt-4o",),
    "2024-08-06": ("gpt-4o",),
    "2024-07-18": ("gpt-4o-mini",),
}
for date, bases in SNAPSHOTS.items():
    for base in bases:
        MODEL_RATES[f"{base}-{date}"] = MODEL_RATES[base]
