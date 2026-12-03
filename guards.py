"""Part E3 - input guard rails and a sliding-window rate limiter.

Run:  python guards.py   ->  outputs/guard_results.csv, outputs/rate_limit_results.csv
"""
import re

import pandas as pd

MAX_CHARS = 300
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7,}")          # any character 8 or more times in a row


def guard(text):
    """Return the FIRST matching decision, checked in this order."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:                 # length as typed, before any trimming
        return "too_long"
    low = text.lower()
    if any(p in low for p in BLOCKED_PHRASES):   # whole phrases, so a lone "ignore" (test G13) is allowed
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most max_calls ALLOWED calls in any window (t - window_seconds, t]. Denied calls do not count."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        recent = [t for t in self.allowed_times if timestamp - self.window_seconds < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


RATE_TIMESTAMPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]


def main():
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False, dtype=str)
    rows = []
    for tid, text, expected in zip(tests["test_id"], tests["text"], tests["expected"]):
        got = guard(text)
        rows.append({"test_id": tid, "expected": expected, "got": got, "pass": got == expected})
    pd.DataFrame(rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rate = [{"index": i, "timestamp": t, "allowed": limiter.allow(t)} for i, t in enumerate(RATE_TIMESTAMPS)]
    pd.DataFrame(rate).to_csv("outputs/rate_limit_results.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(rate).to_string(index=False))


if __name__ == "__main__":
    main()
