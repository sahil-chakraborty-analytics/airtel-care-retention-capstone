"""Part E1, Tasks 2-3 - validated ticket extraction with retry-with-feedback, measured at 1, 2 and 3 attempts.

Run (after part_a_clean.py):  python part_e_extract.py

The language model is mock_llm.mock_extract (offline). It fixes a first-attempt mistake only when the
retry prompt says the previous answer was "invalid", and one ticket in 41 never answers in JSON at all.
"""
import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE_SIZE = 300
ATTEMPT_OPTIONS = (1, 2, 3)
SHIPPED_ATTEMPTS = 2
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Call the model up to max_attempts times. Returns a dict with status, attempts, failure_reason,
    the accepted result (or None), and the total characters of every prompt sent."""
    feedback, prompt_chars, reason = "", 0, None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError:
            reason = "parse"
            feedback = ("Your previous response was invalid: it was not a single JSON object. "
                        "Reply with the JSON object only, no code fence and no prose.")
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": prompt_chars}
    # out of attempts: record the ticket as rejected and move on (nothing is repaired or guessed)
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": prompt_chars}


def load_sample():
    t = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE_SIZE).reset_index(drop=True)
    t["prompt_text"] = t["text"].map(clean_for_prompt)
    return t


def run(sample, max_attempts):
    rows = []
    for tid, text, category in zip(sample["ticket_id"], sample["prompt_text"], sample["category"]):
        out = extract(tid, text, max_attempts)
        r = out["result"] or {}
        rows.append({"ticket_id": tid, "status": out["status"], "attempts": out["attempts"],
                     "failure_reason": out["failure_reason"], "issue_type": r.get("issue_type", ""),
                     "urgency": r.get("urgency", ""), "prompt_chars": out["prompt_chars"], "category": category})
    return pd.DataFrame(rows)


def main():
    sample = load_sample()

    tradeoff, results = [], {}
    for m in ATTEMPT_OPTIONS:
        res = run(sample, m)
        results[m] = res
        tradeoff.append({"max_attempts": m,
                         "accepted": int((res["status"] == "accepted").sum()),
                         "rejected": int((res["status"] == "rejected").sum()),
                         "mean_attempts": round(res["attempts"].sum() / SAMPLE_SIZE, 4),   # all model calls / 300
                         "prompt_chars": int(res["prompt_chars"].sum())})
    pd.DataFrame(tradeoff).to_csv("outputs/extraction_tradeoff.csv", index=False)

    shipped = results[SHIPPED_ATTEMPTS]
    shipped[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
        "outputs/extraction_results.csv", index=False)

    before = int(sample["text"].str.len().sum())
    after = int(sample["prompt_text"].str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    accepted = shipped[shipped["status"] == "accepted"]
    agreement = (accepted["issue_type"] == accepted["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": len(accepted), "issue_type_agreement": round(float(agreement), 4)}, f, indent=2)

    print(pd.DataFrame(tradeoff).to_string(index=False))


if __name__ == "__main__":
    main()
