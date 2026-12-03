"""Part E5 - whom should the care team call first? Urgency-only queue vs a churn-risk-aware queue.

Run (after part_d_model.py and part_e_extract.py):  python part_e_queue.py
Writes outputs/priority_queue.csv (the risk-aware queue) and outputs/queue_evaluation.json.
"""
import json

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load():
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    df = ext.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["u"] = df["urgency"].map(URGENCY_ORDER)
    df["b"] = df["risk_band"].map(BAND_ORDER)
    return df


def churn_rate(queue, features):
    """Share of the queue's DISTINCT subscribers who actually churned."""
    subs = queue["subscriber_id"].unique()
    return float(features.loc[features["subscriber_id"].isin(subs), "churned"].mean()), len(subs)


def main():
    df = load()
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    # sort on the whole key tuple so that no tie remains (ticket_id is unique)
    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    base = float(features["churned"].mean())
    u_rate, u_n = churn_rate(urgency_only, features)
    r_rate, r_n = churn_rate(risk_aware, features)
    evaluation = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": u_n,
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": r_n,
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(r_rate / base, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
