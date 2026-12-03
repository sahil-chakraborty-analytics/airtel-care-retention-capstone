"""Part A, Tasks 3-6 - audit, validate and clean the raw data, then measure the imputation choice.

Run:  python part_a_clean.py

Writes
  data/clean/subscribers.csv, data/clean/tickets.csv, data/clean/monthly_usage.csv
  outputs/audit_report.csv, outputs/validation_report.csv, outputs/rejected_rows.csv,
  outputs/clean_log.json, outputs/imputation_experiment.csv

Every cleaning rule is a function that works on a copy of the data, so the whole run is repeatable:
the script runs the full cleaning twice and records the SHA-256 of subscribers.csv after each run.
"""
import hashlib
import json
import os
import random

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record

RAW_SUBSCRIBERS = "data/raw_subscribers.csv"
PLANS = "data/plans.csv"
USAGE = "data/monthly_usage.csv"
CLEAN_DIR = "data/clean"
OUT = "outputs"

MISSING_TOKENS = ["", "NA", "null", "None"]
TENURE_MIN, TENURE_MAX = 1, 72
IMPUTATION_SEED = 7
IMPUTATION_SAMPLE = 200

CLEAN_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                 "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
                 "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city",
                  "agent_id", "resolution_hours", "text"]


def read_raw():
    """dtype=str + keep_default_na=False keeps placeholders like 'NA' visible as text."""
    return pd.read_csv(RAW_SUBSCRIBERS, dtype=str, keep_default_na=False)


def plan_ids():
    return set(pd.read_csv(PLANS, dtype=str)["plan_id"])


# ----------------------------------------------------------------------------------------------
# Task 3 - audit (what is wrong with the raw file, measured before touching anything)
# ----------------------------------------------------------------------------------------------
def is_missing(series):
    return series.str.strip().isin(MISSING_TOKENS)


def audit(raw, known_plans):
    tenure = pd.to_numeric(raw["tenure_months"].str.strip(), errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"].str.strip(), errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"].str.strip(), errors="coerce")

    no_exact = raw.drop_duplicates()
    tenure_ok = tenure.between(TENURE_MIN, TENURE_MAX)
    charges_ok = charges > 0
    comparable = tenure_ok & charges_ok
    plan = raw["plan_id"].str.strip()

    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(no_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(is_missing(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing(raw["plan_id"]).sum())),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure_ok).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~charges_ok).sum())),
        ("billing_total_mismatch", int((comparable & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~is_missing(plan) & ~plan.isin(known_plans)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ----------------------------------------------------------------------------------------------
# Task 4 - schema validation report (raw and clean)
# ----------------------------------------------------------------------------------------------
def validation_rows(df, stage):
    counts, bad_rows = {}, 0
    for record in df.astype(str).to_dict("records"):
        problems = validate_record(record, SCHEMA)
        if problems:
            bad_rows += 1
        for field, rule in problems:
            counts[(field, rule)] = counts.get((field, rule), 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


# ----------------------------------------------------------------------------------------------
# Task 5 - cleaning rules, in the order the brief gives them; each works on a copy
# ----------------------------------------------------------------------------------------------
def step1_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r" {2,}", " ", regex=True)
    return df


def step2_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":          # an empty reason is legitimate: the subscriber did not cancel
            df[c] = df[c].mask(df[c].isin(MISSING_TOKENS))
    return df


def step3_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def step4_deduplicate(df):
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates(keep="first")
    exact = before - len(df)
    # remaining key duplicates: keep the latest last_updated; on a tie, the row later in the file
    df["_pos"] = range(len(df))
    before = len(df)
    df = (df.sort_values(["last_updated", "_pos"], kind="stable")
            .drop_duplicates("subscriber_id", keep="last")
            .sort_values("_pos").drop(columns="_pos"))
    stale = before - len(df)
    return df, exact, stale


def step5_reject_plans(df, known_plans):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(known_plans)
    rejected = ([("subscriber", s, "missing_plan_id") for s in df.loc[missing, "subscriber_id"]] +
                [("subscriber", s, "unknown_plan_id") for s in df.loc[unknown, "subscriber_id"]])
    return df[~missing & ~unknown].copy(), rejected


def step6_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(TENURE_MIN, TENURE_MAX), "tenure_months"] = float("nan")
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = float("nan")
    return df


def step7_impute(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()      # missing in the raw file OR made missing in step 6
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def step8_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing_flag(df):
    df = df.copy()
    checkable = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = checkable & (df["total_billed_inr"] != expected)   # totals are NOT altered
    return df


def step10_finalise(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)                 # 30, not 30.0
    return df[CLEAN_COLUMNS].copy()


def clean_subscribers(raw, known_plans):
    df = step2_missing(step1_trim(raw))
    df = step3_normalise(df)
    df, exact, stale = step4_deduplicate(df)
    df, rejected = step5_reject_plans(df, known_plans)
    df = step9_billing_flag(step8_dates(step7_impute(step6_numeric(df))))
    clean = step10_finalise(df)
    log = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
    }
    return clean, rejected, log


def clean_tickets(valid_ids):
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    t = pd.DataFrame(rows)[TICKET_COLUMNS]
    orphan = ~t["subscriber_id"].isin(valid_ids)
    rejected = [("ticket", tid, "orphan_subscriber") for tid in t.loc[orphan, "ticket_id"]]
    t = t[~orphan].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    t = t.sort_values("ticket_id").reset_index(drop=True)   # open tickets keep an empty resolution_hours
    return t, rejected


def clean_usage(valid_ids):
    u = pd.read_csv(USAGE, dtype={"subscriber_id": str, "month": str})
    orphan = ~u["subscriber_id"].isin(valid_ids)
    rejected = [("monthly_usage", "%s|%s" % (s, m), "orphan_subscriber")
                for s, m in zip(u.loc[orphan, "subscriber_id"], u.loc[orphan, "month"])]
    return u[~orphan].reset_index(drop=True), rejected


def run_cleaning():
    """One full, repeatable cleaning run. Writes the three clean files; returns (clean, rejected, log)."""
    os.makedirs(CLEAN_DIR, exist_ok=True)
    subs, rej_subs, log = clean_subscribers(read_raw(), plan_ids())
    ids = set(subs["subscriber_id"])
    tickets, rej_tickets = clean_tickets(ids)
    usage, rej_usage = clean_usage(ids)

    subs.to_csv(CLEAN_DIR + "/subscribers.csv", index=False)
    tickets.to_csv(CLEAN_DIR + "/tickets.csv", index=False)
    usage.to_csv(CLEAN_DIR + "/monthly_usage.csv", index=False)

    log.update({"subscribers_out": len(subs), "tickets_out": len(tickets), "usage_rows_out": len(usage),
                "rejected_tickets": len(rej_tickets), "rejected_usage_rows": len(rej_usage)})
    return subs, rej_subs + rej_tickets + rej_usage, log


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Task 6 - what does the imputation choice cost? (hide 200 known charges and impute them 3 ways)
# ----------------------------------------------------------------------------------------------
def imputation_experiment(clean):
    known = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(IMPUTATION_SEED)
    hidden_idx = rng.sample(range(len(known)), IMPUTATION_SAMPLE)
    hidden = known.loc[hidden_idx]
    rest = known.drop(index=hidden_idx)
    truth = hidden["monthly_charges_inr"]

    guesses = {
        "global_mean": pd.Series(rest["monthly_charges_inr"].mean(), index=hidden.index),
        "global_median": pd.Series(rest["monthly_charges_inr"].median(), index=hidden.index),
        "plan_median": hidden["plan_id"].map(rest.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    rows = [(name, round(float((g - truth).abs().mean()), 2)) for name, g in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = read_raw()
    audit(raw, plan_ids()).to_csv(OUT + "/audit_report.csv", index=False)

    subs, rejected, log = run_cleaning()
    log["sha256_run1"] = sha256(CLEAN_DIR + "/subscribers.csv")
    run_cleaning()                                   # second full run: must give a byte-identical file
    log["sha256_run2"] = sha256(CLEAN_DIR + "/subscribers.csv")

    validation = validation_rows(raw, "raw") + validation_rows(subs, "clean")
    pd.DataFrame(validation, columns=["stage", "field", "rule", "violations"]).to_csv(
        OUT + "/validation_report.csv", index=False)
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(OUT + "/rejected_rows.csv", index=False)
    with open(OUT + "/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    imputation_experiment(subs).to_csv(OUT + "/imputation_experiment.csv", index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
