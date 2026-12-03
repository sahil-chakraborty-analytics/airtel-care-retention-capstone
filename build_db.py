"""Part B, Tasks 1-2 - build data/care.db from Part A's clean files and prove the constraints work.

Run:  python build_db.py   ->  outputs/db_counts.csv, outputs/constraint_tests.csv

Every connection runs PRAGMA foreign_keys = ON (SQLite ignores foreign keys otherwise).
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"

SUBSCRIBER_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                   "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                   "retention_offer_declined", "churned"]   # the *_imputed / flag columns stay out of the database
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city",
               "agent_id", "resolution_hours", "text"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def none_if_nan(df):
    """pandas NaN / empty strings -> Python None, so SQLite stores NULL."""
    return df.astype(object).where(df.notna(), None)


def insert(con, table, df):
    cols = list(df.columns)
    sql = "INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(cols), ", ".join("?" * len(cols)))
    con.executemany(sql, none_if_nan(df).itertuples(index=False, name=None))


def load(con):
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    subs = subs[SUBSCRIBER_COLS].copy()
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    tickets = pd.read_csv("data/clean/tickets.csv")[TICKET_COLS]
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    # parents before children, so every foreign key already has its target
    insert(con, "plans", plans)
    insert(con, "agents", agents)
    insert(con, "subscribers", subs)
    insert(con, "tickets", tickets)
    insert(con, "monthly_usage", usage)
    con.commit()


def counts(con):
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    return pd.DataFrame([(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in tables],
                        columns=["table", "rows"])


SUB_INSERT = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
              "monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) "
              "VALUES (?, ?, ?, 'Delhi', ?, 'one-year', 12, 499, 0, 1, 0, 0)")

# each test breaks exactly one rule; everything else in the row is valid
CONSTRAINT_TESTS = [
    ("fk_unknown_plan", SUB_INSERT, ("S9001", "Test User", "9000000001", "P99")),
    ("pk_duplicate", SUB_INSERT, ("S0001", "Test User", "9000000002", "P01")),
    ("unique_phone", SUB_INSERT, ("S9003", "Test User", None, "P01")),          # phone filled in below
    ("not_null_name", SUB_INSERT, ("S9004", None, "9000000004", "P01")),
    ("fk_unknown_subscriber",
     "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, "
     "resolution_hours, text) VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', "
     "'Delhi', 'A01', 5.0, 'test')", ()),
]


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1").fetchone()[0]
    rows = []
    for name, sql, params in CONSTRAINT_TESTS:
        if name == "unique_phone":
            params = ("S9003", "Test User", existing_phone, "P01")
        try:
            con.execute(sql, params)
            rows.append((name, False, "no error raised"))
        except sqlite3.IntegrityError as e:
            rows.append((name, True, str(e)))
        finally:
            con.rollback()                      # never keep a test row

    # defaults: leave out country and support_calls_30d and read back what SQLite filled in
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9006', 'Test User', '9000000006', 'Delhi', 'P01', 'one-year', 12, 499, 1, 0, 0)")
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'S9006'").fetchone()
    con.rollback()
    rows.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(rows, columns=["test", "raised", "message"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")     # executescript commits; make sure the pragma is still on
    load(con)
    tests = constraint_tests(con)
    c = counts(con)                             # counted after the tests: the rollbacks left them unchanged
    c.to_csv("outputs/db_counts.csv", index=False)
    tests.to_csv("outputs/constraint_tests.csv", index=False)
    con.close()
    print(c.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
