"""Part B, Task 4 - reconcile SQLite with pandas and DuckDB, and write the feature table for Part D.

Run (after build_db.py and run_queries.py):  python part_b_reconcile.py

Why the 0.01 comparison has an extra 1e-9: SQLite's ROUND rounds a half AWAY from zero, while pandas
rounds a half to the EVEN digit ("banker's rounding"), so on an exact half the two engines can differ
by exactly 0.01 (S1861 in q08: SQLite -15.63, pandas -15.62). In floating point that difference is
0.010000000000001563, which a literal abs(a - b) <= 0.01 rejects. We therefore compare with
abs(a - b) <= 0.01 + 1e-9.

Writes outputs/subscriber_features.csv, outputs/sql_pandas_reconciliation.csv,
outputs/q01_unpaged_rows.txt and outputs/engine_comparison.csv.
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

DB = "data/care.db"
TOL = 0.01 + 1e-9


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def load_tables(con):
    return {t: pd.read_sql_query("SELECT * FROM %s" % t, con)
            for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]}


# ---------------------------------------------------------------------------- pandas versions
def pd_q02(t):
    m = t["plans"].merge(t["subscribers"], on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100 * g["churned"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pd_q03(t):
    m = t["plans"].merge(t["subscribers"], on="plan_id", how="left")
    g = m.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")
    return g.sort_values("plan_id")


def pd_q05(t):
    tk = t["tickets"]
    billing = set(tk.loc[tk["category"] == "billing", "subscriber_id"])
    router = set(tk.loc[tk["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(t):
    s = t["subscribers"][["city", "subscriber_id", "monthly_charges_inr"]].copy()
    s = s.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    s["row_num"] = s.groupby("city").cumcount() + 1
    by_city = s.groupby("city")["monthly_charges_inr"]
    s["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = by_city.transform("mean").round(2)
    return s[s["row_num"] <= 3].sort_values(["city", "row_num"])


def pd_q08(t):
    u = t["monthly_usage"].sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev_gb"] = g.shift(1)
    u["avg_3m"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    oct_ = u[u["month"] == "2026-10"].copy()
    out = pd.DataFrame({
        "subscriber_id": oct_["subscriber_id"],
        "usage_oct_gb": oct_["data_gb"],
        "usage_sep_gb": oct_["prev_gb"],
        "usage_change_pct": (100 * (oct_["data_gb"] - oct_["prev_gb"]) / oct_["prev_gb"]).round(2),
        "usage_3m_avg_gb": oct_["avg_3m"].round(2),
    })
    return out.sort_values("subscriber_id")


PANDAS = {"q02_plan_summary": pd_q02, "q03_plan_leftjoin": pd_q03, "q05_set_operations": pd_q05,
          "q07_top_per_city": pd_q07, "q08_usage_trend": pd_q08}


def duckdb_run(sql, t):
    """DuckDB runs the same SQL directly on the pandas DataFrames (found by their variable names)."""
    subscribers = t["subscribers"]          # noqa: F841  (referenced by name inside the SQL)
    monthly_usage = t["monthly_usage"]      # noqa: F841
    return duckdb.sql(sql).df()


# ---------------------------------------------------------------------------- comparison
def frames_match(a, b):
    """Same shape, same columns; numbers equal within 0.01 (+1e-9), text exactly equal."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            if not np.all(np.isclose(xv, yv, atol=TOL, rtol=0, equal_nan=True)):
                return False
        elif not (x.astype(str).to_numpy() == y.astype(str).to_numpy()).all():
            return False
    return True


def timed(fn, repeats=5):
    """Median wall-clock seconds over a few runs (the first run includes one-off warm-up costs)."""
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return result, float(np.median(times))


def main():
    # the feature table Part D trains on is the q09 output, unchanged
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = connect()
    queries = named_queries()
    tables = load_tables(con)

    rows = []
    for name, fn in PANDAS.items():
        sql_df = pd.read_csv("outputs/sql_%s.csv" % name)
        other = fn(tables)
        rows.append((name, "pandas", len(sql_df), len(other), frames_match(sql_df, other)))
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    duck_q07 = duckdb_run(queries["q07_top_per_city"], tables)
    rows.append(("q07_top_per_city", "duckdb", len(sql_q07), len(duck_q07), frames_match(sql_q07, duck_q07)))
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    # q01 without its LIMIT / OFFSET: how many rows does the full filter return?
    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"], flags=re.I)
    n = len(pd.read_sql_query(unpaged, con))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % n)

    # informational timings (a small table: these say little about 100 million rows)
    timings = []
    for name in ["q07_top_per_city", "q08_usage_trend"]:
        _, s = timed(lambda: pd.read_sql_query(queries[name], con))
        timings.append(("sqlite", name, round(s, 6)))
        _, s = timed(lambda: PANDAS[name](tables))
        timings.append(("pandas", name, round(s, 6)))
        _, s = timed(lambda: duckdb_run(queries[name], tables))
        timings.append(("duckdb", name, round(s, 6)))
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()
    print(pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_string(index=False))
    print("q01 unpaged rows:", n)
    print(pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_string(index=False))


if __name__ == "__main__":
    main()
