"""Part C - statistical evidence on the care service's "tickets are resolved quickly" promise.

Run (after part_a_clean.py):  python part_c_stats.py

Uses the CLOSED tickets of data/clean/tickets.csv (non-empty resolution_hours, 3,492 rows) in file order,
plus data/agents.csv for the paired test. t statistics are computed from their formulas with NumPy;
SciPy supplies the p-values, the F test and the chi-square test.

Writes outputs/descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv and error_rates.csv.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
H0_MEAN = 24.0
SAMPLE_SEED = 7
CLT_SEED, CLT_SAMPLES, CLT_N = 42, 500, 50
ERROR_SEED, ERROR_STUDIES = 11, 2000
SCENARIOS = [(24, 40), (28, 40), (24, 160), (28, 160)]


def load_closed():
    t = pd.read_csv("data/clean/tickets.csv")
    return t[t["resolution_hours"].notna()].reset_index(drop=True)


def two_sided_p(t_stat, df):
    return float(2 * stats.t.sf(abs(t_stat), df))


# ------------------------------------------------------------------ Task 1: describe and flag outliers
def descriptives(h):
    return pd.DataFrame([
        ("n", len(h)),
        ("mean", round(h.mean(), 4)),
        ("median", round(h.median(), 4)),
        ("std_sample", round(h.std(ddof=1), 4)),
        ("std_population", round(h.std(ddof=0), 4)),
        ("skew", round(h.skew(), 4)),
        ("q1", round(h.quantile(0.25), 4)),
        ("q3", round(h.quantile(0.75), 4)),
    ], columns=["metric", "value"], dtype=object)     # object keeps n as 3492, not 3492.0


def outliers(h):
    q1, q3 = h.quantile(0.25), h.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((h > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]   # nothing falls below Q1 - k*IQR
    z = (h - h.mean()) / h.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


# ------------------------------------------------------------------ Task 2: sampling and the CLT
def city_tvd(sample, population):
    p = population["city"].value_counts(normalize=True)
    q = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0)
    return float(0.5 * (p - q).abs().sum())


def sampling(df):
    samples = {
        "srs": df.sample(400, random_state=SAMPLE_SEED),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=SAMPLE_SEED),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    pop_mean = df["resolution_hours"].mean()
    rows = [(name, len(s), round(abs(s["resolution_hours"].mean() - pop_mean), 4), round(city_tvd(s, df), 4))
            for name, s in samples.items()]
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(h):
    values = h.to_numpy()
    rng = np.random.default_rng(CLT_SEED)
    means = np.array([rng.choice(values, size=CLT_N, replace=True).mean() for _ in range(CLT_SAMPLES)])
    empirical = float(means.std(ddof=1))
    theoretical = float(values.std(ddof=0) / np.sqrt(CLT_N))
    return {
        "empirical_sd_of_means": round(empirical, 4),
        "theoretical_se": round(theoretical, 4),
        "ratio": round(empirical / theoretical, 4),
        "skew_of_means": round(float(pd.Series(means).skew()), 4),
        "skew_of_population": round(float(h.skew()), 4),
    }


# ------------------------------------------------------------------ Task 3: five hypothesis tests
def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def hypothesis_tests(df, agents):
    h = df["resolution_hours"].to_numpy()
    rows = []

    # T1 one-sample t: is the mean resolution time 24 hours?
    n = len(h)
    t1 = (h.mean() - H0_MEAN) / (h.std(ddof=1) / np.sqrt(n))
    p1 = two_sided_p(t1, n - 1)
    rows.append(("T1", "one-sample t: mean resolution_hours = 24", t1, n - 1, p1))

    # T2 two-sample: weekday vs weekend (Welch standard error, n1 + n2 - 2 df as the brief specifies)
    weekday = pd.to_datetime(df["created_at"]).dt.day_of_week < 5
    a, b = h[weekday.to_numpy()], h[~weekday.to_numpy()]
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t2 = (a.mean() - b.mean()) / se
    df2 = len(a) + len(b) - 2
    rows.append(("T2", "two-sample t: weekday mean = weekend mean", t2, df2, two_sided_p(t2, df2)))

    # T3 paired t: did the 30 agents get faster after the playbook training?
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    rows.append(("T3", "paired t: mean(hours_before - hours_after) = 0", t3, len(d) - 1, two_sided_p(t3, len(d) - 1)))

    # T4 one-way ANOVA across the four metro cities
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: equal mean resolution_hours in 4 metros", f, len(groups) - 1, p4))

    # T5 chi-square test of independence: city x channel in the four metros
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square: channel mix independent of city (4 metros)", chi2, dof, p5))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    out["decision"] = out["p_value"].apply(decision)
    return out


# ------------------------------------------------------------------ Task 4: intervals and error rates
def confidence_intervals(df):
    rows = []
    for c in METROS:
        x = df.loc[df["city"] == c, "resolution_hours"].to_numpy()
        n, m, s = len(x), x.mean(), x.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((c, n, round(m, 4), round(m - half, 4), round(m + half, 4)))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(h):
    values = h.to_numpy()
    rows = []
    for true_mean, n in SCENARIOS:
        population = values - values.mean() + true_mean      # same shape, mean moved to true_mean
        rng = np.random.default_rng(ERROR_SEED)               # fresh generator for every scenario
        critical = stats.t.ppf(0.975, n - 1)
        rejections = 0
        for _ in range(ERROR_STUDIES):
            x = rng.choice(population, size=n, replace=True)
            t = (x.mean() - H0_MEAN) / (x.std(ddof=1) / np.sqrt(n))
            rejections += abs(t) > critical
        rows.append((true_mean, n, rejections / ERROR_STUDIES))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    df = load_closed()
    h = df["resolution_hours"]
    agents = pd.read_csv("data/agents.csv")

    descriptives(h).to_csv("outputs/descriptives.csv", index=False)
    outliers(h).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(h), f, indent=2)
    hypothesis_tests(df, agents).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(h).to_csv("outputs/error_rates.csv", index=False)
    print("Part C outputs written.")


if __name__ == "__main__":
    main()
