"""Part C, Task 5 - three chart functions. Each returns a matplotlib Figure and never saves a file.

Every title states the finding with its number, so the chart can be read without the README.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities as bars (y-axis from 0, no legend)."""
    closed = _closed(tickets)
    means = closed[closed["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    slowest, fastest = means.idxmax(), means.idxmin()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color=["#9aa5b1" if c != slowest else "#c0392b" for c in means.index])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f h vs %.1f h in %s" % (slowest, means.max(), means.min(), fastest))
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours (right-skewed: a long tail of slow tickets)."""
    h = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(h, bins=30, color="#4a6fa5", edgecolor="white")
    ax.axvline(h.median(), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Median %.1f h, but the mean is %.1f h: a long tail of slow tickets" % (h.median(), h.mean()))
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    corr = features.select_dtypes("number").corr()
    # retention_offer_declined is recorded during cancellation (a leak, see Part D), so it is shown
    # in the matrix but not picked as the headline signal
    churn = corr["churned"].drop(["churned", "retention_offer_declined"], errors="ignore")
    top = churn.abs().idxmax()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7})
    ax.set_title("Strongest honest churn signal: %s (r = %.2f)" % (top, churn[top]))
    fig.tight_layout()
    return fig
