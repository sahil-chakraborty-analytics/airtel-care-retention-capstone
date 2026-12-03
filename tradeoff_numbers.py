"""Derived numbers quoted in the README trade-off answers, ledger and decision memo.

Run last:  python tradeoff_numbers.py   ->  outputs/tradeoff_numbers.json

Nothing here is new analysis: it only does the small subtractions and ratios the README cites,
from the committed output files, so no number in the README is typed in by hand.
"""
import json

import pandas as pd


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    out = {}

    # A-2 imputation
    imp = pd.read_csv("outputs/imputation_experiment.csv").set_index("strategy")["mae_inr"]
    out["A2_plan_median_mae_inr"] = float(imp["plan_median"])
    out["A2_extra_error_global_median_inr_per_subscriber"] = round(imp["global_median"] - imp["plan_median"], 2)
    out["A2_extra_error_global_mean_inr_per_subscriber"] = round(imp["global_mean"] - imp["plan_median"], 2)

    # B-1 engines
    eng = pd.read_csv("outputs/engine_comparison.csv")
    for _, r in eng.iterrows():
        out["B1_seconds_%s_%s" % (r["engine"], r["query"][:3])] = r["seconds"]
    q05 = pd.read_csv("outputs/sql_q05_set_operations.csv").iloc[0]
    out["B1_union_all_minus_union"] = int(q05["n_union_all"] - q05["n_union"])

    # C-1 / C-3 plain-language numbers behind the tests and chart titles
    t = pd.read_csv("data/clean/tickets.csv")
    closed = t[t["resolution_hours"].notna()]
    weekday = pd.to_datetime(closed["created_at"]).dt.day_of_week < 5
    out["C1_T2_mean_weekday_hours"] = round(closed.loc[weekday, "resolution_hours"].mean(), 2)
    out["C1_T2_mean_weekend_hours"] = round(closed.loc[~weekday, "resolution_hours"].mean(), 2)
    agents = pd.read_csv("data/agents.csv")
    out["C1_T3_mean_improvement_hours"] = round((agents["hours_before"] - agents["hours_after"]).mean(), 2)
    metro = closed[closed["city"].isin(["Bengaluru", "Delhi", "Hyderabad", "Mumbai"])]
    share = pd.crosstab(metro["city"], metro["channel"], normalize="index")
    out["C1_T5_call_share_hyderabad"] = round(float(share.loc["Hyderabad", "call"]), 4)
    out["C1_T5_call_share_bengaluru"] = round(float(share.loc["Bengaluru", "call"]), 4)
    corr = pd.read_csv("outputs/subscriber_features.csv").select_dtypes("number").corr()["churned"]
    out["C3_corr_churned_usage_change_pct"] = round(float(corr["usage_change_pct"]), 2)
    out["C3_corr_churned_retention_offer_declined"] = round(float(corr["retention_offer_declined"]), 2)

    # C-2 error rates and power
    er = pd.read_csv("outputs/error_rates.csv")
    rate = {(int(a), int(b)): float(c) for a, b, c in er[["true_mean", "sample_size", "rejection_rate"]].values}
    out["C2_type1_n40"] = rate[(24, 40)]
    out["C2_type1_n160"] = rate[(24, 160)]
    out["C2_power_n40"] = rate[(28, 40)]
    out["C2_power_n160"] = rate[(28, 160)]
    out["C2_type2_n40"] = round(1 - rate[(28, 40)], 4)
    out["C2_type2_n160"] = round(1 - rate[(28, 160)], 4)
    out["C2_extra_tickets_per_study"] = 160 - 40
    out["C2_extra_tickets_over_2000_studies"] = (160 - 40) * 2000

    # C-4 outlier rules
    ol = pd.read_csv("outputs/outliers.csv")
    n_closed = int(pd.read_csv("outputs/descriptives.csv").set_index("metric").loc["n", "value"])
    for _, r in ol.iterrows():
        key = "C4_%s_%s" % (r["method"], str(r["parameter"]).replace(".", "_"))
        out[key] = int(r["count"])
        out[key + "_pct_of_closed"] = round(100 * r["count"] / n_closed, 2)
    desc = pd.read_csv("outputs/descriptives.csv").set_index("metric")["value"].astype(float)
    iqr = desc["q3"] - desc["q1"]
    out["C4_fence_iqr_1_5_hours"] = round(desc["q3"] + 1.5 * iqr, 2)
    out["C4_fence_iqr_1_0_hours"] = round(desc["q3"] + 1.0 * iqr, 2)
    out["C4_fence_iqr_3_0_hours"] = round(desc["q3"] + 3.0 * iqr, 2)

    # D-2 models
    mc = pd.read_csv("outputs/model_comparison.csv").set_index("model")
    for m in ["lr", "gb_lr0.1", "rf_100", "dt_gini", "knn_k11"]:
        out["D2_%s_overfit_gap" % m] = round(mc.loc[m, "train_accuracy_mean"] - mc.loc[m, "cv_accuracy_mean"], 4)

    # D-3 imbalance
    imb = pd.read_csv("outputs/imbalance_comparison.csv").set_index("strategy")
    out["D3_recall_gain_balanced_vs_none"] = round(imb.loc["class_weight_balanced", "recall"] - imb.loc["none", "recall"], 4)
    out["D3_accuracy_loss_balanced_vs_none"] = round(imb.loc["none", "accuracy"] - imb.loc["class_weight_balanced", "accuracy"], 4)
    test_churners = read_json("outputs/split_and_baseline.json")["test_churners"]
    out["D3_extra_churners_caught_on_test"] = int(round(out["D3_recall_gain_balanced_vs_none"] * test_churners))

    # D-4 threshold economics
    ch = read_json("outputs/chosen_threshold.json")
    out["D4_f1_minus_net_threshold_inr"] = round(ch["net_value_at_f1_optimal_inr"] - ch["net_value_inr"], 2)
    sens = pd.read_csv("outputs/threshold_cost_sensitivity.csv")
    best = sens.loc[sens["net_value_inr_cost_1000"].idxmax()]
    out["D4_doubled_cost_best_threshold"] = float(best["threshold"])
    out["D4_doubled_cost_best_net_inr"] = float(best["net_value_inr_cost_1000"])
    out["D4_doubled_cost_net_at_chosen_inr"] = float(
        sens.loc[(sens["threshold"] - ch["threshold"]).abs() < 1e-9, "net_value_inr_cost_1000"].iloc[0])
    t = pd.read_csv("outputs/threshold_table.csv")
    row = t.loc[(t["threshold"] - ch["threshold"]).abs() < 1e-9].iloc[0]
    out["D4_contacts_at_chosen"] = int(row["tp"] + row["fp"])

    # E-1 extraction attempts
    ex = pd.read_csv("outputs/extraction_tradeoff.csv").set_index("max_attempts")
    out["E1_extra_accepted_2nd_attempt"] = int(ex.loc[2, "accepted"] - ex.loc[1, "accepted"])
    out["E1_extra_chars_2nd_attempt"] = int(ex.loc[2, "prompt_chars"] - ex.loc[1, "prompt_chars"])
    out["E1_extra_accepted_3rd_attempt"] = int(ex.loc[3, "accepted"] - ex.loc[2, "accepted"])
    out["E1_extra_chars_3rd_attempt"] = int(ex.loc[3, "prompt_chars"] - ex.loc[2, "prompt_chars"])
    out["E1_extra_calls_3rd_attempt"] = int(round((ex.loc[3, "mean_attempts"] - ex.loc[2, "mean_attempts"]) * 300))

    # E-2 retrieval selection
    grid = pd.read_csv("outputs/retrieval_eval.csv")
    choice = read_json("outputs/rag_choice.json")
    sel = grid[(grid["strategy"] == choice["strategy"]) & (grid["k"] == choice["k"]) &
               ((grid["threshold"] - choice["threshold"]).abs() < 1e-9)].iloc[0]
    out["E2_selected_correct_answers"] = int(sel["correct_answers"])
    out["E2_max_correct_answers_in_grid"] = int(grid["correct_answers"].max())
    out["E2_answers_given_up_by_selection"] = int(grid["correct_answers"].max() - sel["correct_answers"])

    # E-4 queue
    q = read_json("outputs/queue_evaluation.json")
    out["E4_churn_rate_gain_points"] = round(100 * (q["risk_aware_churn_rate"] - q["urgency_only_churn_rate"]), 2)

    with open("outputs/tradeoff_numbers.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
