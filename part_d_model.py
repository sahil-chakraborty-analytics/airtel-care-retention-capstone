"""Part D - churn model, leakage check, model comparison, imbalance handling and an INR-based threshold.

Run (after part_b_reconcile.py):  python part_d_model.py

Input: outputs/subscriber_features.csv in its file order (by subscriber_id) - never sorted or shuffled,
because the split below depends on the row order. Every random choice uses 42.
"""
import json
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
LEAK_COLUMNS = ["retention_offer_declined", "cancellation_reason"]
TARGET = "churned"

# outreach economics (fixed by the brief)
CONTACT_COST_INR = 500
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800
THRESHOLDS = [round(x, 2) for x in np.arange(0.10, 0.70 + 1e-9, 0.05)]   # 0.10, 0.15, ..., 0.70 (13 values)
LEAK_FLAG_AUC = 0.90


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipeline(model):
    """Imputer + scaler + model, so preprocessing is always fitted on the training rows only."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def logistic():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")
    # an empty count means "no ticket", so it is 0 - filled before anything else
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    df["cancellation_reason"] = (df["cancellation_reason"].fillna("").astype(str).str.strip() != "").astype(int)
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)   # 12 columns
    y = df[TARGET].astype(int)
    return df, X, y


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


# ------------------------------------------------------------------ Task 1: split and the lazy baseline
def split_and_baseline(X_train, X_test, y_train, y_test):
    lazy = np.zeros(len(y_test), dtype=int)          # "nobody churns"
    return {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
        "lazy_recall": round(recall_score(y_test, lazy, zero_division=0), 4),
    }


# ------------------------------------------------------------------ Task 2: leakage hunt
def leakage_scan(df, y):
    rows = []
    data = df.copy()
    data["avg_resolution_hours"] = data["avg_resolution_hours"].fillna(data["avg_resolution_hours"].median())
    for col in NUMERIC + LEAK_COLUMNS:
        a = roc_auc_score(y, data[col])
        auc = max(a, 1 - a)                          # direction-free: a strong negative signal also counts
        rows.append((col, round(auc, 4), auc >= LEAK_FLAG_AUC))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_models(df, X, y):
    rows = []
    X_leaky = X.copy()
    for c in LEAK_COLUMNS:
        X_leaky[c] = df[c].astype(float)
    for variant, data in [("clean", X), ("with_leaks", X_leaky)]:
        X_tr, X_te, y_tr, y_te = split(data, y)
        model = pipeline(logistic()).fit(X_tr, y_tr)
        auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
        coefs = np.abs(model[-1].coef_[0])
        largest = int(np.argmax(coefs))
        rows.append((variant, round(auc, 4), round(float(coefs[largest]), 4),
                     round(float(np.median(np.delete(coefs, largest))), 4)))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


# ------------------------------------------------------------------ Task 3: compare 16 model families
def model_zoo():
    zoo = {"lr": logistic()}
    for k in (3, 5, 7, 9, 11):
        zoo["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    zoo["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    zoo["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    zoo["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    zoo["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        zoo["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for lr in (0.1, 0.5):
        zoo["gb_lr%s" % lr] = GradientBoostingClassifier(learning_rate=lr, max_depth=3, n_estimators=100,
                                                         random_state=SEED)
    return zoo


def compare_models(X_train, y_train):
    rows = []
    for name, model in model_zoo().items():
        r = cross_validate(pipeline(model), X_train, y_train, cv=cv(),
                           scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
        auc_m, auc_s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        rows.append({
            "model": name,
            "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(ddof=1),
            "cv_auc_mean": auc_m, "cv_auc_std": auc_s,
            "cv_auc_low": auc_m - 2 * auc_s, "cv_auc_high": auc_m + 2 * auc_s,
            "cv_accuracy_mean": r["test_accuracy"].mean(),
            "train_accuracy_mean": r["train_accuracy"].mean(),
            "fit_seconds_mean": r["fit_time"].mean(),
        })
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------------ Task 4: three ways to handle imbalance
def scores(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba)}


def imbalance(X_train, X_test, y_train, y_test):
    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    tr = scaler.transform(imputer.transform(X_train))
    te = scaler.transform(imputer.transform(X_test))

    rows = []
    plain = LogisticRegression(max_iter=1000, random_state=SEED).fit(tr, y_train)
    rows.append({"strategy": "none", **scores(y_test, plain.predict_proba(te)[:, 1])})

    weighted = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced").fit(tr, y_train)
    rows.append({"strategy": "class_weight_balanced", **scores(y_test, weighted.predict_proba(te)[:, 1])})

    tr_smote, y_smote = SMOTE(random_state=SEED).fit_resample(tr, y_train)   # training rows only
    smote = LogisticRegression(max_iter=1000, random_state=SEED).fit(tr_smote, y_smote)
    rows.append({"strategy": "smote", **scores(y_test, smote.predict_proba(te)[:, 1])})
    return pd.DataFrame(rows).round(4), len(y_smote), int(np.sum(y_smote))


# ------------------------------------------------------------------ Task 5: choose the threshold by money
def net_value(tp, fp, contact_cost=CONTACT_COST_INR):
    return tp * RETENTION_RATE * RETAINED_VALUE_INR - (tp + fp) * contact_cost


def threshold_table(y_test, proba):
    y = y_test.to_numpy()
    rows = []
    for t in THRESHOLDS:
        contact = proba >= t
        tp = int((contact & (y == 1)).sum())
        fp = int((contact & (y == 0)).sum())
        fn = int((~contact & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4), "net_value_inr": round(net_value(tp, fp), 2)})
    return pd.DataFrame(rows)


def choose_threshold(table):
    best = table.loc[table["net_value_inr"].idxmax()]                     # first (lowest) on a tie
    f1_best = table.loc[table["f1"].idxmax()]                              # idxmax returns the lower threshold on a tie
    return {
        "threshold": float(best["threshold"]),
        "net_value_inr": float(best["net_value_inr"]),
        "f1_optimal_threshold": float(f1_best["threshold"]),
        "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
    }


def cost_sensitivity(table):
    """D-4: the same 13 thresholds with the contact cost doubled to INR 1,000."""
    out = table[["threshold", "tp", "fp"]].copy()
    out["net_value_inr_cost_500"] = net_value(out["tp"], out["fp"], CONTACT_COST_INR)
    out["net_value_inr_cost_1000"] = net_value(out["tp"], out["fp"], 2 * CONTACT_COST_INR)
    return out.round(2)


# ------------------------------------------------------------------ Task 6: read the model, score everyone
def risk_band(p, t):
    return "High" if p >= t else ("Medium" if p >= t / 2 else "Low")


def churn_scores(df, X, y, threshold):
    proba = cross_val_predict(pipeline(logistic()), X, y, cv=cv(), method="predict_proba")[:, 1]
    out = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": np.round(proba, 4)})
    out["risk_band"] = [risk_band(p, threshold) for p in out["churn_probability"]]
    bands = ["High", "Medium", "Low"]
    summary = {
        "oof_roc_auc": round(roc_auc_score(y, proba), 4),
        "threshold": threshold,
        "rows_per_band": {b: int((out["risk_band"] == b).sum()) for b in bands},
        "churn_rate_per_band": {b: round(float(y[out["risk_band"] == b].mean()), 4) for b in bands},
    }
    return out, summary


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main():
    start = time.perf_counter()
    df, X, y = load()
    X_train, X_test, y_train, y_test = split(X, y)

    baseline = split_and_baseline(X_train, X_test, y_train, y_test)

    leakage_scan(df, y).to_csv("outputs/leakage_scan.csv", index=False)
    leakage_models(df, X, y).to_csv("outputs/leakage_model_comparison.csv", index=False)

    compare_models(X_train, y_train).to_csv("outputs/model_comparison.csv", index=False)

    imb, smote_rows, smote_churners = imbalance(X_train, X_test, y_train, y_test)
    imb.to_csv("outputs/imbalance_comparison.csv", index=False)
    baseline["smote_train_rows"] = smote_rows
    baseline["smote_train_churners"] = smote_churners
    write_json("outputs/split_and_baseline.json", baseline)

    lr = pipeline(logistic()).fit(X_train, y_train)
    table = threshold_table(y_test, lr.predict_proba(X_test)[:, 1])
    table.to_csv("outputs/threshold_table.csv", index=False)
    chosen = choose_threshold(table)
    write_json("outputs/chosen_threshold.json", chosen)
    cost_sensitivity(table).to_csv("outputs/threshold_cost_sensitivity.csv", index=False)

    pd.DataFrame({"feature": X.columns, "coefficient": np.round(lr[-1].coef_[0], 4)}).to_csv(
        "outputs/lr_coefficients.csv", index=False)

    scored, summary = churn_scores(df, X, y, chosen["threshold"])
    scored.to_csv("outputs/churn_scores.csv", index=False)
    write_json("outputs/churn_scores_summary.json", summary)
    print("Part D done in %.1f s; chosen threshold %.2f" % (time.perf_counter() - start, chosen["threshold"]))


if __name__ == "__main__":
    main()
