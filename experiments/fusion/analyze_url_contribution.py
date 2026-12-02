
from pathlib import Path
import pandas as pd
import json
import time
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.email_agent.email_agent import analyze_email
from src.url_agent.url_agent import analyze_email_urls


# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
FUSION_DIR = PROJECT_ROOT / "experiments" / "fusion"

X_test = pd.read_csv(
    SPLIT_DIR / "X_test_email_grouped.csv"
)["body_clean"]

adaptive_df = pd.read_csv(
    FUSION_DIR / "adaptive_predictions.csv"
)

# Only emails routed to the uncertain group
uncertain_df = adaptive_df[
    adaptive_df["route"] == "uncertain"
].copy()

print("Uncertain emails:", len(uncertain_df))


# --------------------------------------------------
# 2. DECISION RULES
# --------------------------------------------------

def email_only_decision(lr_prediction, cnn_prediction):

    if lr_prediction == cnn_prediction:
        return lr_prediction

    return "review"


def fusion_decision(lr_prediction, cnn_prediction, url_result):

    votes = [
        1 if lr_prediction == "suspicious" else 0,
        1 if cnn_prediction == "suspicious" else 0
    ]

    if (
        url_result is not None
        and url_result.get("risk_score") is not None
    ):
        votes.append(
            1 if url_result["risk_level"] == "high" else 0
        )

    if len(votes) == 3:
        return (
            "suspicious"
            if sum(votes) >= 2
            else "normal"
        )

    if votes[0] == votes[1]:
        return "suspicious" if votes[0] == 1 else "normal"

    return "review"


# --------------------------------------------------
# 3. ANALYZE UNCERTAIN EMAILS
# --------------------------------------------------

results = []

start_time = time.time()

for position, (_, row) in enumerate(uncertain_df.iterrows(), start=1):

    email_index = int(row["index"])
    email_text = str(X_test.iloc[email_index])

    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):

        email_result = analyze_email(email_text)
        url_result = analyze_email_urls(email_text)

    lr_prediction = email_result["prediction"]

    cnn_result = email_result["cnn_analysis"]
    cnn_prediction = cnn_result["prediction"]

    lr_probability = email_result.get("suspicious_probability")

    cnn_probability = cnn_result.get("suspicious_probability")

    baseline_decision = email_only_decision(
        lr_prediction,
        cnn_prediction
    )

    final_decision = fusion_decision(
        lr_prediction,
        cnn_prediction,
        url_result
    )

    results.append({
        "index": email_index,
        "true_label": int(row["true_label"]),

        "lr_prediction": lr_prediction,
        "lr_probability": lr_probability,

        "cnn_prediction": cnn_prediction,
        "cnn_probability": cnn_probability,

        "url_prediction": (
            url_result.get("risk_level")
            if url_result is not None else None
        ),
        "url_risk_score": (
            url_result.get("risk_score")
            if url_result is not None else None
        ),
        "url_count": (
            url_result.get("url_count")
            if url_result is not None else 0
        ),

        "email_only_decision": baseline_decision,
        "fusion_decision": final_decision,

        "url_changed_decision": (
            baseline_decision != final_decision
        )
    })

    if position % 100 == 0:
        print(f"Processed: {position}/{len(uncertain_df)}")


# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_csv = FUSION_DIR / "uncertain_agent_contribution.csv"

results_df.to_csv(output_csv, index=False)


# --------------------------------------------------
# 5. EVALUATE RESULTS
# --------------------------------------------------

def calculate_metrics(df, decision_column):

    decided = df[
        df[decision_column].isin(["normal", "suspicious"])
    ].copy()

    y_true = decided["true_label"]
    y_pred = decided[decision_column].map({
        "normal": 0,
        "suspicious": 1
    })

    return {
        "total_emails": len(df),
        "review_count": int(
            (df[decision_column] == "review").sum()
        ),
        "decision_coverage": (
            len(decided) / len(df) if len(df) else 0
        ),
        "accuracy_on_decided": (
            accuracy_score(y_true, y_pred) if len(decided) else None
        ),
        "precision": (
            precision_score(y_true, y_pred, zero_division=0)
            if len(decided) else None
        ),
        "recall": (
            recall_score(y_true, y_pred, zero_division=0)
            if len(decided) else None
        ),
        "f1": (
            f1_score(y_true, y_pred, zero_division=0)
            if len(decided) else None
        )
    }


baseline_metrics = calculate_metrics(
    results_df,
    "email_only_decision"
)

fusion_metrics = calculate_metrics(
    results_df,
    "fusion_decision"
)

summary = {
    "experiment": "URL Agent contribution on uncertain emails",
    "total_uncertain_emails": len(results_df),
    "url_changed_decision_count": int(
        results_df["url_changed_decision"].sum()
    ),
    "url_changed_decision_rate": float(
        results_df["url_changed_decision"].mean()
    ),
    "email_only_metrics": baseline_metrics,
    "email_plus_url_metrics": fusion_metrics,
    "elapsed_seconds": time.time() - start_time
}

output_json = FUSION_DIR / "uncertain_agent_contribution_metrics.json"

with open(output_json, "w") as f:
    json.dump(summary, f, indent=4)


# --------------------------------------------------
# 6. DISPLAY SUMMARY
# --------------------------------------------------

print("\nEXPERIMENT COMPLETED")

print("\nEmail-only metrics:")
print(json.dumps(baseline_metrics, indent=4))

print("\nEmail + URL metrics:")
print(json.dumps(fusion_metrics, indent=4))

print("\nURL changed decisions:", summary["url_changed_decision_count"])

print("\nElapsed seconds:", round(summary["elapsed_seconds"], 2))

print("\nSaved files:")
print(output_csv)
print(output_json)
