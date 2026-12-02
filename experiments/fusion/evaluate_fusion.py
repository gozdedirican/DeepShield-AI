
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


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"


# Load grouped test data
X_test = pd.read_csv(
    SPLIT_DIR / "X_test_email_grouped.csv"
)["body_clean"]

y_test = pd.read_csv(
    SPLIT_DIR / "y_test_email_grouped.csv"
)["label"]


# Basic data checks
assert len(X_test) == len(y_test), "Test data and labels have different lengths!"
assert X_test.notna().all(), "Missing email text found!"
assert y_test.notna().all(), "Missing labels found!"

print("Test data loaded successfully.")
print("Number of emails:", len(X_test))
print("Number of labels:", len(y_test))
print("\nLabel distribution:")
print(y_test.value_counts().sort_index())


# Test agents on one email
sample_email = str(X_test.iloc[0])

email_result = analyze_email(sample_email)
url_result = analyze_email_urls(sample_email)

print("\nEmail Agent:")
print(email_result)

print("\nURL Agent:")
print(url_result)


def combine_decisions(email_result, url_result):
    """Combine LR, CNN and URL Agent decisions."""

    lr_prediction = email_result["prediction"]
    cnn_prediction = email_result["cnn_analysis"]["prediction"]

    votes = [
        1 if lr_prediction == "suspicious" else 0,
        1 if cnn_prediction == "suspicious" else 0
    ]

    # Add URL vote only when a URL was actually analyzed
    if url_result is not None and url_result.get("risk_score") is not None:
        votes.append(
            1 if url_result["risk_level"] == "high" else 0
        )

    suspicious_votes = sum(votes)

    if len(votes) == 3:
        decision = "suspicious" if suspicious_votes >= 2 else "normal"
    elif votes[0] == votes[1]:
        decision = "suspicious" if votes[0] == 1 else "normal"
    else:
        decision = "review"

    return {
        "decision": decision,
        "suspicious_votes": suspicious_votes,
        "available_votes": len(votes)
    }


def static_fusion(email_text):
    """Run all available agents for every email."""

    email_result = analyze_email(email_text)
    url_result = analyze_email_urls(email_text)

    fusion_result = combine_decisions(email_result, url_result)

    return {
        "system": "static_fusion",
        **fusion_result
    }


def adaptive_fusion(email_text):
    """Select agents according to email model confidence."""

    email_result = analyze_email(email_text)

    lr_prediction = email_result["prediction"]
    cnn_prediction = email_result["cnn_analysis"]["prediction"]
    probability = email_result["suspicious_probability"]

    # High-confidence normal case
    if (
        lr_prediction == "normal"
        and cnn_prediction == "normal"
        and probability <= 0.20
    ):
        return {
            "system": "adaptive_multi_agent",
            "route": "high_normal_confidence",
            "selected_agents": ["email"],
            "decision": "normal"
        }

    # High-confidence suspicious case
    if (
        lr_prediction == "suspicious"
        and cnn_prediction == "suspicious"
        and probability >= 0.80
    ):
        return {
            "system": "adaptive_multi_agent",
            "route": "high_suspicion",
            "selected_agents": ["email"],
            "decision": "suspicious"
        }

    # Uncertain case: activate URL Agent
    url_result = analyze_email_urls(email_text)
    fusion_result = combine_decisions(email_result, url_result)

    return {
        "system": "adaptive_multi_agent",
        "route": "uncertain",
        "selected_agents": ["email", "url"],
        **fusion_result
    }


# Compare both systems on one sample email
print("\n--- STATIC FUSION ---")
print(static_fusion(sample_email))

print("\n--- ADAPTIVE MULTI-AGENT ---")
print(adaptive_fusion(sample_email))


# ============================================================
# FULL TEST SET EVALUATION
# ============================================================

def run_benchmark(system_name):
    results = []
    start_time = time.time()

    for i, email_text in enumerate(X_test):

        email_text = str(email_text)

        # Run Email Agent
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            email_result = analyze_email(email_text)

        # Static Fusion: always run URL Agent
        if system_name == "static_fusion":
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                url_result = analyze_email_urls(email_text)

            fusion_result = combine_decisions(email_result, url_result)

        # Adaptive Multi-Agent
        else:
            lr_prediction = email_result["prediction"]
            cnn_prediction = email_result["cnn_analysis"]["prediction"]
            probability = email_result["suspicious_probability"]

            # High-confidence normal
            if (
                lr_prediction == "normal"
                and cnn_prediction == "normal"
                and probability <= 0.20
            ):
                fusion_result = {
                    "decision": "normal",
                    "route": "high_normal_confidence",
                    "url_called": False
                }

            # High-confidence suspicious
            elif (
                lr_prediction == "suspicious"
                and cnn_prediction == "suspicious"
                and probability >= 0.80
            ):
                fusion_result = {
                    "decision": "suspicious",
                    "route": "high_suspicion",
                    "url_called": False
                }

            # Uncertain: run URL Agent
            else:
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    url_result = analyze_email_urls(email_text)

                combined = combine_decisions(email_result, url_result)

                fusion_result = {
                    **combined,
                    "route": "uncertain",
                    "url_called": True
                }

        results.append({
            "index": i,
            "true_label": int(y_test.iloc[i]),
            "decision": fusion_result["decision"],
            "route": fusion_result.get("route", "all_agents"),
            "url_called": (
                fusion_result.get("url_called", True)
                if system_name == "adaptive_multi_agent"
                else True
            )
        })

        if (i + 1) % 1000 == 0:
            print(f"{system_name}: {i + 1}/{len(X_test)} completed")

    elapsed_time = time.time() - start_time

    results_df = pd.DataFrame(results)

    # Evaluate only cases with a binary decision
    decided = results_df[
        results_df["decision"].isin(["normal", "suspicious"])
    ]

    y_true = decided["true_label"]
    y_pred = decided["decision"].map({
        "normal": 0,
        "suspicious": 1
    })

    metrics = {
        "system": system_name,
        "total_emails": len(results_df),
        "review_count": int(
            (results_df["decision"] == "review").sum()
        ),
        "review_rate": float(
            (results_df["decision"] == "review").mean()
        ),
        "decision_coverage": float(len(decided) / len(results_df)),
        "accuracy_on_decided": float(
            accuracy_score(y_true, y_pred)
        ) if len(decided) else None,
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ) if len(decided) else None,
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ) if len(decided) else None,
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ) if len(decided) else None,
        "url_calls": int(results_df["url_called"].sum()),
        "url_call_rate": float(results_df["url_called"].mean()),
        "elapsed_seconds": elapsed_time
    }

    return results_df, metrics


# Run both systems
print("\nStarting Static Fusion evaluation...")
static_results, static_metrics = run_benchmark("static_fusion")

print("\nStarting Adaptive Multi-Agent evaluation...")
adaptive_results, adaptive_metrics = run_benchmark("adaptive_multi_agent")


# Save results
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "fusion"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

static_results.to_csv(
    OUTPUT_DIR / "static_fusion_predictions.csv",
    index=False
)

adaptive_results.to_csv(
    OUTPUT_DIR / "adaptive_predictions.csv",
    index=False
)

all_metrics = {
    "static_fusion": static_metrics,
    "adaptive_multi_agent": adaptive_metrics
}

with open(OUTPUT_DIR / "benchmark_metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=4)


print("\n========== BENCHMARK RESULTS ==========")
print(json.dumps(all_metrics, indent=4))
print("\nResults saved to:", OUTPUT_DIR)
