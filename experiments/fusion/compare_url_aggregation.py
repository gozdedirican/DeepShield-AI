import re
import json
import time
import pandas as pd

from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

from src.url_agent.url_agent import analyze_url


ROOT = Path(__file__).resolve().parents[2]

X_TEST_PATH = ROOT / "data/processed/splits/X_test_email_grouped.csv"
CONTRIBUTION_PATH = ROOT / "experiments/fusion/uncertain_agent_contribution.csv"
CONFIG_PATH = ROOT / "experiments/url_agent/email_aggregation_config.json"

OUTPUT_PATH = ROOT / "experiments/fusion/url_aggregation_comparison.csv"
METRICS_PATH = ROOT / "experiments/fusion/url_aggregation_comparison_metrics.json"


def extract_email_urls(text):
    text = str(text)

    markdown_matches = re.findall(
        r"\]\(\s*(https?://[^)]*)\)",
        text,
        flags=re.DOTALL
    )

    urls = []

    for url in markdown_matches:
        url = url.split()[0].strip().rstrip(".,;:!?")
        urls.append(url)

    remaining_text = re.sub(
        r"\[[^\]]*\]\([^)]*\)",
        " ",
        text,
        flags=re.DOTALL
    )

    normal_matches = re.findall(
        r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
        remaining_text
    )

    for url in normal_matches:
        url = url.rstrip(".,;:!?)]}")
        urls.append(url)

    urls = list(dict.fromkeys(urls))

    urls = [
        "https://" + url if url.startswith("www.") else url
        for url in urls
    ]

    return urls


def combine_decisions(lr_prediction, cnn_prediction, url_prediction):

    if url_prediction == "unavailable":
        if lr_prediction == cnn_prediction:
            return lr_prediction
        return "review"

    votes = [
        lr_prediction,
        cnn_prediction,
        "suspicious" if url_prediction == "high" else "normal"
    ]

    return "suspicious" if votes.count("suspicious") >= 2 else "normal"


def calculate_metrics(labels, predictions):

    decided = [
        (label, prediction)
        for label, prediction in zip(labels, predictions)
        if prediction != "review"
    ]

    if not decided:
        return {
            "review_count": len(predictions),
            "coverage": 0,
            "accuracy_on_decided": None,
            "precision": None,
            "recall": None,
            "f1": None
        }

    y_true = [item[0] for item in decided]
    y_pred = [1 if item[1] == "suspicious" else 0 for item in decided]

    return {
        "review_count": predictions.count("review"),
        "coverage": len(decided) / len(predictions),
        "accuracy_on_decided": sum(
            a == b for a, b in zip(y_true, y_pred)
        ) / len(y_true),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }


def main():

    start_time = time.time()

    X_test = pd.read_csv(X_TEST_PATH).iloc[:, 0].fillna("")
    contribution = pd.read_csv(CONTRIBUTION_PATH)

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    threshold = config["email_suspicion_threshold"]

    results = []

    for _, row in contribution.iterrows():

        email_index = int(row["index"])
        email_text = X_test.iloc[email_index]

        urls = extract_email_urls(email_text)

        scores = []

        for url in urls:
            result = analyze_url(url)
            scores.append(result["suspicious_probability"])

        if scores:
            mean_score = sum(scores) / len(scores)
            max_score = max(scores)

            mean_prediction = (
                "high" if mean_score >= threshold else "low"
            )

            max_prediction = (
                "high" if max_score >= threshold else "low"
            )
        else:
            mean_score = None
            max_score = None
            mean_prediction = "unavailable"
            max_prediction = "unavailable"

        max_decision = combine_decisions(
            row["lr_prediction"],
            row["cnn_prediction"],
            max_prediction
        )

        results.append({
            "index": email_index,
            "true_label": int(row["true_label"]),
            "url_count": len(urls),
            "saved_url_count": int(row["url_count"]),
            "mean_score": mean_score,
            "max_score": max_score,
            "saved_mean_score": row["url_risk_score"],
            "mean_prediction": mean_prediction,
            "max_prediction": max_prediction,
            "original_fusion_decision": row["fusion_decision"],
            "max_fusion_decision": max_decision
        })

    results_df = pd.DataFrame(results)

    results_df["decision_changed"] = (
        results_df["original_fusion_decision"]
        != results_df["max_fusion_decision"]
    )

    results_df.to_csv(OUTPUT_PATH, index=False)

    labels = results_df["true_label"].tolist()

    mean_decisions = results_df[
        "original_fusion_decision"
    ].tolist()

    max_decisions = results_df[
        "max_fusion_decision"
    ].tolist()

    metrics = {
        "threshold": threshold,
        "total_emails": len(results_df),
        "mean_aggregation": calculate_metrics(
            labels, mean_decisions
        ),
        "max_aggregation": calculate_metrics(
            labels, max_decisions
        ),
        "changed_decisions": int(
            results_df["decision_changed"].sum()
        ),
        "url_count_mismatches": int(
            (
                results_df["url_count"]
                != results_df["saved_url_count"]
            ).sum()
        ),
        "elapsed_seconds": time.time() - start_time
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nURL AGGREGATION COMPARISON COMPLETED")
    print(json.dumps(metrics, indent=4))

    print("\nSaved files:")
    print(OUTPUT_PATH)
    print(METRICS_PATH)


if __name__ == "__main__":
    main()