from pathlib import Path
import re
import pandas as pd
import json

from src.url_agent.url_agent import analyze_url


# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
FUSION_DIR = PROJECT_ROOT / "experiments" / "fusion"

X_test = pd.read_csv(
    SPLIT_DIR / "X_test_email_grouped.csv"
)["body_clean"]

contribution_df = pd.read_csv(
    FUSION_DIR / "uncertain_agent_contribution.csv"
)

with open(
    PROJECT_ROOT / "experiments" / "url_agent" /
    "email_aggregation_config.json",
    "r"
) as f:
    config = json.load(f)

email_threshold = config["email_suspicion_threshold"]


# --------------------------------------------------
# 2. SELECT URL-INDUCED FALSE POSITIVES AND NEGATIVES
# --------------------------------------------------

false_positives = contribution_df[
    (contribution_df["url_changed_decision"] == True) &
    (contribution_df["true_label"] == 0) &
    (contribution_df["fusion_decision"] == "suspicious")
].copy()

false_negatives = contribution_df[
    (contribution_df["url_changed_decision"] == True) &
    (contribution_df["true_label"] == 1) &
    (contribution_df["fusion_decision"] == "normal")
].copy()

print("False Positives:", len(false_positives))
print("False Negatives:", len(false_negatives))


# --------------------------------------------------
# 3. EXTRACT URLS
# Same extraction logic as URL Agent
# --------------------------------------------------

def extract_email_urls(email_text):

    text = str(email_text)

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


# --------------------------------------------------
# 4. ANALYZE EACH URL
# --------------------------------------------------

email_results = []
url_results = []

groups = [
    ("false_positive", false_positives),
    ("false_negative", false_negatives)
]

for error_type, group in groups:

    for _, row in group.iterrows():

        email_index = int(row["index"])
        email_text = str(X_test.iloc[email_index])

        urls = extract_email_urls(email_text)

        individual_scores = []

        for url in urls:

            result = analyze_url(url)

            probability = result["suspicious_probability"]
            individual_scores.append(probability)

            url_results.append({
                "error_type": error_type,
                "email_index": email_index,
                "true_label": int(row["true_label"]),
                "url": url,
                "url_probability": probability,
                "url_model_prediction": result["prediction"],
                "url_model_threshold": result["threshold"],
                "above_email_threshold": (
                    probability >= email_threshold
                )
            })

        recalculated_mean = (
            sum(individual_scores) / len(individual_scores)
            if individual_scores else None
        )

        email_results.append({
            "error_type": error_type,
            "email_index": email_index,
            "true_label": int(row["true_label"]),
            "email_only_decision": row["email_only_decision"],
            "fusion_decision": row["fusion_decision"],
            "saved_url_risk_score": row["url_risk_score"],
            "recalculated_mean_score": recalculated_mean,
            "saved_url_count": row["url_count"],
            "extracted_url_count": len(urls),
            "email_preview": email_text[:500]
        })


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

email_details = pd.DataFrame(email_results)
url_details = pd.DataFrame(url_results)

email_output = FUSION_DIR / "url_error_email_details.csv"
url_output = FUSION_DIR / "url_error_individual_scores.csv"

email_details.to_csv(email_output, index=False)
url_details.to_csv(url_output, index=False)


# --------------------------------------------------
# 6. SUMMARY
# --------------------------------------------------

print("\nANALYSIS COMPLETED")

print("\nEmail-level results:")
print(email_details["error_type"].value_counts())

print("\nIndividual URLs analyzed:", len(url_details))

print("\nMean URL scores by error type:")
print(
    email_details.groupby("error_type")[
        "saved_url_risk_score"
    ].agg(["count", "mean", "min", "max"])
)

print("\nSaved files:")
print(email_output)
print(url_output)
