import json
import ipaddress
import joblib

from pathlib import Path
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "experiments" / "url_agent"

model = joblib.load(
    MODEL_DIR / "random_forest_url_full_train.joblib"
)

with open(MODEL_DIR / "config.json", "r") as f:
    config = json.load(f)

THRESHOLD = config["threshold"]
FEATURES = config["features"]

SUSPICIOUS_WORDS = [
    "login", "verify", "account", "update", "secure",
    "signin", "confirm", "password", "wallet", "bank",
    "suspend", "recover", "validation"
]


def extract_url_features(url):
    url = str(url)

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname or ""
        path = parsed.path
        query = parsed.query
        fragment = parsed.fragment

        try:
            ipaddress.ip_address(hostname)
            is_ip = 1
        except ValueError:
            is_ip = 0

    except ValueError:
        hostname = ""
        path = ""
        query = ""
        fragment = ""
        is_ip = 0

    return {
        "url_length": len(url),
        "domain_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "digit_count": sum(c.isdigit() for c in url),
        "special_char_count": sum(not c.isalnum() for c in url),
        "subdomain_count": max(0, len(hostname.split(".")) - 2),
        "has_ip": is_ip,
        "has_punycode": int("xn--" in hostname.lower()),
        "has_at_symbol": int("@" in url),
        "has_query": int(bool(query)),
        "has_fragment": int(bool(fragment)),
        "suspicious_word_count": sum(
            word in url.lower() for word in SUSPICIOUS_WORDS
        )
    }


def analyze_url(url):
    import pandas as pd

    features = extract_url_features(url)

    feature_df = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )

    probability = float(model.predict_proba(feature_df)[0][1])
    prediction = int(probability >= THRESHOLD)

    return {
        "agent": "url",
        "prediction": "suspicious" if prediction == 1 else "benign",
        "suspicious_probability": probability,
        "threshold": THRESHOLD
    }


def analyze_email_urls(email_text):
    import re
    import numpy as np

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

    if not urls:
        return {
            "agent": "url",
            "status": "unavailable",
            "risk_score": None,
            "risk_level": "unavailable",
            "url_count": 0
        }

    probabilities = [
        analyze_url(url)["suspicious_probability"]
        for url in urls
    ]

    risk_score = float(np.mean(probabilities))

    config_path = MODEL_DIR / "email_aggregation_config.json"

    with open(config_path, "r") as f:
        aggregation_config = json.load(f)

    email_threshold = aggregation_config["email_suspicion_threshold"]

    return {
        "agent": "url",
        "status": "available",
        "risk_score": risk_score,
        "risk_level": (
            "high" if risk_score >= email_threshold else "low"
        ),
        "url_count": len(urls)
    }
