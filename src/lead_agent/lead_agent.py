
from src.email_agent.email_agent import analyze_email
from src.url_agent.url_agent import analyze_email_urls
from src.identity_agent.identity_agent import analyze_identity


def analyze_case(email_text, raw_email, urls=None):

    email_result = analyze_email(email_text)
    url_result = analyze_email_urls(email_text)
    identity_result = analyze_identity(raw_email)

    return {
        "system": "static_fusion",
        "email_analysis": email_result,
        "url_analysis": url_result,
        "identity_analysis": identity_result
    }


def static_fusion_decision(case_result):

    email = case_result["email_analysis"]

    lr_prediction = email["prediction"]
    cnn_prediction = email["cnn_analysis"]["prediction"]

    models_agree = lr_prediction == cnn_prediction

    votes = 0

    if models_agree and lr_prediction == "suspicious":
        votes += 1

    url = case_result["url_analysis"]

    if url is not None and url["risk_level"] == "high":
        votes += 1

    identity = case_result["identity_analysis"]

    if identity["identity_risk_level"] == "High":
        votes += 1

    decision = "suspicious" if votes >= 2 else "normal"

    return {
        "system": "static_fusion",
        "decision": decision,
        "suspicious_votes": votes,
        "total_agents": 3,
        "email_models_agree": models_agree
    }


def adaptive_analyze_case(email_text, raw_email, urls=None):

    email_result = analyze_email(email_text)

    lr_prediction = email_result["prediction"]
    cnn_prediction = email_result["cnn_analysis"]["prediction"]

    models_agree = lr_prediction == cnn_prediction
    probability = email_result["suspicious_probability"]

    if not models_agree:
        route = "model_disagreement"
        selected_agents = ["email", "url", "identity"]

    elif probability >= 0.80:
        route = "high_suspicion"
        selected_agents = ["email", "url", "identity"]

    elif probability <= 0.20:
        route = "high_normal_confidence"
        selected_agents = ["email"]

    else:
        route = "uncertain"
        selected_agents = ["email", "url", "identity"]

    url_result = None
    identity_result = None

    if "url" in selected_agents:
        url_result = analyze_email_urls(email_text)

    if "identity" in selected_agents:
        identity_result = analyze_identity(raw_email)

    return {
        "system": "adaptive_multi_agent",
        "route": route,
        "selected_agents": selected_agents,
        "models_agree": models_agree,
        "email_analysis": email_result,
        "url_analysis": url_result,
        "identity_analysis": identity_result
    }


def adaptive_decision(adaptive_result):

    route = adaptive_result["route"]
    email_result = adaptive_result["email_analysis"]

    if route == "high_suspicion":

        url = adaptive_result["url_analysis"]

        url_suspicious = (
            url is not None and url["risk_level"] == "high"
        )

        identity = adaptive_result["identity_analysis"]

        identity_high = (
            identity is not None
            and identity["identity_risk_level"] == "High"
        )

        if url_suspicious or identity_high:
            decision = "suspicious"
        else:
            decision = "review"

    elif route == "high_normal_confidence":
        decision = "normal"

    else:
        votes = 0

        if email_result["prediction"] == "suspicious":
            votes += 1

        url = adaptive_result["url_analysis"]

        if url is not None and url["risk_level"] == "high":
            votes += 1

        identity = adaptive_result["identity_analysis"]

        if (
            identity is not None
            and identity["identity_risk_level"] == "High"
        ):
            votes += 1

        if votes >= 2:
            decision = "suspicious"
        elif votes == 0:
            decision = "normal"
        else:
            decision = "review"

    return {
        "system": "adaptive_multi_agent",
        "decision": decision,
        "route": route
    }

