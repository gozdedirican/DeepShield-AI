
import ipaddress
from email import policy
from email.parser import BytesParser, Parser
from email.utils import parseaddr
from io import StringIO


FREE_EMAIL_PROVIDERS = {
    "gmail.com", "googlemail.com",
    "outlook.com", "outlook.fr", "outlook.de",
    "hotmail.com", "hotmail.fr", "hotmail.de",
    "live.com", "live.fr",
    "yahoo.com", "yahoo.fr", "yahoo.co.uk", "yahoo.de",
    "icloud.com", "me.com", "mac.com",
    "aol.com", "proton.me", "protonmail.com",
    "gmx.com", "gmx.de", "mail.com",
    "yandex.com", "yandex.ru"
}


def get_email_domain(value):
    address = parseaddr(str(value))[1].lower()

    if "@" not in address:
        return None

    return address.rsplit("@", 1)[1]


def parse_email(email_content):
    if isinstance(email_content, bytes):
        return BytesParser(policy=policy.default).parsebytes(email_content)

    return Parser(policy=policy.default).parse(
        StringIO(str(email_content))
    )


def analyze_identity(email_content):
    msg = parse_email(email_content)

    from_name, from_address = parseaddr(msg.get("From", ""))
    _, reply_address = parseaddr(msg.get("Reply-To", ""))
    _, return_address = parseaddr(msg.get("Return-Path", ""))

    from_domain = get_email_domain(from_address)
    reply_domain = get_email_domain(reply_address)
    return_domain = get_email_domain(return_address)

    try:
        ipaddress.ip_address(from_domain or "")
        from_domain_is_ip = 1
    except ValueError:
        from_domain_is_ip = 0

    features = {
        "from_reply_domain_mismatch": int(
            bool(from_domain and reply_domain and from_domain != reply_domain)
        ),
        "from_return_path_mismatch": int(
            bool(from_domain and return_domain and from_domain != return_domain)
        ),
        "display_name_present": int(bool(from_name.strip())),
        "from_domain_is_free_email": int(
            from_domain in FREE_EMAIL_PROVIDERS
        ),
        "from_domain_is_ip": from_domain_is_ip,
        "reply_to_present": int(bool(reply_address))
    }

    score = 0
    score += 2 * features["from_reply_domain_mismatch"]
    score += 2 * features["from_return_path_mismatch"]
    score += features["from_domain_is_free_email"]
    score += 1 - features["display_name_present"]

    if score == 0:
        risk_level = "Low"
    elif score <= 2:
        risk_level = "Review"
    else:
        risk_level = "High"

    return {
        "agent": "identity",
        **features,
        "identity_risk_score": score,
        "identity_risk_level": risk_level
    }
