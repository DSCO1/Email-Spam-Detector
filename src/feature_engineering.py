"""
Enhanced feature engineering module for extracting structural, security,
syntactic, and domain-specific risk signals from email messages.
Specifically avoids penalizing generic financial terminology.
Adds legitimate_banking_signal_count and phishing_pressure_score to
distinguish routine banking notifications from phishing attempts.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, Any, List


URL_REGEX = re.compile(r"https?://[^\s<>\"]+|www\.[^\s<>\"]+", re.IGNORECASE)
IP_URL_REGEX = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", re.IGNORECASE)
SUSPICIOUS_URL_REGEX = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}|http://(?!localhost|127\.0\.0\.1)", re.IGNORECASE)
PUNCTUATION_REGEX = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")
CURRENCY_REGEX = re.compile(r"[\$\&\€\£\¥]")

# Explicit Threat & Urgency Phrases (NOT generic financial terms)
URGENCY_THREAT_WORDS = {
    "account frozen", "legal action", "suspended within 24 hours", "permanent cancellation",
    "act immediately", "unauthorized attempt", "immediate action required", "verify within 24 hours",
    "account terminated", "security breach alert", "unrecognized login",
    "permanently suspended", "will be frozen", "will be locked", "will be terminated",
    "will be suspended", "will be deactivated", "will be blocked",
    "account will be", "must verify", "mandatory to",
}

# Explicit Credential Phishing Phrases (NOT standalone terms like 'account' or 'payment')
PHISHING_CREDENTIAL_WORDS = {
    "verify identity", "account suspended", "account locked", "confirm password",
    "update billing", "enter your password", "submit your pin", "verify credentials",
    "unusual activity detected", "confirm login id", "verify billing details",
    "confirm card details", "card locked", "reactivate card", "re-activate online",
    "tax refund", "unclaimed tax refund", "credit limit upgrade", "restore account",
    "enter your pin", "enter your otp", "share the otp", "share your otp",
    "provide your password", "provide your pin", "confirm your identity",
    "enter your card number", "enter your cvv", "submit your password",
    "enter your account number", "verify your bank", "confirm your account",
    "click the link below", "click here to claim", "click the secure link",
    "update your payment method",
}

PROMOTIONAL_SPAM_WORDS = {
    "100% free", "claim your prize", "lottery winner", "guaranteed cash", "90% off discount",
    "instant reward", "winner notification", "click here to claim", "won an iphone",
    "mega millions", "jackpot winner", "claim your toyota", "claim vehicle", "claim your reward",
    "double your money", "guaranteed returns", "no risk",
}

# Patterns that indicate LEGITIMATE banking notifications (not phishing)
LEGITIMATE_BANKING_PATTERNS = {
    # Core transaction confirmations
    "has been credited", "has been debited", "was completed successfully",
    "was successfully completed", "was completed from", "was processed from",
    "has been transferred", "has been deducted", "has been received",
    "has been processed", "has been withdrawn",
    # Balance patterns
    "available balance", "updated balance", "current balance",
    "balance: inr", "balance: rs", "closing balance", "opening balance",
    # Reference patterns
    "transaction reference", "transaction details", "transaction id",
    "transaction ref", "neft reference", "imps reference", "upi reference",
    "upi ref", "neft ref", "imps ref", "rtgs utr", "cheque no", "fd no",
    "loan account", "loan no",
    # ATM-specific patterns
    "atm cash withdrawal", "cash withdrawal of", "atm withdrawal of",
    "atm id", "atm transaction",
    # Account/Card patterns
    "account ending", "card ending", "from your account", "to your account",
    "from your savings", "to your savings",
    # Institutional patterns
    "thank you for banking", "banking with us", "customer services team",
    "digital banking team", "for any queries", "contact our customer service",
    "view the complete transaction", "check your passbook",
    "net banking or mobile banking", "official banking application",
    # Product-specific patterns
    "maturity amount", "interest has been credited", "interest of inr",
    "emi of inr", "emi has been", "sip installment",
    "reward points summary", "statement for the period",
    "auto-renewed", "has matured", "total dues", "minimum due",
    "due date", "next emi",
    # Operations
    "successfully registered", "successfully updated",
    "standing instruction", "demand draft",
    # Short confirmation patterns
    "payment of inr", "withdrawal of inr", "transfer of inr",
    "credited to your", "debited from your",
}


FEATURE_COLUMNS = [
    "has_html",
    "attachment_count",
    "url_count",
    "subject_length",
    "body_length",
    "html_length",
    "word_count",
    "digit_count",
    "exclamation_count",
    "uppercase_count",
    "uppercase_ratio",
    "punctuation_count",
    "question_mark_count",
    "currency_symbol_count",
    "urgent_word_count",
    "promotional_word_count",
    "phishing_keyword_count",
    "suspicious_url_count",
    "url_density",
    "subject_word_count",
    "average_word_length",
    "special_character_ratio",
    "legitimate_banking_signal_count",
    "phishing_pressure_score",
]


def extract_features_from_dict(raw_email: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract engineered metadata & security features from a single raw email dictionary.
    """
    subject = str(raw_email.get("subject", "") or "")
    body = str(raw_email.get("body", "") or "")
    html_content = str(raw_email.get("html_content", "") or "")
    
    att_raw = raw_email.get("attachment_count", 0)
    try:
        attachment_count = int(att_raw) if (pd.notna(att_raw) and str(att_raw).strip() != "") else 0
    except (ValueError, TypeError):
        attachment_count = 0

    combined_text = f"{subject} {body}"
    lower_text = combined_text.lower()
    text_len = len(combined_text)
    words = combined_text.split()
    word_count = len(words)

    has_html = 1 if (html_content.strip() or "<html" in body.lower() or "<body" in body.lower()) else 0
    all_urls = URL_REGEX.findall(combined_text) + URL_REGEX.findall(html_content)
    url_count = len(all_urls)
    suspicious_url_count = len(SUSPICIOUS_URL_REGEX.findall(combined_text)) + len(IP_URL_REGEX.findall(html_content))

    subject_len = len(subject)
    body_len = len(body)
    html_len = len(html_content)
    subject_word_count = len(subject.split())

    digit_count = sum(c.isdigit() for c in combined_text)
    exclamation_count = combined_text.count("!")
    question_mark_count = combined_text.count("?")
    uppercase_count = sum(c.isupper() for c in combined_text)
    
    uppercase_ratio = uppercase_count / max(50, text_len)

    punctuation_count = len(PUNCTUATION_REGEX.findall(combined_text))
    currency_symbol_count = len(CURRENCY_REGEX.findall(combined_text))
    special_character_ratio = punctuation_count / max(50, text_len)

    urgent_word_count = sum(1 for w in URGENCY_THREAT_WORDS if w in lower_text)
    promotional_word_count = sum(1 for w in PROMOTIONAL_SPAM_WORDS if w in lower_text)
    phishing_keyword_count = sum(1 for w in PHISHING_CREDENTIAL_WORDS if w in lower_text)

    url_density = url_count / max(1, word_count)
    avg_word_len = sum(len(w) for w in words) / max(1, word_count)

    # New feature: count of legitimate banking notification patterns
    legitimate_banking_signal_count = sum(
        1 for pattern in LEGITIMATE_BANKING_PATTERNS if pattern in lower_text
    )

    # New feature: phishing pressure = credential + urgency + suspicious URLs combined
    # This gives a strong composite signal specifically for phishing behavior
    phishing_pressure_score = (
        phishing_keyword_count * 3.0 +
        urgent_word_count * 2.0 +
        suspicious_url_count * 2.5 +
        promotional_word_count * 1.5
    )

    return {
        "has_html": has_html,
        "attachment_count": attachment_count,
        "url_count": url_count,
        "subject_length": subject_len,
        "body_length": body_len,
        "html_length": html_len,
        "word_count": word_count,
        "digit_count": digit_count,
        "exclamation_count": exclamation_count,
        "uppercase_count": uppercase_count,
        "uppercase_ratio": uppercase_ratio,
        "punctuation_count": punctuation_count,
        "question_mark_count": question_mark_count,
        "currency_symbol_count": currency_symbol_count,
        "urgent_word_count": urgent_word_count,
        "promotional_word_count": promotional_word_count,
        "phishing_keyword_count": phishing_keyword_count,
        "suspicious_url_count": suspicious_url_count,
        "url_density": url_density,
        "subject_word_count": subject_word_count,
        "average_word_length": avg_word_len,
        "special_character_ratio": special_character_ratio,
        "legitimate_banking_signal_count": legitimate_banking_signal_count,
        "phishing_pressure_score": phishing_pressure_score,
    }


def add_engineered_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute engineered numerical features for an entire DataFrame.
    """
    df = df.copy()

    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    if "html_content" not in df.columns:
        df["html_content"] = ""
    else:
        df["html_content"] = df["html_content"].fillna("")

    if "attachment_count" not in df.columns:
        df["attachment_count"] = 0
    else:
        df["attachment_count"] = df["attachment_count"].fillna(0)

    features_list = [
        extract_features_from_dict({
            "subject": s,
            "body": b,
            "html_content": h,
            "attachment_count": a
        })
        for s, b, h, a in zip(df["subject"], df["body"], df["html_content"], df["attachment_count"])
    ]

    features_df = pd.DataFrame(features_list)
    for col in FEATURE_COLUMNS:
        df[col] = features_df[col]

    return df
