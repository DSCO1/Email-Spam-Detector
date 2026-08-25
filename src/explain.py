"""
Explainable AI (XAI) module for generating transparent, human-readable risk factors,
legitimate structural signals, and confidence bands for email predictions.
Uses legitimate_banking_signal_count and phishing_pressure_score features
to provide accurate explanations. Does NOT penalize generic financial terminology.
"""

from typing import Dict, Any, List, Tuple
import numpy as np

GENERIC_FINANCIAL_WORDS = {
    "account", "transaction", "payment", "debit", "credit", "inr", "amount",
    "bank", "statement", "salary", "emi", "deposit", "atm", "upi", "card",
    "details", "balance", "transferred", "credited", "debited", "successful",
    "savings", "withdrawal", "interest"
}


def categorize_confidence(
    spam_probability: float,
    threshold: float = 0.60,
    feat_dict: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Categorize model confidence and generate context-aware email recommendations.
    
    Confidence Level:
    - High: Probability far from decision threshold (|prob - threshold| >= 0.25)
    - Medium: Moderate distance from threshold (0.10 <= |prob - threshold| < 0.25)
    - Low: Near decision boundary (|prob - threshold| < 0.10)
    
    Recommendation:
    - Dynamically generated based on actual email features (banking, phishing, urgency, promo, or generic).
    """
    prob_pct = spam_probability * 100.0
    dist = abs(spam_probability - threshold)

    # Determine Model Confidence (distance from threshold)
    if dist >= 0.25:
        confidence_level = "High"
    elif dist >= 0.10:
        confidence_level = "Medium"
    else:
        confidence_level = "Low"

    is_spam = spam_probability >= threshold
    is_uncertain = (dist < 0.10)

    # Extract feature context if available
    feat_dict = feat_dict or {}
    has_banking = feat_dict.get("legitimate_banking_signal_count", 0) > 0
    has_phishing = feat_dict.get("phishing_keyword_count", 0) > 0
    has_urgency = feat_dict.get("urgent_word_count", 0) > 0
    has_suspicious_url = feat_dict.get("suspicious_url_count", 0) > 0
    has_promo = feat_dict.get("promotional_word_count", 0) > 0

    # Generate Dynamic Contextual Recommendation
    if is_uncertain:
        recommendation = "Prediction probability is near decision boundary; manual review recommended."
        band = "UNCERTAIN / REVIEW REQUIRED"
        badge_color = "amber"
    elif not is_spam:
        band = "LOW SPAM PROBABILITY"
        badge_color = "green"
        if has_banking:
            recommendation = "Legitimate banking notification detected. No suspicious credential request found."
        else:
            recommendation = "Legitimate email communication detected. No suspicious patterns found."
    else:
        band = "HIGH SPAM PROBABILITY"
        badge_color = "red"
        if has_phishing or has_suspicious_url:
            recommendation = "Potential phishing scam detected. Suspicious credential verification or link found."
        elif has_urgency:
            recommendation = "Suspicious email detected. Urgent account action or threat language present."
        elif has_promo:
            recommendation = "Promotional spam email detected. Reward or marketing offer pattern found."
        else:
            recommendation = "Potential spam email detected. Multiple risk factors identified."

    return {
        "level": confidence_level,
        "band": band,
        "recommendation": recommendation,
        "is_uncertain": is_uncertain,
        "badge_color": badge_color
    }


def format_explanations(
    feat_dict: Dict[str, Any],
    is_spam: bool
) -> Dict[str, List[str]]:
    """
    Format user-facing main risk signals and main legitimate signals.
    Uses legitimate_banking_signal_count and phishing_pressure_score for
    accurate, context-aware explanations.
    Does NOT label generic financial words as spam indicators.
    """
    risk_signals = []
    legitimate_signals = []

    has_phishing = feat_dict.get("phishing_keyword_count", 0) > 0
    has_urgency = feat_dict.get("urgent_word_count", 0) > 0
    has_promo = feat_dict.get("promotional_word_count", 0) > 0
    has_suspicious_url = feat_dict.get("suspicious_url_count", 0) > 0
    has_banking_signals = feat_dict.get("legitimate_banking_signal_count", 0) > 0
    phishing_pressure = feat_dict.get("phishing_pressure_score", 0)

    # 1. Check Genuine Phishing Risk Signals
    if has_phishing:
        risk_signals.append("⚠️ Credential/password/PIN verification phrase detected")

    if has_urgency:
        risk_signals.append("⚠️ Urgent account suspension threat or action required language")

    if has_promo:
        risk_signals.append("⚠️ Promotional spam, lottery prize, or guaranteed reward offer")

    if has_suspicious_url:
        risk_signals.append("⚠️ Suspicious IP-based URL or request to click external login link")

    if feat_dict.get("exclamation_count", 0) >= 3:
        risk_signals.append(f"⚠️ Excessive exclamation marks ({feat_dict['exclamation_count']} '!')")

    if feat_dict.get("uppercase_ratio", 0) > 0.35:
        risk_signals.append(f"⚠️ Excessive capitalization ratio ({feat_dict['uppercase_ratio']*100:.1f}% uppercase)")

    if phishing_pressure >= 5.0:
        risk_signals.append("⚠️ High phishing pressure score — multiple suspicious indicators combined")

    # 2. Check Legitimate Signals
    if has_banking_signals:
        legitimate_signals.append("✓ Normal transaction notification")
    else:
        legitimate_signals.append("✓ Standard email communication")

    if not has_phishing:
        legitimate_signals.append("✓ No credential request")
        legitimate_signals.append("✓ No request for OTP/PIN/password")

    if not has_suspicious_url:
        legitimate_signals.append("✓ No suspicious URL")

    if not has_urgency:
        legitimate_signals.append("✓ No urgency/threat language")

    if has_banking_signals:
        legitimate_signals.append("✓ Normal banking communication pattern")

    if not has_promo:
        legitimate_signals.append("✓ No promotional/lottery language")

    return {
        "risk_signals": risk_signals,
        "legitimate_signals": legitimate_signals
    }

