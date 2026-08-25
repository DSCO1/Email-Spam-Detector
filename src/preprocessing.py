"""
Text preprocessing utilities for email content.
"""

import re
from bs4 import BeautifulSoup
from typing import List


URL_REGEX = re.compile(r"https?://[^\s<>\"]+|www\.[^\s<>\"]+", re.IGNORECASE)
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_REGEX = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
CURRENCY_REGEX = re.compile(r"[\$\&\€\£\¥]")
MULTI_SPACE_REGEX = re.compile(r"\s+")


def clean_html(text: str) -> str:
    """Remove HTML tags from text."""
    if not text or not isinstance(text, str):
        return ""
    if "<" in text and ">" in text:
        try:
            soup = BeautifulSoup(text, "html.parser")
            return soup.get_text(separator=" ")
        except Exception:
            return re.sub(r"<[^>]+>", " ", text)
    return text


def preprocess_text(
    text: str,
    lower: bool = True,
    normalize_urls: bool = False,
    normalize_emails: bool = False,
    preserve_indicators: bool = True
) -> str:
    """Clean and normalize raw text for NLP models."""
    if not isinstance(text, str) or not text.strip():
        return ""

    cleaned = clean_html(text)

    if normalize_urls:
        cleaned = URL_REGEX.sub(" HTTPURL ", cleaned)
    if normalize_emails:
        cleaned = EMAIL_REGEX.sub(" EMAILADDR ", cleaned)

    if lower:
        cleaned = cleaned.lower()

    cleaned = MULTI_SPACE_REGEX.sub(" ", cleaned).strip()
    return cleaned


def combine_subject_body(subject: str, body: str) -> str:
    """Combine email subject and body into a single string."""
    subj = subject if isinstance(subject, str) else ""
    bdy = body if isinstance(body, str) else ""
    return f"{subj.strip()} {bdy.strip()}".strip()
