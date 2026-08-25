"""
Text preprocessing and cleaning pipeline for Email Spam Detection.
Preserves important spam indicators such as punctuation, capitalization,
numbers, currency symbols, and URL tokens.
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
    """
    Remove HTML markup while preserving plain text payload.
    """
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
    """
    Preprocess raw text for NLP models.

    Args:
        text: Input string (subject, body, or combined text)
        lower: If True, convert text to lowercase
        normalize_urls: If True, replace URLs with a token ' HTTPURL '
        normalize_emails: If True, replace emails with a token ' EMAILADDR '
        preserve_indicators: If True, keep special characters ($ % !) intact

    Returns:
        Cleaned text string
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Strip HTML first if present
    cleaned = clean_html(text)

    # Optionally replace tokens
    if normalize_urls:
        cleaned = URL_REGEX.sub(" HTTPURL ", cleaned)
    if normalize_emails:
        cleaned = EMAIL_REGEX.sub(" EMAILADDR ", cleaned)

    if lower:
        cleaned = cleaned.lower()

    # Normalize whitespace
    cleaned = MULTI_SPACE_REGEX.sub(" ", cleaned).strip()
    return cleaned


def combine_subject_body(subject: str, body: str) -> str:
    """
    Combine email subject and body into a single unified text string.
    """
    subj = subject if isinstance(subject, str) else ""
    bdy = body if isinstance(body, str) else ""
    return f"{subj.strip()} {bdy.strip()}".strip()
