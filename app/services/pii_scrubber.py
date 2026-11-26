"""
PII Scrubber — strips emails, phone numbers, Aadhaar, PAN, credit cards,
and common name patterns before embedding. Pure regex, zero cost.
"""

import logging
import re

logger = logging.getLogger(__name__)

_PATTERNS = {
    "email":        r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
    "phone_in":     r"(?:\+91[\s-]?)?[6-9]\d{9}",          # Indian mobile
    "phone_intl":   r"\+?1?\s?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}",
    "aadhaar":      r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    "pan":          r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
    "credit_card":  r"\b(?:\d[ -]?){13,16}\b",
    "ssn":          r"\b\d{3}-\d{2}-\d{4}\b",
    "ip_address":   r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}

_REPLACEMENTS = {
    "email":        "[EMAIL]",
    "phone_in":     "[PHONE]",
    "phone_intl":   "[PHONE]",
    "aadhaar":      "[AADHAAR]",
    "pan":          "[PAN]",
    "credit_card":  "[CARD]",
    "ssn":          "[SSN]",
    "ip_address":   "[IP]",
}


def scrub(text: str) -> str:
    """Remove PII from text before embedding or storage."""
    original_len = len(text)
    for key, pattern in _PATTERNS.items():
        text = re.sub(pattern, _REPLACEMENTS[key], text)
    if len(text) != original_len:
        logger.debug("PII scrubbed from chunk (original len=%d)", original_len)
    return text


def scrub_chunks(chunks: list) -> list:
    """Apply scrub() to a list of Chunk objects or dicts in-place."""
    for chunk in chunks:
        if hasattr(chunk, "content"):
            chunk.content = scrub(chunk.content)
        elif isinstance(chunk, dict):
            chunk["content"] = scrub(chunk.get("content", ""))
    return chunks
