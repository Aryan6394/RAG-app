"""Tests for PII scrubber."""
from app.services.pii_scrubber import scrub


def test_email_scrubbed():
    assert "[EMAIL]" in scrub("Contact us at hello@example.com")

def test_phone_in_scrubbed():
    assert "[PHONE]" in scrub("Call 9876543210 for support")

def test_pan_scrubbed():
    assert "[PAN]" in scrub("PAN number is ABCDE1234F")

def test_aadhaar_scrubbed():
    assert "[AADHAAR]" in scrub("Aadhaar: 1234 5678 9012")

def test_clean_text_unchanged():
    text = "Retrieval Augmented Generation is a technique."
    assert scrub(text) == text
