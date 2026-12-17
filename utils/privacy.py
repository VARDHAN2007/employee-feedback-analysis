"""Privacy safeguards for external API transmission and safe logging."""

import logging
import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EMP_ID_RE = re.compile(
    r"\b(?:EMP|EMPLOYEE|STAFF|ID)[-_:#\s]*\d{3,10}\b",
    re.IGNORECASE,
)
API_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")

_LOGGER = logging.getLogger("employee_feedback_analysis")
if not _LOGGER.handlers:
    _LOGGER.addHandler(logging.NullHandler())


def mask_sensitive_identifiers(text: str) -> str:
    """
    Apply best-effort masking to common personal identifiers before external API calls.

    Note: Pattern-based masking reduces accidental exposure of emails, phone numbers,
    SSNs, and numeric employee IDs, but complete anonymization is not guaranteed.
    """
    if not isinstance(text, str):
        return ""

    masked = EMAIL_RE.sub("[EMAIL]", text)
    masked = SSN_RE.sub("[ID]", masked)
    masked = EMP_ID_RE.sub("[EMPLOYEE_ID]", masked)
    masked = PHONE_RE.sub("[PHONE]", masked)
    return masked


def redact_secrets(text: str) -> str:
    """Redact API key patterns from diagnostic strings."""
    if not isinstance(text, str):
        return ""
    return API_KEY_RE.sub("[REDACTED_KEY]", text)


def log_safe_event(message: str, level: int = logging.INFO) -> None:
    """Log an operational message after redacting any API key patterns."""
    _LOGGER.log(level, redact_secrets(message))
