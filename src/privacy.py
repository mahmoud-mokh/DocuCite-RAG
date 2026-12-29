"""Privacy-first PII scrubbing before text is sent to external LLM APIs."""

from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_TOKEN = "[REDACTED_EMAIL]"
PHONE_TOKEN = "[REDACTED_PHONE]"

# Standard RFC-like email pattern covering common business & personal addresses.
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Digit classes supporting both ASCII digits (0-9) and Arabic-Indic digits (٠-٩).
_D = r"[0-9\u0660-\u0669]"

# Phone patterns carefully scoped so dates (2025-01-15), prices (1,500 EGP),
# times (09:00-17:00), and section numbers (1.2.3) are NOT falsely masked:
# 1) International format starting with + or 00 (e.g. +20 100 555 0192, +1-415-555-0148)
# 2) Parenthesized area code (e.g. (415) 555-0148, (02) 2345-6789)
# 3) Local Egyptian/MENA mobile or landline numbers (010/011/012/015..., 05..., 02-23456789)
# 4) Standard 10-digit dashed/spaced North American phone numbers (415-555-0148)
PHONE_PATTERN = re.compile(
    rf"(?<!\w)("
    rf"(?:\+|00|\u0660\u0660){_D}{{1,3}}(?:[\s.\-()]?{_D}){{7,13}}"
    rf"|\({_D}{{2,4}}\)[\s.\-]?{_D}{{3,4}}[\s.\-]?{_D}{{4}}"
    rf"|(?:01[0125]|\u0660\u0661[\u0660\u0661\u0662\u0665])[\s.\-]?{_D}{{4}}[\s.\-]?{_D}{{4}}"
    rf"|(?:05|\u0660\u0665){_D}[\s.\-]?{_D}{{3}}[\s.\-]?{_D}{{4}}"
    rf"|(?:0[2-9]|\u0660[\u0662-\u0669])[\s.\-]{_D}{{7,8}}"
    rf"|{_D}{{3}}[\s.\-]{_D}{{3}}[\s.\-]{_D}{{4}}"
    rf")(?!\w)"
)

# Guard against accidentally matching ISO dates like 2025-01-15 or numeric ranges.
ISO_DATE_PATTERN = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$")


@dataclass(frozen=True)
class RedactionResult:
    """Result of PII masking on a single text block."""

    masked_text: str
    email_count: int
    phone_count: int

    @property
    def total_redactions(self) -> int:
        return self.email_count + self.phone_count


def scrub_pii(text: str) -> RedactionResult:
    """Mask email addresses and phone numbers while preserving prices, dates, and policy codes."""
    if not text:
        return RedactionResult(masked_text=text, email_count=0, phone_count=0)

    email_count = 0

    def _replace_email(_match: re.Match[str]) -> str:
        nonlocal email_count
        email_count += 1
        return EMAIL_TOKEN

    masked = EMAIL_PATTERN.sub(_replace_email, text)

    phone_count = 0

    def _replace_phone(match: re.Match[str]) -> str:
        nonlocal phone_count
        candidate = match.group(0).strip()
        if ISO_DATE_PATTERN.match(candidate):
            return match.group(0)
        # Ensure at least 8 digits are present to avoid short numeric codes
        digits_only = re.findall(_D, candidate)
        if len(digits_only) < 8:
            return match.group(0)
        phone_count += 1
        return PHONE_TOKEN

    masked = PHONE_PATTERN.sub(_replace_phone, masked)

    return RedactionResult(
        masked_text=masked,
        email_count=email_count,
        phone_count=phone_count,
    )
