"""Masking sensitive data: secrets and personal identifiers are replaced before they are stored.

A bank's staff will sometimes paste a customer's card number, or type "my PIN is 4821" into
the chat. That text must not end up in the conversation history, the LLM provider's logs or the
traces. So the user's message is masked BEFORE it enters the agent graph (app/agents/runner.py),
and answers are masked before they are stored (response agent).

    "My card 4111 1111 1111 1111 was declined"  ->  "My card [CARD ••••1111] was declined"
    "my PIN is 4821"                             ->  "my PIN is [SECRET]"

What is masked, and how it is recognised:

| Kind     | Example                         | Rule                                                  |
|----------|---------------------------------|-------------------------------------------------------|
| secret   | PIN 4821, password: Summer2026  | value after a secret word (password, PIN, OTP, CVV), when it contains a digit or follows "is", ":" or "=" |
| card     | 4111 1111 1111 1111             | 13-19 digits that pass the Luhn check; last 4 kept    |
| nic      | 851234567V, 198512345678        | Sri Lankan national ID, old and new format            |
| phone    | +94 77 123 4567, 0771234567     | Sri Lankan mobile numbers                             |
| email    | anuki@example.com               | e-mail addresses                                      |
| account  | 0012345678                      | any other run of 8 or more digits                     |

"What is the PIN reset policy?" is left alone: "reset" is a word, not a secret. Incident IDs
(INC-2026-014), dates and amounts (48,300) are not touched.
"""

import re
from dataclasses import dataclass, field

_SECRET = re.compile(
    r"\b(passwords?|passcodes?|pin(?:\s+(?:number|code))?|otp|one[- ]time (?:password|code)|cvv2?|cvc)\b"
    r"(\s*(?:is|was|=|:|-)?\s*)([^\s,;.]+)",
    re.IGNORECASE,
)
_CARD = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")
_NIC = re.compile(r"\b(?:\d{9}[VvXx]|(?:19|20)\d{10})\b")
_PHONE = re.compile(r"(?<!\d)(?:\+94[\s-]?|0)7\d(?:[\s-]?\d){7}(?!\d)")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_LONG_NUMBER = re.compile(r"(?<![\d-])\d{8,}(?![\d-])")


@dataclass
class Masked:
    text: str
    kinds: list[str] = field(default_factory=list)  # what was masked, e.g. ["card", "secret"]; never the values

    @property
    def changed(self) -> bool:
        return bool(self.kinds)


def luhn_valid(digits: str) -> bool:
    """The checksum every payment card number passes; random digit runs mostly do not."""
    total = 0
    for index, char in enumerate(reversed(digits)):
        number = int(char)
        if index % 2 == 1:
            number = number * 2 - 9 if number > 4 else number * 2
        total += number
    return total % 10 == 0


def mask_sensitive(text: str) -> Masked:
    kinds: list[str] = []

    def replace(kind: str, replacement):
        def apply(match: re.Match) -> str:
            result = replacement(match) if callable(replacement) else replacement
            if result != match.group(0):
                kinds.append(kind)
            return result
        return apply

    def secret(match: re.Match) -> str:
        word, separator, value = match.groups()
        is_assignment = separator.strip().lower() in {"is", "was", "=", ":", "-"}
        if not (is_assignment or any(c.isdigit() for c in value)) or value.startswith("["):
            return match.group(0)
        return f"{word}{separator}[SECRET]"

    def card(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return f"[CARD ••••{digits[-4:]}]" if luhn_valid(digits) else match.group(0)

    text = _SECRET.sub(replace("secret", secret), text)
    text = _CARD.sub(replace("card", card), text)
    text = _EMAIL.sub(replace("email", "[EMAIL]"), text)
    text = _NIC.sub(replace("nic", "[NIC]"), text)
    text = _PHONE.sub(replace("phone", "[PHONE]"), text)
    text = _LONG_NUMBER.sub(replace("account", "[NUMBER]"), text)
    return Masked(text, sorted(set(kinds)))
