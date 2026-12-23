"""Unicode scalar validation helpers."""

from __future__ import annotations

SURROGATE_REPLACEMENT = "\ufffd"


def contains_surrogate(value: str) -> bool:
    return any(0xD800 <= ord(char) <= 0xDFFF for char in value)


def reject_surrogates(value: str) -> str:
    if contains_surrogate(value):
        raise ValueError("unpaired Unicode surrogate is not allowed")
    return value


def replace_surrogates(value: str) -> str:
    if not contains_surrogate(value):
        return value
    return "".join(
        SURROGATE_REPLACEMENT if 0xD800 <= ord(char) <= 0xDFFF else char
        for char in value
    )


__all__ = [
    "SURROGATE_REPLACEMENT",
    "contains_surrogate",
    "reject_surrogates",
    "replace_surrogates",
]
