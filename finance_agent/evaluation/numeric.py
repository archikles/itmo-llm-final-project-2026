"""Extract and normalize numeric answers for deterministic grading."""

import re
from typing import Annotated

from pydantic import BaseModel, Field

NUMBER_RE = re.compile(
    r"(?P<paren>\()?(?P<sign>[-+])?\s*\$?\s*"
    r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?(paren)\))"
    r"\s*(?P<suffix>%|percent|pp|x|million|billion|thousand|m|bn)?",
    re.IGNORECASE,
)


class ExtractedNumber(BaseModel):
    """One numeric mention found in a model answer."""

    value: float
    unit_hint: str = ""
    raw: str
    position: Annotated[int, Field(ge=0)]


def _scale(value: float, suffix: str, unit: str | None) -> float:
    suffix = suffix.lower()
    unit_text = (unit or "").lower()
    if suffix in {"%", "percent", "pp"}:
        return value
    if suffix in {"billion", "bn"}:
        if "million" in unit_text:
            return value * 1000.0
        return value
    if suffix in {"million", "m"}:
        if "thousand" in unit_text:
            return value * 1000.0
        return value
    if suffix == "thousand":
        if "million" in unit_text:
            return value / 1000.0
        return value
    if "million" in unit_text and abs(value) >= 100_000_000:
        return value / 1_000_000.0
    if "million" in unit_text and abs(value) >= 100_000:
        return value / 1_000.0
    return value


def extract_numbers(text: str, unit: str | None = None) -> list[ExtractedNumber]:
    results: list[ExtractedNumber] = []
    for match in NUMBER_RE.finditer(text or ""):
        raw_number = match.group("number").replace(",", "")
        value = float(raw_number)
        if match.group("sign") == "-":
            value = -value
        suffix = match.group("suffix") or ""
        results.append(
            ExtractedNumber(
                value=_scale(value, suffix, unit),
                unit_hint=suffix,
                raw=match.group(0).strip(),
                position=match.start(),
            )
        )
    return results


def mixed_numeric_coverage(gold: str, predicted: str) -> float:
    """Share of gold numbers that also appear in the predicted answer."""
    gold_numbers = extract_numbers(gold)
    predicted_numbers = extract_numbers(predicted)
    if not gold_numbers:
        return 1.0
    hits = 0
    for gold_number in gold_numbers:
        tolerance = max(0.05, abs(gold_number.value) * 0.02)
        if any(
            abs(item.value - gold_number.value) <= tolerance
            for item in predicted_numbers
        ):
            hits += 1
    return hits / len(gold_numbers)


def _is_page_or_year(answer: str, item: ExtractedNumber) -> bool:
    start = max(0, item.position - 12)
    prefix = answer[start:item.position].lower()
    if "page" in prefix:
        return True
    window = answer[item.position : item.position + 4].upper()
    if window.startswith("10-Q") or window.startswith("10Q"):
        return True
    raw = item.raw.replace(",", "").replace("$", "").strip()
    if item.unit_hint:
        return False
    if "." in raw:
        return False
    return 1990 <= abs(item.value) <= 2100


def pick_predicted_value(
    answer: str,
    gold: float,
    unit: str | None,
    tolerance: float,
) -> float | None:
    """Choose the extracted number closest to gold, preferring later mentions."""
    candidates = [
        item
        for item in extract_numbers(answer, unit)
        if not _is_page_or_year(answer, item)
    ]
    if not candidates:
        candidates = extract_numbers(answer, unit)
    if not candidates:
        return None
    scored = sorted(
        candidates,
        key=lambda item: (abs(item.value - gold), -item.position),
    )
    best = scored[0]
    return best.value
