from __future__ import annotations

import json
import math
import re
from typing import Dict, List, Optional, Tuple

from .constants import NUMBER_TO_OPTION, OPTION_TO_NUMBER

def extract_option_letter(response: str) -> Optional[str]:
    """Extract A/B/C/D from free-form text without default fallback."""
    if not response or not isinstance(response, str):
        return None

    response = response.strip()
    tagged = re.findall(r"FINAL_OPTION\s*[:=]\s*([ABCD])", response, re.IGNORECASE)
    if tagged:
        return tagged[-1].upper()

    patterns = [
        r"answer\s*[:\-]\s*\[([ABCD])\]",
        r"\[([ABCD])\]",
        r"answer\s*[:\-]\s*([ABCD])\b",
        r"\b([ABCD])\b",
        r"answer\s*is\s*\[([ABCD])\]",
        r"answer\s*is\s*([ABCD])",
        r"the\s*answer\s*is\s*\[([ABCD])\]",
        r"the\s*answer\s*is\s*([ABCD])",
        r"choice\s*[:\-]\s*\[([ABCD])\]",
        r"option\s*[:\-]\s*\[([ABCD])\]",
    ]

    matches = []
    for pattern in patterns:
        for match in re.finditer(pattern, response, re.IGNORECASE):
            matches.append((match.start(), match.group(1).upper()))

    if matches:
        matches.sort(key=lambda x: x[0])
        return matches[-1][1]

    return None


def parse_response(response: str, default_option: str = "D") -> str:
    """Extract option letter, return default when no match is found."""
    letter = extract_option_letter(response)
    if letter:
        return letter

    if re.search(r"not\s+sure|unsure|uncertain|don\'?t\s+know", response or "", re.IGNORECASE):
        return "D"

    return default_option


def option_to_number(option: str) -> int:
    """Convert option letter (A/B/C/D) to number (0/1/2/3)."""
    return OPTION_TO_NUMBER.get((option or "").upper(), 3)


def number_to_option(number: int) -> str:
    """Convert numeric answer back to option letter."""
    return NUMBER_TO_OPTION.get(number, "D")


def extract_index_from_image_name(image_name: str) -> Optional[int]:
    """Extract index from image name (e.g., "0.jpg" -> 0, "123.png" -> 123)."""
    match = re.match(r"^(\d+)\.", image_name)
    if match:
        return int(match.group(1))
    return None


def parse_options_dict(option_text: str) -> Dict[str, str]:
    """Parse options text into a dict, e.g. {"A": "foo", ...}."""
    options = {"A": "", "B": "", "C": "", "D": ""}
    if not option_text:
        return options

    pattern = re.compile(r"([ABCD])\.\s*(.*?)(?=\n\s*[ABCD]\.|\Z)", re.DOTALL)
    for key, value in pattern.findall(option_text):
        options[key] = " ".join(value.strip().split())

    return options


def extract_json_objects(text: str) -> List[Dict]:
    """Extract JSON object candidates from free-form text."""
    if not text or not isinstance(text, str):
        return []

    cleaned = text.strip()
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE).replace("```", "")
    candidates = re.findall(r"\{(?:[^{}]|(?:\{[^{}]*\}))*\}", cleaned, re.DOTALL)

    parsed = []
    for c in candidates:
        try:
            obj = json.loads(c)
        except Exception:
            continue
        if isinstance(obj, dict):
            parsed.append(obj)
    return parsed


def extract_numeric_choices(option_text: str) -> Dict[str, int]:
    """Extract numeric choices from options, e.g. {'A':5, 'B':6}."""
    options = parse_options_dict(option_text)
    numbers = {}
    for k, v in options.items():
        match = re.search(r"-?\d+", v or "")
        if match:
            numbers[k] = int(match.group(0))
    return numbers


def _is_not_sure_option(letter: str, option_text: str) -> bool:
    options = parse_options_dict(option_text)
    t = (options.get(letter, "") or "").strip().lower()
    return "not sure" in t or "unsure" in t or "unknown" in t


def _nearest_numeric_option(
    count_value: int,
    option_text: str,
    *,
    prefer_high: bool = False,
    exclude_not_sure: bool = True,
) -> Optional[int]:
    numeric = extract_numeric_choices(option_text)
    if not numeric:
        return None

    candidates = []
    for letter, value in numeric.items():
        if exclude_not_sure and _is_not_sure_option(letter, option_text):
            continue
        candidates.append((letter, value))
    if not candidates:
        candidates = list(numeric.items())

    def tie_key(item: Tuple[str, int]) -> Tuple[int, int]:
        letter, value = item
        # abs diff first, then (prefer_high ? -value : value), then letter order.
        return (
            abs(value - int(count_value)),
            -value if prefer_high else value,
            ("A", "B", "C", "D").index(letter) if letter in ("A", "B", "C", "D") else 99,
        )

    best_letter, _ = sorted(candidates, key=tie_key)[0]
    return option_to_number(best_letter)


def match_count_to_option(count_value: int, option_text: str) -> Optional[int]:
    """Map a counted number to A/B/C/D option index when exact match exists."""
    numeric_choices = extract_numeric_choices(option_text)
    for letter, value in numeric_choices.items():
        if value == count_value:
            return option_to_number(letter)
    return None


def map_yes_no_options(option_text: str) -> Dict[str, int]:
    """Map semantic yes/no/not sure labels to option indices if available."""
    options = parse_options_dict(option_text)
    mapped = {}
    for letter, text in options.items():
        norm = (text or "").strip().lower()
        if "yes" in norm:
            mapped["yes"] = option_to_number(letter)
        elif norm == "no" or norm.startswith("no "):
            mapped["no"] = option_to_number(letter)
        elif "not sure" in norm or "unsure" in norm or "unknown" in norm:
            mapped["not_sure"] = option_to_number(letter)
    return mapped


def parse_coordinate_options(option_text: str) -> Dict[str, List[Tuple[int, int]]]:
    """Parse coordinate options like A.(2,4) or A.(1,1),(2,7)."""
    options = parse_options_dict(option_text)
    parsed: Dict[str, List[Tuple[int, int]]] = {}
    for letter, text in options.items():
        coords = []
        for row, col in re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", text or ""):
            coords.append((int(row), int(col)))
        if coords:
            parsed[letter] = coords
    return parsed
