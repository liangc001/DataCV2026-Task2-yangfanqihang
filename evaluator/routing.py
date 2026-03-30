from __future__ import annotations

import json
import re
from typing import Optional, Tuple

from .constants import ILLUSION_TYPES, OPTION_TO_NUMBER, SOLVER_TYPES
from .parsing_options import (
    _is_not_sure_option,
    extract_json_objects,
    extract_numeric_choices,
    extract_option_letter,
    map_yes_no_options,
)

def normalize_illusion_type(text: str) -> str:
    """Map arbitrary router output to one of the six valid labels."""
    candidate = (text or "").strip().upper()
    if not candidate:
        return "VI"

    if candidate.startswith("ERROR"):
        return "VI"

    # Handle explicit key-value formats first.
    for pattern in [
        r"(?:ILLUSION_TYPE|TYPE|LABEL)\s*[:=]\s*(VA|CI|MI|GI|GSI|VI)\b",
        r"\"(?:ILLUSION_TYPE|TYPE|LABEL)\"\s*:\s*\"?(VA|CI|MI|GI|GSI|VI)\"?",
    ]:
        match = re.search(pattern, candidate, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    # Remove common enumerations to avoid false positives from "[VA, CI, ...]".
    stripped = re.sub(
        r"\[\s*VA\s*,\s*CI\s*,\s*MI\s*,\s*GI\s*,\s*GSI\s*,\s*VI\s*\]",
        " ",
        candidate,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(
        r"VA\s*,\s*CI\s*,\s*MI\s*,\s*GI\s*,\s*GSI\s*,\s*VI",
        " ",
        stripped,
        flags=re.IGNORECASE,
    )

    # Prefer the last concise token-like line.
    for line in reversed(stripped.splitlines()):
        compact = line.strip(" .:;`\"'[]()")
        if compact in ILLUSION_TYPES:
            return compact
        if len(compact) <= 24:
            match = re.search(r"\b(VA|CI|MI|GI|GSI|VI)\b", compact, re.IGNORECASE)
            if match:
                return match.group(1).upper()

    hits = re.findall(r"\b(VA|CI|MI|GI|GSI|VI)\b", stripped, re.IGNORECASE)
    if hits:
        return hits[-1].upper()

    return "VI"


def normalize_solver_type(text: str) -> str:
    candidate = (text or "").strip().upper()
    if not candidate:
        return "MULTI_AGENT"
    if candidate.startswith("ERROR"):
        return "MULTI_AGENT"

    for pattern in [
        r"(?:SOLVER|ROUTE|LABEL|TYPE)\s*[:=]\s*(" + "|".join(SOLVER_TYPES) + r")\b",
        r"\"(?:SOLVER|ROUTE|LABEL|TYPE)\"\s*:\s*\"?(" + "|".join(SOLVER_TYPES) + r")\"?",
    ]:
        match = re.search(pattern, candidate, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    for line in reversed(candidate.splitlines()):
        compact = line.strip(" .:;`\"'[]()")
        if compact in SOLVER_TYPES:
            return compact
        if len(compact) <= 64:
            hit = re.search(r"\b(" + "|".join(SOLVER_TYPES) + r")\b", compact, re.IGNORECASE)
            if hit:
                return hit.group(1).upper()

    hits = re.findall(r"\b(" + "|".join(SOLVER_TYPES) + r")\b", candidate, re.IGNORECASE)
    if hits:
        return hits[-1].upper()

    return "MULTI_AGENT"


def template_solver_router(question_text: str, option_text: str) -> Optional[str]:
    q = (question_text or "").replace("\n", " ").strip().lower()
    if not q:
        return None
    if "how many fingers" in q or "how many toes" in q:
        return "COUNT_DIGITS"
    if "is the image moving or pulsing" in q:
        return "MOTION_STATIC_CHECK"
    if (
        "is this a three-dimensional figure" in q
        or "can the figure shown in the image exist in the real three-dimensional world" in q
    ):
        return "IS_3D_FIGURE"
    if "what number or word is shown in the image" in q:
        return "HIDDEN_TEXT"
    if "are the areas pointed to by arrows a and b the same color" in q:
        return "COLOR_ARROW_AB"
    if "find the object that is different from the others" in q:
        return "GI_ODD_OBJECT"
    if (
        "are there people visible in the image" in q
        or "is a person visible in the image" in q
        or "are there any people in the image" in q
        or "is there a person sitting on the stairs" in q
        or "are there any people" in q
    ):
        return "PEOPLE_VISIBILITY"
    if "how many colors of squares are in the images" in q:
        return "COLOR_SQUARE_COUNT"
    if "how many different sizes and colors of circles are in the image" in q:
        return "COLOR_SQUARE_COUNT"
    if "how many faces do you see in the image" in q:
        return "GENERIC_NUMERIC_COUNT"
    if "how many trees are in the image" in q:
        return "GENERIC_NUMERIC_COUNT"
    if "how many people are on this person's hand" in q:
        return "GENERIC_NUMERIC_COUNT"
    if "how many human figures" in q or "how many people are in the image" in q:
        return "HUMAN_FIGURE_COUNT"
    yn_map = map_yes_no_options(option_text)
    if "yes" in yn_map and "no" in yn_map:
        return "BINARY_VISUAL_CHECK"

    text = f"{question_text}\n{option_text}".lower()
    if "not sure" in text and any(k in text for k in ["fingers", "toes"]):
        return "COUNT_DIGITS"
    return None

def template_router(question_text: str) -> Optional[str]:
    """Fast deterministic routing for stable recurring question templates."""
    q = (question_text or "").replace("\n", " ").strip().lower()
    if not q:
        return None

    if "how many fingers" in q or "how many toes" in q:
        return "VA"
    if "is the image moving or pulsing" in q:
        return "MI"
    if (
        "is this a three-dimensional figure" in q
        or "can the figure shown in the image exist in the real three-dimensional world" in q
    ):
        return "GSI"
    if "find the object that is different from the others" in q:
        return "GI"
    if "are the areas pointed to by arrows a and b the same color" in q:
        return "CI"
    if "what number or word is shown in the image" in q:
        return "CI"
    if "how many colors of squares are in the images" in q:
        return "VI"

    return None


def heuristic_router(question_text: str, option_text: str) -> str:
    """Keyword fallback when router model fails."""
    templated = template_router(question_text)
    if templated:
        return templated

    text = f"{question_text}\n{option_text}".lower()

    if any(k in text for k in ["color", "colour", "brightness", "lighter", "darker", "shade"]):
        return "CI"
    if any(k in text for k in ["moving", "motion", "spinning", "rotate", "vibrate", "shifting"]):
        return "MI"
    if any(k in text for k in ["three-dimensional", "3d", "real world", "impossible figure"]):
        return "GSI"
    if any(
        k in text
        for k in [
            "longer",
            "shorter",
            "parallel",
            "angle",
            "distance",
            "perspective",
            "larger",
            "smaller",
            "closer",
            "farther",
            "line",
        ]
    ):
        return "GSI"
    if any(k in text for k in ["hidden", "contour", "outline", "shape", "silhouette", "figure"]):
        return "GI"
    if any(
        k in text
        for k in [
            "how many fingers",
            "fingers",
            "hands",
            "legs",
            "arms",
            "anomaly",
            "extra",
            "missing",
            "impossible",
        ]
    ):
        return "VA"

    return "VI"


def parse_final_answer(response: str) -> Optional[int]:
    """Parse judge response to get final numeric answer in [0, 1, 2, 3]."""
    if not response or not isinstance(response, str):
        return None

    cleaned = response.strip()
    if cleaned.upper().startswith("ERROR"):
        return None

    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE).replace("```", "")

    candidates = []
    stripped = cleaned.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    candidates.extend(re.findall(r"\{[^{}]+\}", cleaned, re.DOTALL))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue

        for key in ("final_answer", "answer", "prediction"):
            if key not in parsed:
                continue

            value = parsed[key]
            if isinstance(value, str):
                value = value.strip().upper()
                if value in OPTION_TO_NUMBER:
                    return OPTION_TO_NUMBER[value]
                if re.fullmatch(r"[0-3]", value):
                    return int(value)

            if isinstance(value, (int, float)):
                ivalue = int(value)
                if float(value) == float(ivalue) and 0 <= ivalue <= 3:
                    return ivalue

    match = re.search(r"\"?final_answer\"?\s*[:=]\s*\"?([0-3])\"?", cleaned, re.IGNORECASE)
    if match:
        return int(match.group(1))

    if re.fullmatch(r"\s*[0-3]\s*", cleaned):
        return int(cleaned.strip())

    letter = extract_option_letter(cleaned)
    if letter:
        return OPTION_TO_NUMBER[letter]

    return None


def numeric_option_range(
    option_text: str, *, exclude_not_sure: bool = True
) -> Optional[Tuple[int, int]]:
    """Return (min, max) numeric option values when present."""
    numeric = extract_numeric_choices(option_text)
    if not numeric:
        return None
    values = []
    for letter, value in numeric.items():
        if exclude_not_sure and _is_not_sure_option(letter, option_text):
            continue
        values.append(int(value))
    if not values:
        values = [int(v) for v in numeric.values()]
    if not values:
        return None
    return min(values), max(values)
