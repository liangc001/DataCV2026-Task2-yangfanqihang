from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from .parsing_options import extract_numeric_choices, map_yes_no_options


def _normalize_text(text: str) -> str:
    return (text or "").replace("\n", " ").strip().lower()


def _option_lines(option_text: str) -> List[str]:
    lines = []
    for line in (option_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[A-D][\.\):]\s*", "", line, flags=re.IGNORECASE)
        if line:
            lines.append(line)
    return lines


def _token_charset(option_lines: List[str]) -> str:
    normalized_parts = []
    for line in option_lines:
        line = re.sub(r"\b(?:and|or|not sure)\b", " ", line, flags=re.IGNORECASE)
        normalized_parts.append(line)
    joined = " ".join(normalized_parts)
    has_alpha = any(ch.isalpha() for ch in joined)
    has_digit = any(ch.isdigit() for ch in joined)
    if has_alpha and has_digit:
        return "alnum"
    if has_digit:
        return "digits"
    if has_alpha:
        return "alpha"
    return "other"


def _token_length_band(option_lines: List[str]) -> str:
    content = [re.sub(r"\s+", "", line) for line in option_lines if line.lower() != "not sure"]
    if not content:
        return "empty"
    max_len = max(len(token) for token in content)
    if max_len <= 1:
        return "len1"
    if max_len <= 2:
        return "len2"
    if max_len <= 4:
        return "len3_4"
    return "len5p"


def _separator_band(option_lines: List[str]) -> str:
    joined = " ".join(option_lines).lower()
    if " and " in joined:
        return "word_sep"
    if any(sep in joined for sep in (" ", "-", "_", "/")):
        return "symbol_sep"
    return "compact"


def _count_range_band(values: List[int]) -> str:
    if not values:
        return "unknown"
    max_value = max(values)
    if max_value <= 4:
        return "tiny"
    if max_value <= 6:
        return "small"
    if max_value <= 8:
        return "mid"
    if max_value <= 12:
        return "large"
    return "xlarge"


def _count_density_band(values: List[int]) -> str:
    if len(values) <= 1:
        return "single"
    span = max(values) - min(values)
    if span <= 1:
        return "tight"
    if span <= 2:
        return "adjacent"
    if span <= 4:
        return "spread"
    return "wide"


def _binary_template_family(question_text: str) -> str:
    q = _normalize_text(question_text)
    patterns = [
        ("symmetry", ("symmetrical", "symmetry")),
        ("hole", ("hole",)),
        ("parallel", ("parallel",)),
        ("equal_length", ("equal in length", "same length")),
        ("same_area", ("area of each shape", "areas pointed", "same area")),
        ("fall_crack", ("fall into the crack",)),
        ("fish_water", ("fish in the water",)),
        ("numbers_visible", ("numbers in the image",)),
        ("same_bridge", ("same bridge",)),
        ("can_roll", ("ball in the picture roll",)),
        ("lift", ("lift the car",)),
        ("touching", ("touching",)),
        ("visibility", ("visible in the image", "any people")),
    ]
    for family, needles in patterns:
        if any(needle in q for needle in needles):
            return family
    return "generic"


@dataclass(frozen=True)
class SolverRoutePlan:
    solver: str
    primary_route: str
    subroute: str
    route_id: str
    reason: str
    features: Dict[str, object]

    def to_payload(self) -> Dict[str, object]:
        return {
            "solver": self.solver,
            "primary_route": self.primary_route,
            "subroute": self.subroute,
            "route_id": self.route_id,
            "reason": self.reason,
            "features": dict(self.features),
        }


def build_solver_route_plan(solver: str, question_text: str, option_text: str) -> SolverRoutePlan:
    q = _normalize_text(question_text)
    option_lines = _option_lines(option_text)
    numeric_values = sorted(int(value) for value in extract_numeric_choices(option_text).values())
    yn_map = map_yes_no_options(option_text)

    if solver == "COUNT_DIGITS":
        target = "toes" if "toes" in q else "fingers"
        range_band = _count_range_band(numeric_values)
        density_band = _count_density_band(numeric_values)
        features = {
            "target": target,
            "numeric_values": numeric_values,
            "range_band": range_band,
            "density_band": density_band,
        }
        return SolverRoutePlan(
            solver=solver,
            primary_route="count_digits",
            subroute=f"{target}.{range_band}.{density_band}",
            route_id=f"{solver}:{target}:{range_band}:{density_band}",
            reason="question_template+option_range",
            features=features,
        )

    if solver == "HIDDEN_TEXT":
        charset = _token_charset(option_lines)
        length_band = _token_length_band(option_lines)
        sep_band = _separator_band(option_lines)
        features = {
            "charset": charset,
            "length_band": length_band,
            "separator_band": sep_band,
        }
        return SolverRoutePlan(
            solver=solver,
            primary_route="hidden_text",
            subroute=f"{charset}.{length_band}.{sep_band}",
            route_id=f"{solver}:{charset}:{length_band}:{sep_band}",
            reason="option_token_profile",
            features=features,
        )

    if solver == "COLOR_ARROW_AB":
        option_family = "yes_no" if "yes" in yn_map and "no" in yn_map else "mcq"
        return SolverRoutePlan(
            solver=solver,
            primary_route="color_arrow_ab",
            subroute=f"same_color.{option_family}",
            route_id=f"{solver}:same_color:{option_family}",
            reason="question_template",
            features={"option_family": option_family},
        )

    if solver == "GI_ODD_OBJECT":
        choice_count = len([line for line in option_lines if line.lower() != "not sure"])
        return SolverRoutePlan(
            solver=solver,
            primary_route="gi_odd_object",
            subroute=f"odd_one_out.choice_{max(choice_count, 0)}",
            route_id=f"{solver}:odd_one_out:choice_{max(choice_count, 0)}",
            reason="question_template+choice_count",
            features={"choice_count": choice_count},
        )

    if solver == "MOTION_STATIC_CHECK":
        return SolverRoutePlan(
            solver=solver,
            primary_route="motion_static_check",
            subroute="static_image.motion_claim",
            route_id=f"{solver}:static_image:motion_claim",
            reason="question_template",
            features={},
        )

    if solver == "IS_3D_FIGURE":
        template = "exist_real_world" if "exist in the real three-dimensional world" in q else "is_3d_figure"
        return SolverRoutePlan(
            solver=solver,
            primary_route="is_3d_figure",
            subroute=template,
            route_id=f"{solver}:{template}",
            reason="question_template",
            features={"template": template},
        )

    if solver == "BINARY_VISUAL_CHECK":
        family = _binary_template_family(question_text)
        option_family = "yes_no" if "yes" in yn_map and "no" in yn_map else "mcq"
        return SolverRoutePlan(
            solver=solver,
            primary_route="binary_visual_check",
            subroute=f"{family}.{option_family}",
            route_id=f"{solver}:{family}:{option_family}",
            reason="question_template",
            features={"template_family": family, "option_family": option_family},
        )

    if solver == "PEOPLE_VISIBILITY":
        if "sitting on the stairs" in q:
            family = "stairs_person"
        elif "any people" in q:
            family = "any_people"
        elif "a person visible" in q:
            family = "single_person_visible"
        else:
            family = "people_visible"
        return SolverRoutePlan(
            solver=solver,
            primary_route="people_visibility",
            subroute=family,
            route_id=f"{solver}:{family}",
            reason="question_template",
            features={"template_family": family},
        )

    if solver == "COLOR_SQUARE_COUNT":
        family = "circle_size_color" if "circles" in q else "square_colors"
        return SolverRoutePlan(
            solver=solver,
            primary_route="color_square_count",
            subroute=family,
            route_id=f"{solver}:{family}",
            reason="question_template",
            features={"template_family": family},
        )

    if solver == "HUMAN_FIGURE_COUNT":
        if "human figures" in q:
            family = "human_figures"
        elif "how many people are in the image" in q:
            family = "people_in_image"
        else:
            family = "people_count_generic"
        return SolverRoutePlan(
            solver=solver,
            primary_route="human_figure_count",
            subroute=family,
            route_id=f"{solver}:{family}",
            reason="question_template",
            features={"template_family": family},
        )

    if solver == "GENERIC_NUMERIC_COUNT":
        families = {
            "how many faces": "faces",
            "how many trees": "trees",
            "how many people are on this person's hand": "people_on_hand",
            "how many geese": "geese",
        }
        family = "generic_numeric_count"
        for needle, value in families.items():
            if needle in q:
                family = value
                break
        return SolverRoutePlan(
            solver=solver,
            primary_route="generic_numeric_count",
            subroute=family,
            route_id=f"{solver}:{family}",
            reason="question_template",
            features={"template_family": family},
        )

    return SolverRoutePlan(
        solver=solver,
        primary_route=solver.lower(),
        subroute="default",
        route_id=f"{solver}:default",
        reason="fallback",
        features={},
    )
