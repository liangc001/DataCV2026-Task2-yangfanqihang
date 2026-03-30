from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple

from .constants import *
from .image_annotation import create_labeled_grid_panel
from .image_utils import *
from .parsing import *


GI_OPTION_LETTERS = ("A", "B", "C")


def _gi_mapping_support(res: Dict[str, object]) -> Dict[str, object]:
    """Summarize per-mapping vote alignment for the chosen GI option.

    Args:
        res: Mapping-level GI solver result dictionary.

    Returns:
        A dictionary with vote counts and key agreement flags for the
        currently chosen option.
    """
    chosen = res.get("chosen_letter")
    votes: List[str] = []
    for key in ("global", "triplet", "focus", "bundle"):
        payload = res.get(key) if isinstance(res.get(key), dict) else {}
        letter = payload.get("letter")
        if letter in GI_OPTION_LETTERS:
            votes.append(str(letter))
    counts: Dict[str, int] = {}
    for letter in votes:
        counts[letter] = counts.get(letter, 0) + 1
    alt_support = max(
        (count for letter, count in counts.items() if letter != chosen),
        default=0,
    )
    return {
        "chosen": chosen,
        "vote_letters": votes,
        "chosen_support": int(counts.get(chosen, 0)),
        "alt_support": int(alt_support),
        "global_triplet_agree": (
            ((res.get("global") or {}).get("letter") in GI_OPTION_LETTERS)
            and ((res.get("global") or {}).get("letter") == (res.get("triplet") or {}).get("letter"))
            and ((res.get("global") or {}).get("letter") == chosen)
        ),
        "bundle_match": ((res.get("bundle") or {}).get("letter") == chosen),
        "focus_match": ((res.get("focus") or {}).get("letter") == chosen),
    }


def _gi_mapping_signal_strength(res: Dict[str, object]) -> float:
    """Estimate how trustworthy a mapping-level GI choice is.

    Args:
        res: Mapping-level GI solver result dictionary.

    Returns:
        A float score where larger values mean the chosen option is backed by
        more independent evidence.
    """
    chosen = res.get("chosen_letter")
    if chosen not in GI_OPTION_LETTERS or bool(res.get("invalid")):
        return 0.0

    support = _gi_mapping_support(res)
    bundle = res.get("bundle") if isinstance(res.get("bundle"), dict) else {}
    focus = res.get("focus") if isinstance(res.get("focus"), dict) else {}
    cv = res.get("cv_oddness") if isinstance(res.get("cv_oddness"), dict) else {}
    crop_focus = res.get("crop_focus_oddness") if isinstance(res.get("crop_focus_oddness"), dict) else {}
    crop_ctx = res.get("crop_ctx_oddness") if isinstance(res.get("crop_ctx_oddness"), dict) else {}

    chosen_conf = float(res.get("chosen_conf") or 0.0)
    bundle_conf = float(bundle.get("confidence", 0.0) or 0.0)
    focus_conf = float(focus.get("confidence", 0.0) or 0.0)
    cv_margin = float(cv.get("margin", 0.0) or 0.0)
    crop_focus_margin = float(crop_focus.get("margin", 0.0) or 0.0)
    crop_ctx_margin = float(crop_ctx.get("margin", 0.0) or 0.0)

    score = 0.0
    if chosen_conf >= 0.78:
        score += 1.0
    elif chosen_conf >= 0.68:
        score += 0.6

    if support["chosen_support"] >= 2 and support["alt_support"] == 0:
        score += 0.9
    elif support["chosen_support"] >= 2:
        score += 0.5

    if support["global_triplet_agree"]:
        score += 1.3
    if support["bundle_match"] and bundle_conf >= 0.70:
        score += 1.1
    elif support["bundle_match"] and bundle_conf >= 0.62:
        score += 0.6
    if support["focus_match"] and focus_conf >= 0.72:
        score += 0.5
    if cv.get("best_letter") == chosen and cv_margin >= 0.14:
        score += 0.8
    elif cv.get("best_letter") == chosen and cv_margin >= 0.10:
        score += 0.4
    if crop_focus.get("odd_letter") == chosen and crop_focus_margin >= 0.12:
        score += 0.5
    if crop_ctx.get("odd_letter") == chosen and crop_ctx_margin >= 0.10:
        score += 0.4
    return score


def _gi_mapping_has_medium_support(res: Dict[str, object]) -> bool:
    """Check whether a mapping has enough support for cross-mapping use.

    Args:
        res: Mapping-level GI solver result dictionary.

    Returns:
        True when the mapping has at least medium-strength evidence.
    """
    return _gi_mapping_signal_strength(res) >= 1.25


def _gi_mapping_has_strong_support(res: Dict[str, object]) -> bool:
    """Check whether a mapping has strong enough support to override generic.

    Args:
        res: Mapping-level GI solver result dictionary.

    Returns:
        True when the mapping has strong multi-signal evidence.
    """
    return _gi_mapping_signal_strength(res) >= 2.2


def _gi_mapping_has_structural_consensus(
    res: Dict[str, object],
    selected_letter: Optional[str],
) -> bool:
    """Check whether a mapping has structural consensus for one letter.

    Args:
        res: Mapping-level GI solver result dictionary.
        selected_letter: Candidate letter that must be supported.

    Returns:
        True when the selected letter is backed by bundle/global-triplet
        evidence with at least medium internal vote support.
    """
    if selected_letter not in GI_OPTION_LETTERS:
        return False
    if res.get("chosen_letter") != selected_letter or bool(res.get("invalid")):
        return False
    support = _gi_mapping_support(res)
    bundle = res.get("bundle") if isinstance(res.get("bundle"), dict) else {}
    bundle_conf = float(bundle.get("confidence", 0.0) or 0.0)
    return bool(
        int(support["chosen_support"]) >= 2
        and (
            bool(support["global_triplet_agree"])
            or (bool(support["bundle_match"]) and bundle_conf >= 0.70)
        )
    )


def _gi_has_strong_conflicting_local_signal(
    res: Dict[str, object],
    selected_letter: Optional[str],
) -> bool:
    """Detect strong local evidence that contradicts the selected letter."""
    if selected_letter not in GI_OPTION_LETTERS:
        return False
    cv = res.get("cv_oddness") if isinstance(res.get("cv_oddness"), dict) else {}
    crop_focus = res.get("crop_focus_oddness") if isinstance(res.get("crop_focus_oddness"), dict) else {}
    crop_ctx = res.get("crop_ctx_oddness") if isinstance(res.get("crop_ctx_oddness"), dict) else {}
    return bool(
        (
            cv.get("best_letter") in GI_OPTION_LETTERS
            and cv.get("best_letter") != selected_letter
            and float(cv.get("margin", 0.0) or 0.0) >= 0.18
        )
        or (
            crop_focus.get("odd_letter") in GI_OPTION_LETTERS
            and crop_focus.get("odd_letter") != selected_letter
            and float(crop_focus.get("margin", 0.0) or 0.0) >= 0.18
        )
        or (
            crop_ctx.get("odd_letter") in GI_OPTION_LETTERS
            and crop_ctx.get("odd_letter") != selected_letter
            and float(crop_ctx.get("margin", 0.0) or 0.0) >= 0.18
        )
    )


def _gi_selected_path_is_safe(
    selected_path: str,
    selected_letter: Optional[str],
    res_xy: Dict[str, object],
    res_yx: Dict[str, object],
    final_judge_conf: float,
) -> bool:
    """Validate whether a GI specialized decision is safe to expose.

    Args:
        selected_path: Final routing path chosen by the GI solver.
        selected_letter: Final candidate letter selected by the GI solver.
        res_xy: Mapping result for XY interpretation.
        res_yx: Mapping result for YX interpretation.
        final_judge_conf: Confidence returned by the final cross-mapping judge.

    Returns:
        True when the selected path is backed by enough evidence to override
        the generic solver.
    """
    if selected_letter not in GI_OPTION_LETTERS:
        return False

    xy_crop_ctx = res_xy.get("crop_ctx_oddness") if isinstance(res_xy.get("crop_ctx_oddness"), dict) else {}
    yx_crop_focus = res_yx.get("crop_focus_oddness") if isinstance(res_yx.get("crop_focus_oddness"), dict) else {}
    if (
        selected_letter == "B"
        and selected_path in ("yx_cv_margin", "agree_xy_yx")
        and float(xy_crop_ctx.get("margin", 0.0) or 0.0) >= 0.80
        and float(yx_crop_focus.get("margin", 0.0) or 0.0) < 0.01
    ):
        return False

    xy_support = _gi_mapping_support(res_xy)
    yx_support = _gi_mapping_support(res_yx)
    xy_medium = _gi_mapping_has_medium_support(res_xy)
    yx_medium = _gi_mapping_has_medium_support(res_yx)
    xy_strong = _gi_mapping_has_strong_support(res_xy)
    yx_strong = _gi_mapping_has_strong_support(res_yx)
    xy_structural = _gi_mapping_has_structural_consensus(res_xy, selected_letter)
    yx_structural = _gi_mapping_has_structural_consensus(res_yx, selected_letter)
    xy_conflict = _gi_has_strong_conflicting_local_signal(res_xy, selected_letter)
    yx_conflict = _gi_has_strong_conflicting_local_signal(res_yx, selected_letter)
    xy_cv = res_xy.get("cv_oddness") if isinstance(res_xy.get("cv_oddness"), dict) else {}
    yx_cv = res_yx.get("cv_oddness") if isinstance(res_yx.get("cv_oddness"), dict) else {}
    xy_cv_margin = float(xy_cv.get("margin", 0.0) or 0.0)
    yx_cv_margin = float(yx_cv.get("margin", 0.0) or 0.0)
    xy_selected_cv_margin = xy_cv_margin if xy_cv.get("best_letter") == selected_letter else 0.0
    yx_selected_cv_margin = yx_cv_margin if yx_cv.get("best_letter") == selected_letter else 0.0
    xy_letter = res_xy.get("chosen_letter")
    yx_letter = res_yx.get("chosen_letter")
    xy_yx_conflict = bool(
        xy_letter in GI_OPTION_LETTERS
        and yx_letter in GI_OPTION_LETTERS
        and xy_letter != yx_letter
    )
    xy_selected_supported = bool(
        xy_letter == selected_letter
        and (xy_medium or xy_structural or xy_selected_cv_margin >= 0.14)
    )
    yx_selected_supported = bool(
        yx_letter == selected_letter
        and (yx_medium or yx_structural or yx_selected_cv_margin >= 0.14)
    )
    selected_support_count = int(xy_selected_supported) + int(yx_selected_supported)
    selected_margin_peak = max(xy_selected_cv_margin, yx_selected_cv_margin)

    if selected_path in ("agree_xy_yx", "agree_prefer_invalid_mapping"):
        if res_xy.get("chosen_letter") != selected_letter or res_yx.get("chosen_letter") != selected_letter:
            return False
        if (xy_conflict or yx_conflict) and not (xy_structural or yx_structural):
            return False
        if not (
            xy_strong
            or yx_strong
            or max(int(xy_support["chosen_support"]), int(yx_support["chosen_support"])) >= 3
            or selected_margin_peak >= 0.10
        ):
            return False
        if (xy_strong and yx_medium and xy_structural) or (yx_strong and xy_medium and yx_structural):
            return True
        return (
            xy_medium
            and yx_medium
            and (
                bool(xy_structural)
                or bool(yx_structural)
            )
        )

    if selected_path == "xy_only":
        support = _gi_mapping_support(res_xy)
        return bool(
            res_xy.get("chosen_letter") == selected_letter
            and _gi_mapping_has_strong_support(res_xy)
            and not xy_conflict
            and int(support["chosen_support"]) > int(support["alt_support"])
        )

    if selected_path == "yx_only":
        support = _gi_mapping_support(res_yx)
        return bool(
            res_yx.get("chosen_letter") == selected_letter
            and _gi_mapping_has_strong_support(res_yx)
            and not yx_conflict
            and int(support["chosen_support"]) > int(support["alt_support"])
        )

    if selected_path == "cv_agree":
        return (
            xy_cv.get("best_letter") == selected_letter
            and yx_cv.get("best_letter") == selected_letter
            and max(xy_cv_margin, yx_cv_margin) >= 0.14
            and min(xy_cv_margin, yx_cv_margin) >= 0.08
            and (xy_medium or yx_medium)
        )

    if selected_path in ("xy_cv_margin", "yx_cv_margin"):
        primary = res_xy if selected_path == "xy_cv_margin" else res_yx
        alternate = res_yx if selected_path == "xy_cv_margin" else res_xy
        primary_cv = xy_cv if selected_path == "xy_cv_margin" else yx_cv
        alternate_cv = yx_cv if selected_path == "xy_cv_margin" else xy_cv
        primary_margin = float(primary_cv.get("margin", 0.0) or 0.0)
        alternate_margin = float(alternate_cv.get("margin", 0.0) or 0.0)
        primary_medium = xy_medium if selected_path == "xy_cv_margin" else yx_medium
        primary_strong = xy_strong if selected_path == "xy_cv_margin" else yx_strong
        primary_structural = xy_structural if selected_path == "xy_cv_margin" else yx_structural
        primary_conflict = xy_conflict if selected_path == "xy_cv_margin" else yx_conflict
        alternate_medium = yx_medium if selected_path == "xy_cv_margin" else xy_medium
        alternate_letter = alternate.get("chosen_letter")
        alternate_structural = _gi_mapping_has_structural_consensus(alternate, alternate_letter)
        alternate_self_margin = (
            alternate_margin
            if alternate_cv.get("best_letter") == alternate_letter
            else 0.0
        )
        if primary.get("chosen_letter") != selected_letter or primary_cv.get("best_letter") != selected_letter:
            return False
        if primary_margin < 0.12:
            return False
        if selected_path == "xy_cv_margin" and xy_conflict and yx_medium:
            return False
        if selected_path == "yx_cv_margin" and yx_conflict and xy_medium:
            return False
        if primary_conflict and alternate_medium:
            return False
        if not (primary_medium or primary_strong or primary_structural or primary_margin >= 0.18):
            return False
        if (
            xy_yx_conflict
            and alternate_letter in GI_OPTION_LETTERS
            and alternate_letter != selected_letter
            and (
                alternate_medium
                or alternate_structural
                or alternate_self_margin >= 0.10
            )
            and not (
                primary_strong
                or (primary_structural and primary_margin >= 0.16)
                or primary_margin >= max(0.18, alternate_self_margin + 0.06)
            )
        ):
            return False
        return True

    if selected_path == "final_judge":
        xy_bundle = res_xy.get("bundle") if isinstance(res_xy.get("bundle"), dict) else {}
        yx_bundle = res_yx.get("bundle") if isinstance(res_yx.get("bundle"), dict) else {}
        xy_bundle_letter = xy_bundle.get("letter")
        yx_bundle_letter = yx_bundle.get("letter")
        xy_bundle_conf = float(xy_bundle.get("confidence", 0.0) or 0.0)
        yx_bundle_conf = float(yx_bundle.get("confidence", 0.0) or 0.0)
        xy_chosen_conf = float(res_xy.get("chosen_conf") or 0.0)
        yx_chosen_conf = float(res_yx.get("chosen_conf") or 0.0)
        bundle_match = (
            (selected_letter == xy_bundle_letter and xy_bundle_conf >= 0.66)
            or (selected_letter == yx_bundle_letter and yx_bundle_conf >= 0.66)
        )
        mapping_match = (
            (selected_letter == res_xy.get("chosen_letter") and xy_chosen_conf >= 0.74)
            or (selected_letter == res_yx.get("chosen_letter") and yx_chosen_conf >= 0.74)
        )
        judge_conf = float(final_judge_conf or 0.0)
        if (
            xy_yx_conflict
            and selected_support_count == 0
            and selected_margin_peak < 0.12
            and not bundle_match
        ):
            return False
        if judge_conf >= 0.75:
            return bool(
                bundle_match
                or selected_support_count > 0
                or (
                    mapping_match
                    and (
                        xy_medium
                        or yx_medium
                        or xy_structural
                        or yx_structural
                        or selected_margin_peak >= 0.12
                    )
                )
            )
        if judge_conf >= 0.68:
            return bool(
                (bundle_match or mapping_match or selected_support_count > 0)
                and (
                    selected_support_count > 0
                    or xy_structural
                    or yx_structural
                    or xy_strong
                    or yx_strong
                    or selected_margin_peak >= 0.12
                )
            )
        if (
            judge_conf >= 0.60
            and (bundle_match or xy_structural or yx_structural)
            and (xy_strong or yx_strong or xy_structural or yx_structural)
        ):
            return True
        return False

    return False


def _gi_should_defer_cv_margin_to_final_judge(
    primary: Dict[str, object],
    alternate: Dict[str, object],
) -> bool:
    """Check whether a weak CV-margin shortcut should ask for a final judge.

    Args:
        primary: Mapping currently favored by the CV-margin shortcut.
        alternate: Competing mapping that has stronger structural support.

    Returns:
        True when the primary shortcut looks overconfident while the alternate
        mapping has enough structural evidence to justify a direct compare-panel
        re-judge instead of trusting the CV shortcut.
    """
    primary_support = _gi_mapping_support(primary)
    alternate_support = _gi_mapping_support(alternate)
    primary_signal = _gi_mapping_signal_strength(primary)
    alternate_signal = _gi_mapping_signal_strength(alternate)
    primary_cv = primary.get("cv_oddness") if isinstance(primary.get("cv_oddness"), dict) else {}
    alternate_cv = alternate.get("cv_oddness") if isinstance(alternate.get("cv_oddness"), dict) else {}
    alternate_bundle = alternate.get("bundle") if isinstance(alternate.get("bundle"), dict) else {}
    primary_margin = float(primary_cv.get("margin", 0.0) or 0.0)
    alternate_margin = float(alternate_cv.get("margin", 0.0) or 0.0)
    alternate_bundle_conf = float(alternate_bundle.get("confidence", 0.0) or 0.0)
    return bool(
        primary.get("chosen_letter") in GI_OPTION_LETTERS
        and alternate.get("chosen_letter") in GI_OPTION_LETTERS
        and primary.get("chosen_letter") != alternate.get("chosen_letter")
        and primary_cv.get("best_letter") == primary.get("chosen_letter")
        and (
            (
                primary_margin >= 0.18
                and int(primary_support["chosen_support"]) <= 1
                and not bool(primary_support["global_triplet_agree"])
                and int(alternate_support["chosen_support"]) >= 3
                and bool(alternate_support["global_triplet_agree"])
                and alternate_margin < 0.10
                and alternate_signal >= max(3.0, primary_signal - 0.15)
            )
            or (
                primary_margin >= 0.15
                and int(primary_support["chosen_support"]) <= 1
                and not bool(primary_support["global_triplet_agree"])
                and int(alternate_support["chosen_support"]) >= 2
                and (
                    bool(alternate_support["global_triplet_agree"])
                    or (
                        bool(alternate_support["bundle_match"])
                        and alternate_bundle_conf >= 0.74
                    )
                )
                and alternate_margin < 0.12
                and alternate_signal >= max(2.6, primary_signal + 0.8)
            )
        )
    )


class FrameworkGISolverMixin:
    """GI odd-object specialized solver."""

    def _solve_gi_odd_object_question(
        self, image_path: str, question_text: str, option_text: str
        ) -> Optional[int]:
        q = self._normalized_question(question_text)
        if "find the object that is different from the others" not in q:
            return None

        coord_options = parse_coordinate_options(option_text)
        if not coord_options:
            return None

        if Image is None:
            return None

        opt_max_x = max((xy[0] for coords in coord_options.values() for xy in coords), default=1)
        opt_max_y = max((xy[1] for coords in coord_options.values() for xy in coords), default=1)

        # Step 0: ask VLM to estimate the full grid size from the image.
        est_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Estimate the full grid size of the puzzle.\n"
            "grid_cols = number of cells across (left-to-right).\n"
            "grid_rows = number of cells down (top-to-bottom).\n"
            "Return strict JSON only: {\"grid_cols\":<int>,\"grid_rows\":<int>,\"confidence\":<0-1>}"
        )
        obj_dim, _ = self._chat_json(
            image_path=image_path,
            prompt=est_prompt,
            system_prompt="You are a careful grid-size estimator. Output JSON only.",
            max_tokens=120,
            temperature=0.0,
            tag="gi_estimate_grid",
        )
        est_cols = extract_first_int(obj_dim.get("grid_cols")) or extract_first_int(obj_dim.get("cols"))
        est_rows = extract_first_int(obj_dim.get("grid_rows")) or extract_first_int(obj_dim.get("rows"))
        est_conf = parse_float_value(obj_dim.get("confidence"))
        if est_conf is None:
            est_conf = 0.0

        base_dims = None
        if est_cols is not None and est_rows is not None:
            if 2 <= int(est_cols) <= 20 and 2 <= int(est_rows) <= 20 and float(est_conf) >= 0.55:
                base_dims = (int(est_cols), int(est_rows))

        def mapping_dims(swap_xy: bool) -> Tuple[int, int]:
            if base_dims is not None and float(est_conf or 0.0) >= 0.75:
                return int(base_dims[0]), int(base_dims[1])
            base_cols = int(base_dims[0]) if base_dims is not None else 0
            base_rows = int(base_dims[1]) if base_dims is not None else 0
            if swap_xy:
                cols = max(base_cols, int(max(1, int(opt_max_y))))
                rows = max(base_rows, int(max(1, int(opt_max_x))))
            else:
                cols = max(base_cols, int(max(1, int(opt_max_x))))
                rows = max(base_rows, int(max(1, int(opt_max_y))))
            return cols, rows

        def build_mapping(mapping_tag: str, swap_xy: bool) -> Dict:
            cols, rows = mapping_dims(swap_xy=swap_xy)

            # Build global marked image (whole grid + grid overlay + candidate boxes)
            grid_path = self._temp_image_path(image_path, f"gi_grid_{mapping_tag}")
            apply_grid_overlay_rect(image_path, grid_path, cols=cols, rows=rows)

            labeled_cells: List[Dict] = []
            crop_paths: List[str] = []
            crop_labels: List[str] = []
            focus_paths: List[str] = []
            crop_path_by_letter: Dict[str, str] = {}
            focus_path_by_letter: Dict[str, str] = {}
            letter_positions: Dict[str, Tuple[int, int]] = {}
            valid_letters: List[str] = []
            invalid_letters: List[str] = []

            for letter in ("A", "B", "C"):
                coords = coord_options.get(letter, [])
                if not coords:
                    invalid_letters.append(letter)
                    continue
                a, b = coords[0]
                col, row = (b, a) if swap_xy else (a, b)
                if col < 1 or row < 1 or col > cols or row > rows:
                    invalid_letters.append(letter)
                    continue

                x0 = (col - 1.0) / float(cols)
                y0 = (row - 1.0) / float(rows)
                x1 = col / float(cols)
                y1 = row / float(rows)
                labeled_cells.append(
                    {
                        "x0": max(0.0, min(1.0, x0)),
                        "y0": max(0.0, min(1.0, y0)),
                        "x1": max(0.0, min(1.0, x1)),
                        "y1": max(0.0, min(1.0, y1)),
                        "label": letter,
                        "color": (255, 90, 90) if letter == "A" else ((90, 200, 120) if letter == "B" else (90, 160, 255)),
                    }
                )

                crop_path = self._temp_image_path(image_path, f"gi_crop_{mapping_tag}_{letter}")
                create_cell_context_crop(
                    image_path,
                    x_idx=int(col),
                    y_idx=int(row),
                    grid_cols=int(cols),
                    grid_rows=int(rows),
                    output_path=crop_path,
                    pad_cells=2,
                )
                crop_paths.append(crop_path)
                crop_labels.append(letter)
                crop_path_by_letter[letter] = crop_path
                letter_positions[letter] = (int(col), int(row))
                valid_letters.append(letter)

                focus_path = self._temp_image_path(image_path, f"gi_focus_{mapping_tag}_{letter}")
                create_cell_focus_crop(
                    image_path,
                    x_idx=int(col),
                    y_idx=int(row),
                    grid_cols=int(cols),
                    grid_rows=int(rows),
                    output_path=focus_path,
                    pad_frac=0.08,
                )
                focus_paths.append(focus_path)
                focus_path_by_letter[letter] = focus_path

            invalid = len(valid_letters) < 2

            marked_path = None
            triplet_path = None
            focus_triplet_path = None
            bundle_path = None
            if not invalid and labeled_cells:
                marked_path = self._temp_image_path(image_path, f"gi_marked_{mapping_tag}")
                draw_labeled_cells(grid_path, labeled_cells, marked_path)

            if not invalid and len(crop_paths) == 3:
                triplet_path = self._temp_image_path(image_path, f"gi_triplet_{mapping_tag}")
                create_labeled_triplet_panel(crop_paths, crop_labels, triplet_path)
            if not invalid and len(focus_paths) == 3:
                focus_triplet_path = self._temp_image_path(image_path, f"gi_focus_triplet_{mapping_tag}")
                create_labeled_triplet_panel(focus_paths, crop_labels, focus_triplet_path)

            bundle_letter = None
            bundle_conf = 0.0
            if not invalid:
                bundle_images: List[str] = []
                bundle_labels: List[str] = []
                if marked_path is not None:
                    bundle_images.append(marked_path)
                    bundle_labels.append("Whole Grid")
                if triplet_path is not None:
                    bundle_images.append(triplet_path)
                    bundle_labels.append("Local Context")
                if focus_triplet_path is not None:
                    bundle_images.append(focus_triplet_path)
                    bundle_labels.append("Cell Only")
                if len(bundle_images) >= 2:
                    bundle_path = self._temp_image_path(image_path, f"gi_bundle_{mapping_tag}")
                    panel_ok = create_labeled_grid_panel(
                        bundle_images,
                        bundle_labels,
                        bundle_path,
                        cols=(2 if len(bundle_images) >= 3 else 1),
                        target_cell_w=280,
                        target_cell_h=220,
                    )
                    if panel_ok:
                        valid_token_str = ", ".join(crop_labels)
                        bundle_prompt = (
                            f"{question_text.strip()}\n{option_text.strip()}\n\n"
                            f"All sub-panels use the SAME {mapping_tag.upper()} mapping for candidates {valid_token_str}.\n"
                            "Use the whole-grid, local-context, and isolated-cell views together.\n"
                            "Pick the single candidate whose object is different from the other two.\n"
                            "Return strict JSON only: {\"final_option\":\"A|B|C|D\",\"confidence\":<0-1>}"
                        )
                        objb, rawb = self._chat_json(
                            image_path=bundle_path,
                            prompt=bundle_prompt,
                            system_prompt="You are a strict GI bundle judge. Output JSON only.",
                            max_tokens=160,
                            temperature=0.0,
                            tag=f"gi_bundle_{mapping_tag}",
                        )
                        bundle_letter = self._extract_option_from_obj_or_text(objb, rawb)
                        bundle_conf = parse_float_value(objb.get("confidence"))
                        if bundle_conf is None:
                            bundle_conf = 0.5
                        bundle_conf = max(0.0, min(1.0, float(bundle_conf)))

            global_letter = None
            global_conf = None
            triplet_letter = None
            triplet_conf = None
            focus_letter = None
            focus_conf = None
            anomaly_scores: Dict[str, float] = {}

            if marked_path is not None:
                valid_token_str = ", ".join(valid_letters)
                invalid_note = ""
                if invalid_letters:
                    invalid_note = (
                        f"\nIgnore invalid coordinates outside the visible grid: {', '.join(invalid_letters)}."
                    )
                global_prompt = (
                    f"{question_text.strip()}\n{option_text.strip()}\n\n"
                    "The candidate cells are boxed and labeled A, B, C.\n"
                    f"Inspect the whole grid and decide which boxed valid option differs from the others: {valid_token_str}.\n"
                    f"{invalid_note}\n"
                    "Return strict JSON only: {\"final_option\":\"A|B|C|D\",\"confidence\":<0-1>}"
                )
                objg, rawg = self._chat_json(
                    image_path=marked_path,
                    prompt=global_prompt,
                    system_prompt="You are a strict odd-object judge. Output JSON only.",
                    max_tokens=150,
                    temperature=0.0,
                    tag=f"gi_choose_global_{mapping_tag}",
                )
                global_letter = self._extract_option_from_obj_or_text(objg, rawg)
                global_conf = parse_float_value(objg.get("confidence"))
                if global_conf is None:
                    global_conf = 0.5
                global_conf = max(0.0, min(1.0, float(global_conf)))

            if triplet_path is not None:
                valid_token_str = ", ".join(crop_labels)
                invalid_note = ""
                if invalid_letters:
                    invalid_note = (
                        f"\nIgnore invalid coordinates outside the visible grid: {', '.join(invalid_letters)}."
                    )
                triplet_prompt = (
                    f"{question_text.strip()}\n{option_text.strip()}\n\n"
                    f"This panel shows enlarged neighborhoods around each valid candidate cell ({valid_token_str}).\n"
                    "Compare each center boxed cell to the surrounding normal cells and pick the odd one.\n"
                    f"{invalid_note}\n"
                    "Return strict JSON only: {\"final_option\":\"A|B|C|D\",\"confidence\":<0-1>}"
                )
                objt, rawt = self._chat_json(
                    image_path=triplet_path,
                    prompt=triplet_prompt,
                    system_prompt="You are a strict crop-comparison judge. Output JSON only.",
                    max_tokens=150,
                    temperature=0.0,
                    tag=f"gi_choose_triplet_{mapping_tag}",
                )
                triplet_letter = self._extract_option_from_obj_or_text(objt, rawt)
                triplet_conf = parse_float_value(objt.get("confidence"))
                if triplet_conf is None:
                    triplet_conf = 0.5
                triplet_conf = max(0.0, min(1.0, float(triplet_conf)))

            if focus_triplet_path is not None:
                valid_token_str = ", ".join(crop_labels)
                focus_prompt = (
                    f"{question_text.strip()}\n{option_text.strip()}\n\n"
                    f"This panel shows only the valid candidate cells enlarged ({valid_token_str}).\n"
                    "Ignore differences caused only by position; compare the symbol/object in each cell itself.\n"
                    "Pick the single candidate whose object is different from the other two.\n"
                    "Return strict JSON only: {\"final_option\":\"A|B|C|D\",\"confidence\":<0-1>}"
                )
                objfoc, rawfoc = self._chat_json(
                    image_path=focus_triplet_path,
                    prompt=focus_prompt,
                    system_prompt="You are a strict isolated-cell oddity judge. Output JSON only.",
                    max_tokens=150,
                    temperature=0.0,
                    tag=f"gi_choose_focus_{mapping_tag}",
                )
                focus_letter = self._extract_option_from_obj_or_text(objfoc, rawfoc)
                focus_conf = parse_float_value(objfoc.get("confidence"))
                if focus_conf is None:
                    focus_conf = 0.5
                focus_conf = max(0.0, min(1.0, float(focus_conf)))

            if len(crop_paths) >= 2:
                for letter, crop_path in zip(crop_labels, crop_paths):
                    anomaly_prompt = (
                        "This crop shows the candidate center cell together with nearby cells.\n"
                        "Rate how different the center cell is from the surrounding cells.\n"
                        "Return strict JSON only: "
                        "{\"anomaly_score\": <0-1>, \"matches_neighbors\": <true/false>, \"confidence\": <0-1>}"
                    )
                    obja, rawa = self._chat_json(
                        image_path=crop_path,
                        prompt=anomaly_prompt,
                        system_prompt="You are a strict center-vs-neighbors anomaly scorer. Output JSON only.",
                        max_tokens=120,
                        temperature=0.0,
                        tag=f"gi_anomaly_{mapping_tag}_{letter}",
                    )
                    anomaly = parse_float_value(obja.get("anomaly_score"))
                    confidence = parse_float_value(obja.get("confidence"))
                    if confidence is None:
                        confidence = 0.5
                    confidence = max(0.0, min(1.0, float(confidence)))
                    matches = parse_bool_value(obja.get("matches_neighbors"))
                    raw_lower = rawa.lower()
                    if matches is None:
                        if "true" in raw_lower or "match" in raw_lower:
                            matches = True
                        elif "false" in raw_lower or "different" in raw_lower or "odd" in raw_lower:
                            matches = False
                    if anomaly is None:
                        anomaly = 0.75 if matches is False else 0.25
                    anomaly = max(0.0, min(1.0, float(anomaly)))
                    if matches is True:
                        anomaly *= 0.55
                    anomaly_scores[letter] = max(anomaly_scores.get(letter, 0.0), anomaly * confidence)

            pair_same_scores: Dict[str, float] = {"AB": 0.0, "AC": 0.0, "BC": 0.0}
            pair_considered = 0
            if len(focus_paths) == 3:
                pair_defs = (
                    ("AB", "A", focus_paths[0], "B", focus_paths[1]),
                    ("AC", "A", focus_paths[0], "C", focus_paths[2]),
                    ("BC", "B", focus_paths[1], "C", focus_paths[2]),
                )
                for pair_name, left_letter, left_path, right_letter, right_path in pair_defs:
                    pair_panel = self._temp_image_path(image_path, f"gi_pair_{mapping_tag}_{pair_name}")
                    create_side_by_side_panel(
                        left_path,
                        right_path,
                        pair_panel,
                        left_label=left_letter,
                        right_label=right_letter,
                    )
                    pair_prompt = (
                        "Compare the two enlarged candidate cells.\n"
                        "Return strict JSON only: "
                        "{\"same_object\": <true/false>, \"similarity\": <0-1>, \"confidence\": <0-1>}"
                    )
                    objp, rawp = self._chat_json(
                        image_path=pair_panel,
                        prompt=pair_prompt,
                        system_prompt="You are a strict pairwise cell-similarity judge. Output JSON only.",
                        max_tokens=120,
                        temperature=0.0,
                        tag=f"gi_pair_{mapping_tag}_{pair_name}",
                    )
                    similarity = parse_float_value(objp.get("similarity"))
                    confidence = parse_float_value(objp.get("confidence"))
                    if confidence is None:
                        confidence = 0.5
                    confidence = max(0.0, min(1.0, float(confidence)))
                    same_flag = parse_bool_value(objp.get("same_object"))
                    raw_lower = rawp.lower()
                    if same_flag is None:
                        if "true" in raw_lower or "same" in raw_lower:
                            same_flag = True
                        elif "false" in raw_lower or "different" in raw_lower:
                            same_flag = False
                    if similarity is None:
                        similarity = 0.72 if same_flag else 0.28
                    similarity = max(0.0, min(1.0, float(similarity)))
                    if same_flag is False:
                        similarity *= 0.45
                    pair_same_scores[pair_name] = max(pair_same_scores[pair_name], similarity * confidence)
                    pair_considered += 1

            pairwise_letter = None
            pairwise_conf = 0.0
            if pair_considered >= 2:
                ordered_pairs = sorted(pair_same_scores.items(), key=lambda kv: (-kv[1], kv[0]))
                best_pair, best_pair_score = ordered_pairs[0]
                second_pair_score = ordered_pairs[1][1] if len(ordered_pairs) > 1 else 0.0
                if best_pair_score >= max(0.25, second_pair_score + 0.08):
                    pairwise_letter = {"AB": "C", "AC": "B", "BC": "A"}[best_pair]
                    pairwise_conf = float(best_pair_score - second_pair_score + 0.45)

            anomaly_letter = None
            anomaly_conf = 0.0
            if len(anomaly_scores) >= 2:
                ordered_anomaly = sorted(anomaly_scores.items(), key=lambda kv: (-kv[1], kv[0]))
                anomaly_letter, anomaly_best = ordered_anomaly[0]
                anomaly_second = ordered_anomaly[1][1] if len(ordered_anomaly) > 1 else 0.0
                if anomaly_best < max(0.24, anomaly_second + 0.05):
                    anomaly_letter = None
                else:
                    anomaly_conf = float(anomaly_best - anomaly_second + 0.45)

            cv_oddness = compute_gi_option_oddness_scores(
                image_path,
                cols,
                rows,
                coord_options,
                swap_xy=swap_xy,
            )
            cv_letter = cv_oddness.get("best_letter") if isinstance(cv_oddness, dict) else None
            cv_margin = float(cv_oddness.get("margin", 0.0) or 0.0) if isinstance(cv_oddness, dict) else 0.0
            cv_margin_raw = (
                float(cv_oddness.get("margin_raw", 0.0) or 0.0) if isinstance(cv_oddness, dict) else 0.0
            )
            crop_focus_oddness = compute_gi_crop_pair_similarity(focus_path_by_letter)
            crop_ctx_oddness = compute_gi_crop_pair_similarity(crop_path_by_letter)
            crop_focus_letter = (
                crop_focus_oddness.get("odd_letter")
                if isinstance(crop_focus_oddness, dict)
                else None
            )
            crop_focus_margin = (
                float(crop_focus_oddness.get("margin", 0.0) or 0.0)
                if isinstance(crop_focus_oddness, dict)
                else 0.0
            )
            crop_ctx_letter = (
                crop_ctx_oddness.get("odd_letter")
                if isinstance(crop_ctx_oddness, dict)
                else None
            )
            crop_ctx_margin = (
                float(crop_ctx_oddness.get("margin", 0.0) or 0.0)
                if isinstance(crop_ctx_oddness, dict)
                else 0.0
            )

            # Consolidate within mapping.
            chosen = None
            chosen_conf = 0.0
            if (
                global_letter in ("A", "B", "C")
                and triplet_letter in ("A", "B", "C")
                and global_letter == triplet_letter
            ):
                chosen = global_letter
                chosen_conf = (float(global_conf or 0.0) + float(triplet_conf or 0.0)) / 2.0
            else:
                # Prefer the one with higher confidence, but treat low-confidence as unusable.
                g_ok = global_letter in ("A", "B", "C") and float(global_conf or 0.0) >= 0.35
                t_ok = triplet_letter in ("A", "B", "C") and float(triplet_conf or 0.0) >= 0.35
                if g_ok and (not t_ok or float(global_conf or 0.0) >= float(triplet_conf or 0.0)):
                    chosen = global_letter
                    chosen_conf = float(global_conf or 0.0)
                elif t_ok:
                    chosen = triplet_letter
                    chosen_conf = float(triplet_conf or 0.0)

            if focus_letter in ("A", "B", "C"):
                if chosen is None:
                    chosen = focus_letter
                    chosen_conf = max(chosen_conf, float(focus_conf or 0.0))
                elif chosen == focus_letter:
                    chosen_conf = max(
                        float(chosen_conf or 0.0),
                        min(0.97, 0.55 + 0.5 * float(focus_conf or 0.0)),
                    )
                elif float(chosen_conf or 0.0) < 0.68 and float(focus_conf or 0.0) >= 0.70:
                    chosen = focus_letter
                    chosen_conf = float(focus_conf or 0.0)

            if pairwise_letter in ("A", "B", "C"):
                if chosen is None:
                    chosen = pairwise_letter
                    chosen_conf = max(chosen_conf, pairwise_conf)
                elif chosen == pairwise_letter:
                    chosen_conf = max(chosen_conf, min(0.96, pairwise_conf))
                elif float(chosen_conf or 0.0) < 0.62 and pairwise_conf >= 0.55:
                    chosen = pairwise_letter
                    chosen_conf = pairwise_conf

            global_letter_local = (global_letter if global_letter in ("A", "B", "C") else None)
            bundle_letter_local = (bundle_letter if bundle_letter in ("A", "B", "C") else None)
            if (
                global_letter_local is not None
                and bundle_letter_local is not None
                and global_letter_local == bundle_letter_local
                and chosen != global_letter_local
                and float(global_conf or 0.0) >= 0.70
                and float(bundle_conf or 0.0) >= 0.70
                and float(chosen_conf or 0.0) <= 0.78
                and float(crop_ctx_margin or 0.0) < 0.12
                and float(cv_margin or 0.0) < 0.12
            ):
                chosen = global_letter_local
                chosen_conf = max(
                    float(chosen_conf or 0.0),
                    min(0.95, 0.5 + max(float(global_conf or 0.0), float(bundle_conf or 0.0))),
                )

            same_axis_triplet = False
            if len(letter_positions) == 3:
                xs = {pos[0] for pos in letter_positions.values()}
                ys = {pos[1] for pos in letter_positions.values()}
                same_axis_triplet = len(xs) == 1 or len(ys) == 1

            if (
                same_axis_triplet
                and pairwise_letter in ("A", "B", "C")
                and focus_letter in ("A", "B", "C")
                and crop_focus_letter in ("A", "B", "C")
                and pairwise_letter == focus_letter == crop_focus_letter
                and pairwise_conf >= 0.55
                and crop_focus_margin >= 0.10
            ):
                chosen = pairwise_letter
                chosen_conf = max(
                    float(chosen_conf or 0.0),
                    min(0.97, 0.56 + max(float(pairwise_conf or 0.0), float(crop_focus_margin or 0.0))),
                )

            if anomaly_letter in ("A", "B", "C"):
                if chosen is None:
                    chosen = anomaly_letter
                    chosen_conf = max(chosen_conf, anomaly_conf)
                elif chosen == anomaly_letter:
                    chosen_conf = max(chosen_conf, min(0.97, anomaly_conf))
                elif float(chosen_conf or 0.0) < 0.60 and anomaly_conf >= 0.55:
                    chosen = anomaly_letter
                    chosen_conf = anomaly_conf

            if crop_focus_letter in ("A", "B", "C") and crop_focus_margin >= 0.10:
                if chosen is None:
                    chosen = crop_focus_letter
                    chosen_conf = max(chosen_conf, min(0.92, 0.48 + crop_focus_margin))
                elif chosen == crop_focus_letter:
                    chosen_conf = max(chosen_conf, min(0.96, 0.56 + crop_focus_margin))
                elif float(chosen_conf or 0.0) < 0.60 and crop_focus_margin >= 0.14:
                    chosen = crop_focus_letter
                    chosen_conf = min(0.92, 0.48 + crop_focus_margin)

            if (
                crop_ctx_letter in ("A", "B", "C")
                and crop_ctx_letter == crop_focus_letter
                and crop_ctx_margin >= 0.08
            ):
                if chosen is None or chosen == crop_ctx_letter:
                    chosen = crop_ctx_letter
                    chosen_conf = max(chosen_conf, min(0.95, 0.52 + max(crop_ctx_margin, crop_focus_margin)))
                elif float(chosen_conf or 0.0) < 0.58:
                    chosen = crop_ctx_letter
                    chosen_conf = min(0.90, 0.50 + max(crop_ctx_margin, crop_focus_margin))

            axis_local_scores: Dict[str, float] = {"A": 0.0, "B": 0.0, "C": 0.0}
            if same_axis_triplet:
                if focus_letter in ("A", "B", "C"):
                    axis_local_scores[str(focus_letter)] += 0.46 + 0.34 * float(focus_conf or 0.0)
                if pairwise_letter in ("A", "B", "C"):
                    axis_local_scores[str(pairwise_letter)] += 0.48 + 0.34 * float(pairwise_conf or 0.0)
                if crop_focus_letter in ("A", "B", "C") and crop_focus_margin >= 0.06:
                    axis_local_scores[str(crop_focus_letter)] += 0.40 + min(0.30, float(crop_focus_margin) * 1.6)
                if crop_ctx_letter in ("A", "B", "C") and crop_ctx_margin >= 0.06:
                    axis_local_scores[str(crop_ctx_letter)] += 0.36 + min(0.28, float(crop_ctx_margin) * 1.5)
                if anomaly_letter in ("A", "B", "C") and anomaly_conf >= 0.55:
                    axis_local_scores[str(anomaly_letter)] += 0.22 + 0.24 * float(anomaly_conf)
                ordered_axis = sorted(axis_local_scores.items(), key=lambda kv: (-kv[1], kv[0]))
                if ordered_axis and float(ordered_axis[0][1]) > 0.0:
                    axis_best_letter, axis_best_score = ordered_axis[0]
                    axis_second_score = ordered_axis[1][1] if len(ordered_axis) > 1 else 0.0
                    if (
                        axis_best_score >= max(0.92, float(axis_second_score) + 0.22)
                        and (
                            chosen is None
                            or chosen != axis_best_letter
                            or float(chosen_conf or 0.0) < 0.82
                        )
                        and float(chosen_conf or 0.0) < 0.88
                    ):
                        chosen = axis_best_letter
                        chosen_conf = max(
                            float(chosen_conf or 0.0),
                            min(0.95, 0.44 + 0.18 * float(axis_best_score)),
                        )

            if cv_letter in ("A", "B", "C") and cv_margin >= 0.08:
                if chosen is None:
                    chosen = cv_letter
                    chosen_conf = max(chosen_conf, min(0.95, 0.45 + cv_margin))
                elif chosen != cv_letter and float(chosen_conf or 0.0) < 0.62:
                    chosen = cv_letter
                    chosen_conf = max(float(chosen_conf or 0.0), min(0.95, 0.45 + cv_margin))
                elif chosen == cv_letter:
                    chosen_conf = max(float(chosen_conf or 0.0), min(0.97, 0.55 + cv_margin))
            elif (
                invalid_letters
                and cv_letter in valid_letters
                and chosen is not None
                and chosen != cv_letter
                and float(chosen_conf or 0.0) < 0.70
                and (cv_margin_raw >= 0.02 or cv_margin >= 0.95)
            ):
                chosen = cv_letter
                chosen_conf = max(float(chosen_conf or 0.0), min(0.88, 0.50 + max(cv_margin_raw, cv_margin)))

            if bundle_letter in ("A", "B", "C"):
                if chosen is None:
                    chosen = bundle_letter
                    chosen_conf = max(chosen_conf, float(bundle_conf))
                elif chosen == bundle_letter:
                    chosen_conf = max(float(chosen_conf or 0.0), min(0.98, 0.10 + float(bundle_conf or 0.0)))
                elif (
                    float(bundle_conf or 0.0) >= max(0.66, float(chosen_conf or 0.0) + 0.04)
                    or (
                        (global_letter != triplet_letter or triplet_letter != focus_letter)
                        and float(bundle_conf or 0.0) >= 0.60
                        and float(chosen_conf or 0.0) < 0.74
                    )
                ):
                    chosen = bundle_letter
                    chosen_conf = float(bundle_conf or 0.0)

            bundle_cv_agree = (
                bundle_letter in ("A", "B", "C")
                and cv_letter in ("A", "B", "C")
                and bundle_letter == cv_letter
                and float(bundle_conf or 0.0) >= 0.70
                and float(cv_margin or 0.0) >= 0.40
            )
            bundle_crop_agree = (
                bundle_letter in ("A", "B", "C")
                and crop_ctx_letter in ("A", "B", "C")
                and bundle_letter == crop_ctx_letter
                and float(bundle_conf or 0.0) >= 0.72
                and float(crop_ctx_margin or 0.0) >= 0.14
                and (
                    crop_focus_letter not in ("A", "B", "C")
                    or crop_focus_letter == bundle_letter
                    or float(crop_focus_margin or 0.0) < 0.08
                )
            )
            if chosen != bundle_letter and (bundle_cv_agree or bundle_crop_agree):
                chosen = bundle_letter
                chosen_conf = max(
                    float(chosen_conf or 0.0),
                    min(
                        0.98,
                        max(
                            float(bundle_conf or 0.0),
                            0.50 + float(cv_margin or 0.0),
                            0.58 + float(crop_ctx_margin or 0.0),
                        ),
                    ),
                )

            return {
                "mapping": mapping_tag,
                "swap_xy": swap_xy,
                "grid_cols": cols,
                "grid_rows": rows,
                "invalid": invalid,
                "valid_letters": valid_letters,
                "invalid_letters": invalid_letters,
                "marked_path": marked_path,
                "triplet_path": triplet_path,
                "focus_triplet_path": focus_triplet_path,
                "bundle_path": bundle_path,
                "global": {"letter": global_letter, "confidence": global_conf},
                "triplet": {"letter": triplet_letter, "confidence": triplet_conf},
                "focus": {"letter": focus_letter, "confidence": focus_conf},
                "bundle": {"letter": bundle_letter, "confidence": bundle_conf},
                "anomaly_scores": anomaly_scores,
                "anomaly_letter": anomaly_letter,
                "anomaly_conf": anomaly_conf,
                "pair_same_scores": pair_same_scores,
                "pairwise_letter": pairwise_letter,
                "pairwise_conf": pairwise_conf,
                "same_axis_triplet": same_axis_triplet,
                "axis_local_scores": axis_local_scores,
                "crop_focus_oddness": crop_focus_oddness,
                "crop_ctx_oddness": crop_ctx_oddness,
                "cv_oddness": cv_oddness,
                "chosen_letter": chosen,
                "chosen_conf": chosen_conf,
            }

        res_xy = build_mapping("xy", swap_xy=False)
        res_yx = build_mapping("yx", swap_xy=True)

        def usable(res: Dict) -> bool:
            return (not res.get("invalid")) and (res.get("chosen_letter") in ("A", "B", "C"))

        selected_letter = None
        selected_path = ""
        final_judge_conf = 0.0
        if usable(res_xy) and usable(res_yx) and res_xy["chosen_letter"] == res_yx["chosen_letter"]:
            xy_invalid = len(res_xy.get("invalid_letters") or [])
            yx_invalid = len(res_yx.get("invalid_letters") or [])
            if float(est_conf or 0.0) >= 0.75 and xy_invalid != yx_invalid:
                preferred = res_xy if xy_invalid < yx_invalid else res_yx
                selected_letter = preferred["chosen_letter"]
                selected_path = "agree_prefer_invalid_mapping"
            else:
                selected_letter = res_xy["chosen_letter"]
                selected_path = "agree_xy_yx"
        elif usable(res_xy) and not usable(res_yx):
            selected_letter = res_xy["chosen_letter"]
            selected_path = "xy_only"
        elif usable(res_yx) and not usable(res_xy):
            selected_letter = res_yx["chosen_letter"]
            selected_path = "yx_only"
        elif usable(res_xy) and usable(res_yx):
            xy_cv = res_xy.get("cv_oddness") if isinstance(res_xy.get("cv_oddness"), dict) else {}
            yx_cv = res_yx.get("cv_oddness") if isinstance(res_yx.get("cv_oddness"), dict) else {}
            xy_margin = float(xy_cv.get("margin", 0.0) or 0.0)
            yx_margin = float(yx_cv.get("margin", 0.0) or 0.0)
            xy_cv_letter = xy_cv.get("best_letter")
            yx_cv_letter = yx_cv.get("best_letter")
            force_compare_panel = False
            if xy_cv_letter == res_xy.get("chosen_letter") and xy_margin >= max(0.12, yx_margin + 0.03):
                if _gi_should_defer_cv_margin_to_final_judge(res_xy, res_yx):
                    force_compare_panel = True
                else:
                    selected_letter = res_xy["chosen_letter"]
                    selected_path = "xy_cv_margin"
            elif yx_cv_letter == res_yx.get("chosen_letter") and yx_margin >= max(0.12, xy_margin + 0.03):
                if _gi_should_defer_cv_margin_to_final_judge(res_yx, res_xy):
                    force_compare_panel = True
                else:
                    selected_letter = res_yx["chosen_letter"]
                    selected_path = "yx_cv_margin"
            elif xy_cv_letter in ("A", "B", "C") and xy_cv_letter == yx_cv_letter and max(xy_margin, yx_margin) >= 0.10:
                selected_letter = xy_cv_letter
                selected_path = "cv_agree"
            else:
                force_compare_panel = True

            if force_compare_panel:
                left_img = res_xy.get("bundle_path") or res_xy.get("marked_path") or res_xy.get("triplet_path")
                right_img = res_yx.get("bundle_path") or res_yx.get("marked_path") or res_yx.get("triplet_path")
                if left_img and right_img:
                    compare_path = self._temp_image_path(image_path, "gi_mapping_compare")
                    create_side_by_side_panel(
                        left_img,
                        right_img,
                        compare_path,
                        left_label=f"XY mapping ({res_xy['grid_cols']}x{res_xy['grid_rows']})",
                        right_label=f"YX mapping ({res_yx['grid_cols']}x{res_yx['grid_rows']})",
                    )
                    judge_prompt = (
                        f"{question_text.strip()}\n{option_text.strip()}\n\n"
                        "Left uses XY mapping: interpret option (a,b) as (col=a,row=b).\n"
                        "Right uses YX mapping: interpret option (a,b) as (col=b,row=a).\n"
                        f"XY suggests: {res_xy['chosen_letter']} (conf {float(res_xy.get('chosen_conf') or 0.0):.2f}).\n"
                        f"YX suggests: {res_yx['chosen_letter']} (conf {float(res_yx.get('chosen_conf') or 0.0):.2f}).\n"
                        f"XY bundle judge: {((res_xy.get('bundle') or {}).get('letter'))} (conf {float(((res_xy.get('bundle') or {}).get('confidence') or 0.0)):.2f}).\n"
                        f"YX bundle judge: {((res_yx.get('bundle') or {}).get('letter'))} (conf {float(((res_yx.get('bundle') or {}).get('confidence') or 0.0)):.2f}).\n"
                        f"XY CV oddness best: {xy_cv_letter} (margin {xy_margin:.2f}).\n"
                        f"YX CV oddness best: {yx_cv_letter} (margin {yx_margin:.2f}).\n"
                        "Pick the correct final option A/B/C based on which mapping produces the true odd-one-out.\n"
                        "Return strict JSON only: {\"final_option\":\"A|B|C\",\"confidence\":<0-1>}"
                    )
                    objf, rawf = self._chat_json(
                        image_path=compare_path,
                        prompt=judge_prompt,
                        system_prompt="You are the final GI judge. Output JSON only.",
                        max_tokens=180,
                        temperature=0.0,
                        tag="gi_final_judge",
                    )
                    selected_letter = self._extract_option_from_obj_or_text(objf, rawf)
                    final_judge_conf = parse_float_value(objf.get("confidence"))
                    if final_judge_conf is None:
                        final_judge_conf = 0.0
                    final_judge_conf = max(0.0, min(1.0, float(final_judge_conf)))
                    selected_path = "final_judge"

        self._log_event(
            "gi_solver_summary",
            {
                "base_dims": base_dims,
                "est_conf": est_conf,
                "xy": {"grid_cols": res_xy.get("grid_cols"), "grid_rows": res_xy.get("grid_rows"), "invalid": res_xy.get("invalid"), "chosen": res_xy.get("chosen_letter"), "chosen_conf": res_xy.get("chosen_conf"), "bundle": res_xy.get("bundle"), "global": res_xy.get("global"), "triplet": res_xy.get("triplet"), "crop_focus_oddness": res_xy.get("crop_focus_oddness"), "crop_ctx_oddness": res_xy.get("crop_ctx_oddness"), "cv_oddness": res_xy.get("cv_oddness"), "support": _gi_mapping_support(res_xy), "signal_strength": _gi_mapping_signal_strength(res_xy)},
                "yx": {"grid_cols": res_yx.get("grid_cols"), "grid_rows": res_yx.get("grid_rows"), "invalid": res_yx.get("invalid"), "chosen": res_yx.get("chosen_letter"), "chosen_conf": res_yx.get("chosen_conf"), "bundle": res_yx.get("bundle"), "global": res_yx.get("global"), "triplet": res_yx.get("triplet"), "crop_focus_oddness": res_yx.get("crop_focus_oddness"), "crop_ctx_oddness": res_yx.get("crop_ctx_oddness"), "cv_oddness": res_yx.get("cv_oddness"), "support": _gi_mapping_support(res_yx), "signal_strength": _gi_mapping_signal_strength(res_yx)},
                "selected_option": selected_letter,
                "path": selected_path,
                "final_judge_conf": final_judge_conf,
            },
        )

        if selected_letter in GI_OPTION_LETTERS and _gi_selected_path_is_safe(
            selected_path=selected_path,
            selected_letter=selected_letter,
            res_xy=res_xy,
            res_yx=res_yx,
            final_judge_conf=final_judge_conf,
        ):
            return option_to_number(selected_letter)
        return None
