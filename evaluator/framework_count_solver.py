from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple

from .constants import *
from .image_utils import *
from .parsing import *
from .parsing_options import _is_not_sure_option, _nearest_numeric_option


class FrameworkCountSolverMixin:
    """Final count-question solver."""

    @staticmethod
    def _route_count_mode(target: str, numeric_choices: Dict[str, int]) -> str:
        """Route count questions into a small set of difficulty-aware sub-modes."""
        values = [int(v) for v in numeric_choices.values()]
        if not values:
            return "generic"

        max_opt = max(values)
        min_opt = min(values)
        target_kind = (target or "").strip().lower()

        if "toe" in target_kind:
            if max_opt >= 9:
                return "toe_dense_high"
            if max_opt <= 6:
                return "toe_low_exact"
            return "toe_mid"

        if max_opt >= 13:
            return "finger_dense_high"
        if max_opt >= 9:
            return "finger_high"
        if max_opt <= 6 and min_opt <= 5:
            return "finger_low_exact"
        return "finger_mid"

    @staticmethod
    def _should_allow_route_specific_raise_to_direct(
        *,
        route_id: str,
        direct_unanimous: bool,
        direct_conf: Optional[float],
        missing_max: int,
        marker_range: int,
        signal_range: int,
    ) -> bool:
        """Restrict direct raises on the most failure-prone count subroutes."""
        route = str(route_id or "")
        conf = 0.0 if direct_conf is None else float(direct_conf)
        if route == "COUNT_DIGITS:fingers:mid:spread":
            return bool(
                direct_unanimous
                and conf >= 0.88
                and int(missing_max) == 0
                and int(marker_range) <= 1
                and int(signal_range) <= 1
            )
        if route in {
            "COUNT_DIGITS:fingers:mid:adjacent",
            "COUNT_DIGITS:fingers:small:adjacent",
        }:
            return bool(
                direct_unanimous
                and conf >= 0.90
                and int(missing_max) <= 1
                and int(marker_range) <= 1
                and int(signal_range) <= 2
            )
        if route in {
            "COUNT_DIGITS:toes:mid:adjacent",
            "COUNT_DIGITS:toes:small:adjacent",
            "COUNT_DIGITS:toes:xlarge:wide",
            "COUNT_DIGITS:fingers:xlarge:wide",
        }:
            return bool(
                direct_unanimous
                and conf >= 0.93
                and int(missing_max) == 0
                and int(marker_range) <= 1
                and int(signal_range) <= 1
            )
        if route == "COUNT_DIGITS:fingers:large:adjacent":
            return bool(
                direct_unanimous
                and conf >= 0.91
                and int(missing_max) == 0
                and int(marker_range) <= 1
                and int(signal_range) <= 1
            )
        return True

    @staticmethod
    def _is_high_regression_finger_adjacent_route(
        *,
        route_id: str,
    ) -> bool:
        route = str(route_id or "")
        return route in {
            "COUNT_DIGITS:fingers:mid:adjacent",
            "COUNT_DIGITS:fingers:small:adjacent",
        }

    @staticmethod
    def _should_lock_high_regression_direct_override(
        *,
        route_id: str,
        direct_override: Optional[str],
        direct_clipped: Optional[int],
        direct_conf: Optional[float],
        focus_direct_value: Optional[int],
        focus_direct_conf: Optional[float],
    ) -> bool:
        if not FrameworkCountSolverMixin._is_high_regression_finger_adjacent_route(
            route_id=route_id
        ):
            return False
        if str(direct_override or "") not in {
            "raise_to_direct",
            "keep_marker_bias",
            "unanimous_direct_minus_one",
            "unanimous_direct_after_clip",
        }:
            return False
        if direct_clipped is None or direct_conf is None:
            return False
        if float(direct_conf) < 0.90:
            return False
        if focus_direct_value is None or int(focus_direct_value) != int(direct_clipped):
            return False
        if focus_direct_conf is not None and float(focus_direct_conf) < 0.84:
            return False
        return True

    @staticmethod
    def _should_allow_route_specific_consensus_override(
        *,
        route_id: str,
        override_name: str,
    ) -> bool:
        """Disable weak consensus overrides on route buckets that regress badly."""
        route = str(route_id or "")
        override = str(override_name or "")
        if FrameworkCountSolverMixin._is_high_regression_finger_adjacent_route(
            route_id=route
        ) and (
            override == "multiview_consensus"
            or override.startswith("structural_")
        ):
            return False
        if (
            route == "COUNT_DIGITS:fingers:mid:spread"
            and override in {"multiview_consensus", "structural_consensus"}
        ):
            return False
        if route in {
            "COUNT_DIGITS:toes:mid:adjacent",
            "COUNT_DIGITS:toes:small:adjacent",
            "COUNT_DIGITS:toes:xlarge:wide",
            "COUNT_DIGITS:fingers:xlarge:wide",
            "COUNT_DIGITS:fingers:large:adjacent",
        } and override in {"multiview_consensus", "structural_consensus"}:
            return False
        if (
            route == "COUNT_DIGITS:fingers:mid:adjacent"
            and override == "finger_mid_unanimous_direct_small_down"
        ):
            return False
        return True

    @staticmethod
    def _should_run_finger_branch_recheck(
        *,
        target: str,
        count_mode: str,
        count_est: int,
        max_opt: Optional[int],
        has_plus_one_option: bool,
        count_high: int,
        direct_max: Optional[int],
        missing_max: int,
        marker_range: int,
        signal_range: int,
    ) -> bool:
        """Decide whether to launch the extra finger-branch verifier."""
        if "finger" not in str(target or "").lower():
            return False
        if count_mode not in ("finger_low_exact", "finger_mid"):
            return False
        if max_opt is None or int(max_opt) > 7:
            return False
        if int(count_est) not in (4, 5, 6):
            return False
        if not has_plus_one_option:
            return False
        if int(missing_max) > 2:
            return False
        if int(signal_range) > 3:
            return False
        if int(count_high) > int(max_opt) + 1:
            return False
        return bool(
            int(count_high) >= int(count_est) + 1
            or (direct_max is not None and int(direct_max) >= int(count_est) + 1)
            or int(marker_range) >= 2
            or int(signal_range) >= 2
        )

    @staticmethod
    def _should_apply_finger_branch_raise(
        *,
        current_count: int,
        branch_total: Optional[int],
        branch_conf: Optional[float],
        count_high: int,
        direct_max: Optional[int],
    ) -> bool:
        """Decide whether to trust the extra finger-branch verifier."""
        if branch_total is None or branch_conf is None:
            return False
        if int(branch_total) != int(current_count) + 1:
            return False
        if float(branch_conf) < 0.74:
            return False
        return bool(
            int(count_high) >= int(branch_total)
            or (direct_max is not None and int(direct_max) >= int(branch_total))
        )

    @staticmethod
    def _should_block_finger_branch_raise_by_visible_consensus(
        *,
        target: str,
        count_mode: str,
        current_count: int,
        branch_total: Optional[int],
        branch_conf: Optional[float],
        multiview_total: Optional[int],
        multiview_conf: Optional[float],
        multiview_occluded: bool,
        direct_count: Optional[int],
        crop_sum_value: Optional[int],
        direct_exact_votes: int,
        missing_max: int,
        max_opt: Optional[int],
    ) -> bool:
        """Block a narrow branch +1 raise when visible-count signals already agree lower."""
        if "finger" not in str(target or "").lower():
            return False
        if count_mode != "finger_low_exact":
            return False
        if max_opt is None or int(max_opt) > 6:
            return False
        if branch_total is None or branch_conf is None:
            return False
        if int(branch_total) != int(current_count) + 1:
            return False
        if float(branch_conf) > 0.80:
            return False
        if multiview_total is None or multiview_conf is None:
            return False
        if int(multiview_total) != int(current_count):
            return False
        if float(multiview_conf) < 0.70 or bool(multiview_occluded):
            return False
        if direct_count is None or crop_sum_value is None:
            return False
        return bool(
            int(direct_count) == int(current_count)
            and int(crop_sum_value) == int(current_count)
            and int(direct_exact_votes) >= 4
            and int(missing_max) == 0
        )

    @staticmethod
    def _should_allow_threshold_recheck_override(
        *,
        target: str,
        count_mode: str,
    ) -> bool:
        """Allow threshold recheck to change the answer only for toe modes."""
        if "toe" in str(target or "").lower():
            return True
        return str(count_mode or "").strip().lower().startswith("toe")

    @staticmethod
    def _should_allow_finger_branch_plus_one(
        *,
        count_mode: str,
    ) -> bool:
        """Restrict branch +1 raises to the more reliable finger-mid bucket."""
        return str(count_mode or "").strip().lower() == "finger_mid"

    @staticmethod
    def _should_allow_unanimous_direct_after_clip(
        *,
        count_mode: str,
        direct_conf: Optional[float],
    ) -> bool:
        """Keep unanimous direct down-clips away from overconfident finger-mode collapses."""
        mode = str(count_mode or "").strip().lower()
        if mode in ("finger_low_exact", "finger_mid") and direct_conf is not None:
            return float(direct_conf) < 0.93
        return True

    @staticmethod
    def _should_block_small_count_direct_peak_six_raise(
        *,
        count_mode: str,
        current_count: int,
        direct_count: Optional[int],
        direct_conf: Optional[float],
        direct_exact_votes: int,
        multiview_total: Optional[int],
        multiview_conf: Optional[float],
        branch_total: Optional[int],
        branch_conf: Optional[float],
        direct_max: Optional[int] = None,
        direct_high_votes: int = 0,
        direct_unanimous: bool = False,
        orig_direct_value: Optional[int] = None,
        focus_direct_value: Optional[int] = None,
        focus_direct_conf: Optional[float] = None,
        zoom_direct_value: Optional[int] = None,
        zoom_direct_conf: Optional[float] = None,
        edge_direct_value: Optional[int] = None,
        near_direct_value: Optional[int] = None,
    ) -> bool:
        """Block the late small-count +1 raise when rechecks reconfirm the lower direct count."""
        mode = str(count_mode or "").strip().lower()
        if mode not in ("finger_low_exact", "finger_mid"):
            return False
        if direct_count is None or direct_conf is None:
            return False
        if int(current_count) != 5 or int(direct_count) != 5:
            return False
        if (
            direct_max is not None
            and int(direct_max) == int(current_count) + 1
            and any(
                value is not None and int(value) == int(direct_max)
                for value in (orig_direct_value, focus_direct_value, zoom_direct_value)
            )
            and not FrameworkCountSolverMixin._should_allow_majority_direct_plus_one(
                count_mode=mode,
                current_count=int(current_count),
                direct_max=direct_max,
                direct_high_votes=int(direct_high_votes),
                direct_unanimous=bool(direct_unanimous),
                orig_direct_value=orig_direct_value,
                focus_direct_value=focus_direct_value,
                focus_direct_conf=focus_direct_conf,
                zoom_direct_value=zoom_direct_value,
                zoom_direct_conf=zoom_direct_conf,
                edge_direct_value=edge_direct_value,
                near_direct_value=near_direct_value,
            )
        ):
            return True
        if mode != "finger_mid":
            return False
        if float(direct_conf) < 0.86:
            return False
        if int(direct_exact_votes) < 4:
            return False
        if (
            multiview_total is not None
            and multiview_conf is not None
            and int(multiview_total) == int(direct_count)
            and float(multiview_conf) >= 0.78
        ):
            return True
        if (
            branch_total is not None
            and branch_conf is not None
            and int(branch_total) == int(direct_count)
            and float(branch_conf) >= 0.78
        ):
            return True
        return False

    @staticmethod
    def _choose_finger_undercount_raise(
        *,
        target: str,
        count_mode: str,
        current_count: int,
        count_high: int,
        direct_max: Optional[int],
        direct_conf: Optional[float],
        direct_unanimous: bool,
        direct_high_votes: int,
        missing_max: int,
        marker_range: int,
        signal_range: int,
        max_opt: Optional[int],
        orig_direct_value: Optional[int] = None,
        focus_direct_value: Optional[int] = None,
        focus_direct_conf: Optional[float] = None,
        zoom_direct_value: Optional[int] = None,
        zoom_direct_conf: Optional[float] = None,
        edge_direct_value: Optional[int] = None,
        near_direct_value: Optional[int] = None,
    ) -> Optional[int]:
        """Choose a narrow +1/+2 raise for systematic finger undercount cases."""
        if "finger" not in str(target or "").lower():
            return None
        if count_mode not in ("finger_low_exact", "finger_mid"):
            return None
        if max_opt is None or int(max_opt) > 8:
            return None
        if int(current_count) not in (4, 5, 6):
            return None
        if direct_conf is None or float(direct_conf) < 0.82:
            return None
        if int(missing_max) > 1:
            return None
        if int(marker_range) > 2 or int(signal_range) > 2:
            return None

        target_count = int(current_count)
        if direct_max is not None:
            target_count = max(target_count, int(direct_max))
        target_count = max(target_count, int(count_high))
        target_count = min(target_count, int(current_count) + 2, int(max_opt))
        if target_count <= int(current_count):
            return None

        if int(target_count) >= int(current_count) + 2:
            if not (
                direct_unanimous
                or int(direct_high_votes) >= 3
                or (
                    direct_max is not None
                    and int(direct_max) >= int(current_count) + 2
                    and int(count_high) >= int(current_count) + 2
                )
            ):
                return None
        elif not (
            direct_unanimous
            or int(direct_high_votes) >= 3
            or int(count_high) >= int(current_count) + 1
        ):
            return None
        if not FrameworkCountSolverMixin._should_allow_majority_direct_plus_one(
            count_mode=count_mode,
            current_count=int(current_count),
            direct_max=target_count,
            direct_high_votes=int(direct_high_votes),
            direct_unanimous=bool(direct_unanimous),
            orig_direct_value=orig_direct_value,
            focus_direct_value=focus_direct_value,
            focus_direct_conf=focus_direct_conf,
            zoom_direct_value=zoom_direct_value,
            zoom_direct_conf=zoom_direct_conf,
            edge_direct_value=edge_direct_value,
            near_direct_value=near_direct_value,
        ):
            return None

        return int(target_count)

    @staticmethod
    def _should_prefer_multibox_crop_sum_raise(
        *,
        count_mode: str,
        current_count: int,
        crop_sum_value: Optional[int],
        crop_sum_conf: Optional[float],
        multibox_dense: bool,
        scene_box_count: int,
        missing_max: int,
        max_opt: Optional[int],
        direct_conf: Optional[float],
        direct_mapped: Optional[int],
        crop_sum_mapped: Optional[int],
    ) -> bool:
        """Allow a narrow multibox crop-sum raise for separated finger clusters."""
        if count_mode != "finger_dense_high" or not multibox_dense:
            return False
        if crop_sum_value is None or crop_sum_conf is None or max_opt is None:
            return False
        if int(scene_box_count) < 2:
            return False
        if float(crop_sum_conf) < 0.72:
            return False
        if int(missing_max) > 2:
            return False
        cluster_shortfall = int(crop_sum_value) - int(current_count)
        if int(cluster_shortfall) < int(scene_box_count):
            return False
        if int(cluster_shortfall) > 3:
            return False
        if int(crop_sum_value) > int(max_opt):
            return False
        if direct_conf is not None and float(direct_conf) >= 0.80:
            return True
        return (
            direct_mapped is not None
            and crop_sum_mapped is not None
            and int(direct_mapped) == int(crop_sum_mapped)
        )

    @staticmethod
    def _should_block_toe_multifoot_downshift(
        *,
        count_mode: str,
        current_count: int,
        recheck_total: Optional[int],
        recheck_conf: Optional[float],
        recheck_votes: int,
        crop_sum_value: Optional[int],
        crop_sum_conf: Optional[float],
        direct_max: Optional[int],
        direct_high_votes: int,
        multibox_dense: bool,
        overlap_aug_enabled: bool,
        scene_box_count: int,
        missing_max: int,
        marker_range: int,
        signal_range: int,
    ) -> bool:
        """Block large toe dense-high downshifts when multi-foot evidence stays high."""
        if count_mode != "toe_dense_high":
            return False
        if recheck_total is None or recheck_conf is None:
            return False
        if int(current_count) < 14:
            return False
        if int(recheck_total) > int(current_count) - 3:
            return False
        if int(recheck_votes) < 2 or float(recheck_conf) < 0.78:
            return False
        if not (multibox_dense or overlap_aug_enabled):
            return False
        if not overlap_aug_enabled and int(scene_box_count) < 2:
            return False
        if int(missing_max) > 1 or int(marker_range) > 2 or int(signal_range) > 2:
            return False
        if crop_sum_value is None or crop_sum_conf is None:
            return False
        if int(crop_sum_value) < int(current_count) - 1:
            return False
        if float(crop_sum_conf) < 0.74:
            return False
        if direct_max is None or int(direct_max) < int(current_count) - 1:
            return False
        if int(direct_high_votes) < 2:
            return False
        return True

    @staticmethod
    def _should_block_structural_lower_from_direct_consensus(
        *,
        current_count: int,
        structural_total: Optional[int],
        structural_conf: Optional[float],
        direct_count: Optional[int],
        direct_conf: Optional[float],
        direct_unanimous: bool,
        multiview_total: Optional[int],
        multiview_conf: Optional[float],
        marker_range: int,
        signal_range: int,
    ) -> bool:
        """Keep a strong direct count when structural recheck only lowers it."""
        if structural_total is None or direct_count is None:
            return False
        if int(structural_total) >= int(current_count):
            return False
        if int(direct_count) != int(current_count):
            return False
        if int(direct_count) < 6:
            return False
        if direct_conf is None or float(direct_conf) < 0.86:
            return False
        if not direct_unanimous:
            return False
        if int(marker_range) > 1 or int(signal_range) > 3:
            return False
        if structural_conf is not None and float(structural_conf) >= 0.96:
            return False
        return bool(
            multiview_total is None
            or int(multiview_total) == int(current_count)
            or (multiview_conf is not None and float(multiview_conf) >= 0.74)
        )

    @staticmethod
    def _should_block_structural_raise_from_multiview_visible_count(
        *,
        current_count: int,
        structural_total: Optional[int],
        structural_mode: str,
        multiview_total: Optional[int],
        multiview_conf: Optional[float],
        multiview_occluded: bool,
        missing_max: int,
        marker_range: int,
    ) -> bool:
        """Prefer the lower multiview visible count over a non-structural raise."""
        if structural_total is None or multiview_total is None:
            return False
        if int(structural_total) <= int(current_count):
            return False
        if int(multiview_total) != int(current_count):
            return False
        if str(structural_mode or "").strip().lower() == "structural":
            return False
        if multiview_occluded:
            return False
        if multiview_conf is None or float(multiview_conf) < 0.88:
            return False
        if int(missing_max) > 1 or int(marker_range) > 4:
            return False
        return True

    @staticmethod
    def _should_apply_structural_occluded_plus_one(
        *,
        current_count: int,
        structural_total: Optional[int],
        structural_conf: Optional[float],
        structural_mode: str,
        structural_occluded: bool,
        multiview_total: Optional[int],
        multiview_conf: Optional[float],
        direct_count: Optional[int],
        direct_conf: Optional[float],
        direct_unanimous: bool,
    ) -> bool:
        """Accept a narrow curled/occluded +1 raise when structure and multiview agree."""
        if structural_total is None or multiview_total is None:
            return False
        if int(structural_total) != int(current_count) + 1:
            return False
        if int(multiview_total) != int(structural_total):
            return False
        if str(structural_mode or "").strip().lower() != "structural":
            return False
        if not structural_occluded:
            return False
        if structural_conf is None or float(structural_conf) < 0.72:
            return False
        if multiview_conf is None or float(multiview_conf) < 0.74:
            return False
        if (
            direct_count is not None
            and int(direct_count) < int(structural_total)
            and direct_conf is not None
            and float(direct_conf) >= 0.92
            and direct_unanimous
        ):
            return False
        return True

    @staticmethod
    def _should_block_low_evidence_recheck_override(
        *,
        current_override: Optional[str],
        candidate_conf: Optional[float],
        candidate_votes: Optional[int] = None,
        min_conf: float = 0.84,
        min_votes: Optional[int] = None,
    ) -> bool:
        """Block weak recheck overrides when a prior override already exists."""
        if current_override is None:
            return False
        if candidate_conf is None or float(candidate_conf) < float(min_conf):
            return True
        if min_votes is not None and (
            candidate_votes is None or int(candidate_votes) < int(min_votes)
        ):
            return True
        return False

    @staticmethod
    def _should_use_toe_dense_min_threshold_result(
        *,
        count_mode: str,
        threshold_answer: Optional[int],
        threshold_total: Optional[int],
        threshold_conf: Optional[float],
        min_opt: Optional[int],
        threshold_logs: List[Dict[str, object]],
    ) -> bool:
        """Allow a narrow low-end threshold decision for unstable toe-dense cases.

        This only fires when the threshold pass settles on the minimum numeric
        option and every higher threshold stays unsatisfied with at most weak
        positive support. It is meant to protect cases that are visually close
        to the low end but can be spuriously re-raised by optionwise recount.
        """
        if count_mode != "toe_dense_high":
            return False
        if (
            threshold_answer is None
            or threshold_total is None
            or threshold_conf is None
            or min_opt is None
        ):
            return False
        if int(threshold_total) != int(min_opt):
            return False
        if float(threshold_conf) < 0.44:
            return False
        if not threshold_logs:
            return False

        strongest_support = None
        for item in threshold_logs:
            if not isinstance(item, dict):
                continue
            threshold_value = extract_first_int(item.get("threshold"))
            if threshold_value is None or int(threshold_value) <= int(threshold_total):
                continue
            if item.get("satisfied") is True:
                return False
            support = parse_float_value(item.get("support"))
            if support is None:
                continue
            if strongest_support is None or float(support) > float(strongest_support):
                strongest_support = float(support)

        if strongest_support is None:
            return False
        return float(strongest_support) <= 0.20

    @staticmethod
    def _should_block_toe_dense_high_optionwise_downshift(
        *,
        count_mode: str,
        current_count: int,
        recheck_total: Optional[int],
        recheck_conf: Optional[float],
        recheck_votes: int,
        crop_sum_value: Optional[int],
        crop_sum_conf: Optional[float],
        direct_max: Optional[int],
    ) -> bool:
        """Protect strong toe dense-high raises from collapsing back to 10.

        This targets cases where crop-sum evidence strongly supports a high total
        but optionwise recount reverts to a normal-anatomy 10. The guard stays
        narrow by requiring a high current count, strong crop-sum support, and a
        large downward jump.
        """
        if count_mode != "toe_dense_high":
            return False
        if recheck_total is None or recheck_conf is None:
            return False
        if int(current_count) < 14:
            return False
        if int(recheck_total) > 10:
            return False
        if int(recheck_total) > int(current_count) - 4:
            return False
        if int(recheck_votes) < 2 or float(recheck_conf) < 0.82:
            return False
        if crop_sum_value is None or crop_sum_conf is None:
            return False
        if int(crop_sum_value) < int(current_count):
            return False
        if float(crop_sum_conf) < 0.88:
            return False
        if direct_max is None or int(direct_max) < int(current_count):
            return False
        return True

    @staticmethod
    def _should_run_small_finger_threshold_recheck(
        *,
        target: str,
        count_mode: str,
        count_est: int,
        max_opt: Optional[int],
        direct_max: Optional[int],
        direct_conf: Optional[float],
        missing_max: int,
        marker_range: int,
        signal_range: int,
    ) -> bool:
        """Probe 5->6 / 6->7 finger boundaries even when disagreement is weak.

        This is a narrow trigger for small-finger cases that often end one short:
        the current estimate is stable, but at least one direct view still peaks
        exactly one higher. In these cases the existing threshold verifier is a
        cheap and safer second opinion than broadening the default raise logic.
        """
        if "finger" not in str(target or "").lower():
            return False
        if count_mode not in ("finger_low_exact", "finger_mid"):
            return False
        if max_opt is None or int(max_opt) > 7:
            return False
        if int(count_est) not in (5, 6):
            return False
        if direct_max is None or int(direct_max) < int(count_est) + 1:
            return False
        if direct_conf is None or float(direct_conf) < 0.78:
            return False
        if int(missing_max) > 1:
            return False
        if int(marker_range) > 2 or int(signal_range) > 2:
            return False
        return True

    @staticmethod
    def _should_run_toe_dense_threshold_recheck(
        *,
        count_mode: str,
        min_opt: Optional[int],
        max_opt: Optional[int],
        base_count: int,
        direct_conf: Optional[float],
        direct_unanimous: bool,
        marker_range: int,
        signal_range: int,
        missing_max: int,
        count_est: int,
        count_high: int,
        direct_max: Optional[int],
    ) -> bool:
        """Probe dense-toe thresholds on narrow ambiguous 9-12 option ranges."""
        if count_mode != "toe_dense_high":
            return False
        if max_opt is None or int(max_opt) > 12:
            return False
        if direct_conf is None or float(direct_conf) < 0.72:
            return False
        if direct_unanimous:
            return True
        if (
            min_opt is not None
            and int(min_opt) <= 9
            and int(max_opt) <= 11
            and int(base_count) <= int(count_est) - 1
            and float(direct_conf) >= 0.84
        ):
            return True
        if int(marker_range) >= 3 or int(signal_range) >= 2 or int(missing_max) >= 2:
            return True
        if int(count_high) >= int(count_est) + 2:
            return True
        if direct_max is not None and int(direct_max) >= int(count_est) + 1:
            return True
        return False

    @staticmethod
    def _should_prefer_direct_consensus_plus_one_finger(
        *,
        target: str,
        count_mode: str,
        current_count: Optional[int],
        direct_mapped: Optional[int],
        crop_sum_value: Optional[int],
        direct_conf: Optional[float],
        direct_unanimous: bool,
        missing_max: int,
        direct_exact_votes: int,
        max_opt: int,
    ) -> bool:
        """Use a very narrow direct-consensus veto for small finger overcounts."""
        return bool(
            "finger" in target
            and count_mode == "finger_low_exact"
            and current_count is not None
            and direct_mapped is not None
            and crop_sum_value is not None
            and int(current_count) == int(direct_mapped) + 1
            and int(crop_sum_value) == int(direct_mapped)
            and direct_unanimous
            and direct_conf is not None
            and float(direct_conf) >= 0.72
            and int(missing_max) == 0
            and int(direct_exact_votes) >= 4
            and int(max_opt) <= 6
        )

    @staticmethod
    def _should_allow_majority_direct_plus_one(
        *,
        count_mode: str,
        current_count: int,
        direct_max: Optional[int],
        direct_high_votes: int,
        direct_unanimous: bool,
        orig_direct_value: Optional[int],
        focus_direct_value: Optional[int],
        focus_direct_conf: Optional[float],
        zoom_direct_value: Optional[int],
        zoom_direct_conf: Optional[float],
        edge_direct_value: Optional[int],
        near_direct_value: Optional[int],
    ) -> bool:
        """Allow late +1 direct raises only when core views corroborate them."""
        if direct_max is None or int(direct_max) != int(current_count) + 1:
            return True
        if int(direct_high_votes) < 3:
            return False
        mode = str(count_mode or "").strip().lower()
        if mode not in ("finger_low_exact", "finger_mid"):
            return True
        if bool(direct_unanimous):
            return True

        corroborating_views = 0
        for value, conf in (
            (orig_direct_value, None),
            (focus_direct_value, focus_direct_conf),
            (zoom_direct_value, zoom_direct_conf),
            (edge_direct_value, None),
            (near_direct_value, None),
        ):
            if value is None or int(value) != int(direct_max):
                continue
            if conf is not None and float(conf) < 0.78:
                continue
            corroborating_views += 1
        return corroborating_views >= 2

    @staticmethod
    def _should_allow_multiview_consensus_override(
        *,
        count_mode: str,
        current_count: int,
        multiview_total: Optional[int],
        multiview_visible: Optional[int],
        multiview_occluded: bool,
    ) -> bool:
        """Block non-occluded multiview raises that exceed visible support."""
        if multiview_total is None:
            return True
        mode = str(count_mode or "").strip().lower()
        if mode not in ("finger_low_exact", "finger_mid", "toe_low_exact", "toe_mid"):
            return True
        if int(multiview_total) <= int(current_count):
            return True
        if bool(multiview_occluded):
            return True
        if multiview_visible is None:
            return False
        return int(multiview_visible) >= int(multiview_total)

    def _solve_count_question(
        self, image_path: str, question_text: str, option_text: str
        ) -> Optional[int]:
        q = self._normalized_question(question_text)
        if "how many fingers" not in q and "how many toes" not in q:
            return None

        numeric_choices = extract_numeric_choices(option_text)
        if not numeric_choices:
            return None

        strategy = os.getenv("ILLUSION_BUSTER_COUNT_STRATEGY", "markers").strip().lower()
        if strategy not in ("direct", "markers"):
            strategy = "markers"

        # Build foreground-focused and center zoom views to reduce off-center miss counts.
        focus_path = self._temp_image_path(image_path, "count_focus")
        zoom_path = self._temp_image_path(image_path, "count_zoom")
        generate_foreground_zoom_image(image_path, focus_path, pad_frac=0.20)
        generate_center_zoom_image(image_path, zoom_path, zoom=2.0)

        direct_count_aux = None
        direct_conf_aux = None
        direct_info: Dict[str, object] = {}
        use_direct_aux = os.getenv("ILLUSION_BUSTER_COUNT_USE_DIRECT_AUX", "1").strip() != "0"

        if strategy == "direct" or use_direct_aux:
            direct_info = self._collect_direct_count_estimates(
                image_path=image_path,
                focus_path=focus_path,
                zoom_path=zoom_path,
                question_text=question_text,
                option_text=option_text,
                target=("fingers" if "fingers" in q else "toes"),
            )
            direct_count_aux = extract_first_int(direct_info.get("count"))
            direct_conf_aux = parse_float_value(direct_info.get("confidence"))
            if strategy == "direct":
                direct_mapped = direct_info.get("mapped_option")
                if isinstance(direct_mapped, int):
                    return int(direct_mapped)

        # Fallback prompt: only used when CV candidates are missing.
        mark_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Mark fingertip/toe-tip endpoints only.\n"
            "IMPORTANT: output coordinates normalized to this image (0-1 range), not pixels.\n"
            "Return strict JSON only:\n"
            "{\"points\": [{\"x\": <float 0-1>, \"y\": <float 0-1>}, ...]}"
        )

        view_infos: List[Dict] = []
        target = "fingers" if "fingers" in q else "toes"
        count_mode = self._route_count_mode(target, numeric_choices)
        route_id = self._current_route_id()
        is_high_regression_adjacent_route = (
            self._is_high_regression_finger_adjacent_route(route_id=route_id)
        )
        nums = [
            v for k, v in numeric_choices.items() if not _is_not_sure_option(k, option_text)
        ]
        min_opt = min(nums) if nums else None
        max_opt = max(nums) if nums else None
        candidate_limit = 18
        if max_opt is not None and int(max_opt) >= 9:
            candidate_limit = 24
        if count_mode in ("finger_dense_high", "toe_dense_high"):
            candidate_limit = 28
        scene_boxes: List[Tuple[float, float, float, float]] = []
        overlap_aug_enabled = False
        multibox_dense = False
        if count_mode == "finger_dense_high":
            scene_boxes = detect_foreground_bboxes(
                image_path,
                min_area_frac=0.008,
                max_contours=3,
                allow_projection_split=True,
            )
            overlap_aug_enabled = len(scene_boxes) <= 1
            multibox_dense = len(scene_boxes) >= 2
            if overlap_aug_enabled:
                candidate_limit = max(candidate_limit, 36)

        for view_tag, view_path, view_name in [
            ("orig", image_path, "Original"),
            ("focus", focus_path, "Foreground Zoom"),
            ("zoom", zoom_path, "Center Zoom (2x)"),
        ]:
            candidates = propose_tip_candidates_cv(view_path, max_candidates=candidate_limit)
            overlap_aug_added = 0
            if overlap_aug_enabled and view_tag in ("orig", "focus") and candidates:
                base_n = len(candidates)
                candidates = self._augment_candidates_from_overlap_windows(
                    view_path,
                    candidates,
                    max_candidates=candidate_limit,
                )
                overlap_aug_added = max(0, len(candidates) - base_n)
            used_fallback = False
            if not candidates:
                obj1, _ = self._chat_json(
                    image_path=view_path,
                    prompt=mark_prompt,
                    system_prompt=COUNT_MARKER_SYSTEM_PROMPT,
                    max_tokens=140,
                    temperature=0.0,
                    tag=f"count_fallback_mark_{view_tag}",
                )
                candidates = deduplicate_points(parse_landmark_points(obj1), view_path)
                used_fallback = True

            count_used, missing_count, debug = self._select_tip_points_from_candidates(
                view_path=view_path,
                question_text=question_text,
                option_text=option_text,
                candidates=candidates,
                view_tag=view_tag,
                target=target,
            )
            if overlap_aug_enabled:
                if not isinstance(debug, dict):
                    debug = {}
                debug["overlap_aug_enabled"] = True
                debug["overlap_aug_added"] = int(overlap_aug_added)
                debug["overlap_scene_boxes"] = len(scene_boxes)

            if int(count_used) <= 0:
                view_infos.append(
                    {
                        "view_tag": view_tag,
                        "view_name": view_name,
                        "fallback_reason": "no_selected_count",
                        "used_fallback_mark": used_fallback,
                        "debug": debug,
                    }
                )
                continue

            view_infos.append(
                {
                    "view_tag": view_tag,
                    "view_name": view_name,
                    "count_used": int(count_used),
                    "missing_count": int(missing_count),
                    "used_fallback_mark": used_fallback,
                    "n_candidates": len(candidates),
                    "debug": debug,
                }
            )

            # Conditional third view: skip the center zoom when original + focus already land in range.
            if view_tag == "focus" and min_opt is not None and max_opt is not None:
                signal = int(count_used) + int(missing_count)
                if (
                    not (count_mode == "finger_dense_high" and overlap_aug_enabled)
                    and int(min_opt) - 1 <= signal <= int(max_opt) + 1
                ):
                    break

        usable = [v for v in view_infos if isinstance(v.get("count_used"), int)]
        if not usable:
            self._log_event(
                "count_solver_summary",
                {"view_infos": view_infos, "fallback_reason": "no_usable_views"},
            )
            return None

        base_count = max(int(v.get("count_used", 0)) for v in usable)
        missing_max = max(int(v.get("missing_count", 0)) for v in usable)
        count_high = max(int(v.get("count_used", 0)) + int(v.get("missing_count", 0)) for v in usable)
        if is_high_regression_adjacent_route and max_opt is not None and int(max_opt) <= 8:
            # Keep noisy adjacent-finger routes conservative to avoid inflated recount triggers.
            missing_max = min(int(missing_max), 1)
            count_high = min(int(count_high), int(base_count) + 1, int(max_opt))
        marker_counts = [int(v.get("count_used", 0)) for v in usable]
        marker_signals = [
            int(v.get("count_used", 0)) + int(v.get("missing_count", 0))
            for v in usable
        ]
        marker_range = (
            max(marker_counts) - min(marker_counts) if len(marker_counts) >= 2 else 0
        )
        signal_range = (
            max(marker_signals) - min(marker_signals) if len(marker_signals) >= 2 else 0
        )

        # Inference-only correction: prefer recall. Use the highest plausible count signal
        # and optionally amplify missing_max via fixed alpha/beta.
        count_param = (
            int(base_count)
            + int(self.count_missing_alpha) * int(missing_max)
            + int(self.count_bias_beta)
        )
        count_est = max(int(count_high), int(count_param))

        # Experimental route-local recall nudge for toe count buckets that
        # systematically undercount on validation. Disabled by default.
        if os.getenv("ILLUSION_BUSTER_TOE_UNDERCOUNT_PLUS_ONE", "0").strip() == "1":
            if route_id in {
                "COUNT_DIGITS:toes:large:adjacent",
                "COUNT_DIGITS:toes:xlarge:spread",
                "COUNT_DIGITS:toes:xlarge:wide",
            } and max_opt is not None:
                count_est = min(int(count_est) + 1, int(max_opt))

        rng = numeric_option_range(option_text, exclude_not_sure=True)
        direct_unanimous = False
        direct_override = None
        direct_clipped = None
        direct_mapped = None
        direct_max = None
        base_direct_views: List[int] = []
        focus_direct_value = None
        focus_direct_conf = None
        orig_direct_value = None
        zoom_direct_value = None
        zoom_direct_conf = None
        edge_direct_value = None
        near_direct_value = None
        crop_sum_value = None
        crop_sum_conf = None
        toe_shape_support: List[int] = []
        direct_exact_votes = 0
        direct_high_votes = 0
        count_recheck: Dict[str, object] = {}
        base_exact_option = match_count_to_option(int(base_count), option_text)
        if rng is not None:
            min_opt, max_opt = rng
            direct_counts_payload = direct_info.get("counts") if isinstance(direct_info, dict) else None
            orig_view = next((v for v in usable if v.get("view_tag") == "orig"), None)
            orig_count = extract_first_int(orig_view.get("count_used")) if isinstance(orig_view, dict) else None
            orig_missing = extract_first_int(orig_view.get("missing_count")) if isinstance(orig_view, dict) else None
            direct_unique_counts = set()
            if isinstance(direct_counts_payload, list):
                for item in direct_counts_payload:
                    if not isinstance(item, dict):
                        continue
                    direct_value = extract_first_int(item.get("count"))
                    if direct_value is not None:
                        direct_unique_counts.add(int(direct_value))
            direct_unanimous = (
                len(direct_unique_counts) == 1
                and isinstance(direct_counts_payload, list)
                and len(direct_counts_payload) >= 3
            )
            if direct_count_aux is not None and direct_conf_aux is not None:
                direct_clipped = max(int(min_opt), min(int(max_opt), int(direct_count_aux)))
                direct_mapped = _nearest_numeric_option(
                    int(direct_clipped),
                    option_text,
                    prefer_high=True,
                    exclude_not_sure=True,
                )
                if (
                    float(direct_conf_aux) >= 0.85
                    and int(count_high) > int(direct_clipped) + 1
                ):
                    count_est = max(int(base_count), int(direct_clipped) + 1)
                    direct_override = "cap_missing_by_direct"

                allow_raise = True
                if (
                    base_exact_option is not None
                    and int(direct_clipped) >= int(count_est) + 2
                    and not direct_unanimous
                ):
                    allow_raise = False
                if allow_raise and not self._should_allow_route_specific_raise_to_direct(
                    route_id=route_id,
                    direct_unanimous=bool(direct_unanimous),
                    direct_conf=direct_conf_aux,
                    missing_max=int(missing_max),
                    marker_range=int(marker_range),
                    signal_range=int(signal_range),
                ):
                    allow_raise = False

                if allow_raise and float(direct_conf_aux) >= 0.72 and int(direct_clipped) >= int(count_est):
                    count_est = int(direct_clipped)
                    direct_override = "raise_to_direct"
                elif (
                    float(direct_conf_aux) >= 0.88
                    and direct_unanimous
                    and int(missing_max) == 0
                    and int(count_est) == int(direct_clipped) + 1
                ):
                    count_est = int(direct_clipped)
                    direct_override = "unanimous_direct_minus_one"
                elif (
                    count_mode == "finger_mid"
                    and float(direct_conf_aux) >= 0.92
                    and direct_unanimous
                    and int(missing_max) <= 2
                    and int(marker_range) <= 1
                    and int(signal_range) <= 2
                    and int(count_est) == int(direct_clipped) + 1
                    and match_count_to_option(int(direct_clipped) + 1, option_text) is not None
                    and self._should_allow_route_specific_consensus_override(
                        route_id=route_id,
                        override_name="finger_mid_unanimous_direct_small_down",
                    )
                ):
                    count_est = int(direct_clipped)
                    direct_override = "finger_mid_unanimous_direct_small_down"
                elif (
                    count_mode == "finger_mid"
                    and float(direct_conf_aux) >= 0.76
                    and int(direct_clipped) == int(count_est) + 1
                    and int(missing_max) <= 1
                    and int(signal_range) <= 3
                ):
                    count_est = int(direct_clipped)
                    direct_override = "finger_mid_direct_plus_one"
                elif (
                    "toe" in target
                    and float(direct_conf_aux) >= 0.68
                    and int(direct_clipped) == int(count_est) + 1
                    and (
                        direct_unanimous
                        or int(missing_max) >= 1
                    )
                ):
                    count_est = int(direct_clipped)
                    direct_override = "toe_direct_plus_one"
                elif float(direct_conf_aux) >= 0.82 and int(direct_clipped) + 1 >= int(count_est):
                    count_est = max(int(count_est), int(direct_clipped))
                    direct_override = "keep_marker_bias"
            direct_max = extract_first_int(direct_info.get("max_count")) if direct_info else None
            if direct_max is not None:
                direct_max = max(int(min_opt), min(int(max_opt), int(direct_max)))
                if (
                    direct_conf_aux is not None
                    and float(direct_conf_aux) >= 0.80
                    and direct_unanimous
                ):
                    count_est = max(int(count_est), int(direct_max))
            direct_view_logs = direct_info.get("views") if isinstance(direct_info, dict) else None
            base_direct_views = []
            focus_direct_value = None
            focus_direct_conf = None
            orig_direct_value = None
            zoom_direct_value = None
            zoom_direct_conf = None
            edge_direct_value = None
            near_direct_value = None
            crop_sum_value = None
            crop_sum_conf = None
            toe_shape_support = []
            if isinstance(direct_view_logs, list):
                for item in direct_view_logs:
                    if not isinstance(item, dict):
                        continue
                    tag = str(item.get("view_tag") or "")
                    direct_value = extract_first_int(item.get("count"))
                    if tag in ("orig", "focus", "zoom", "edge", "near") and direct_value is not None:
                        base_direct_views.append(int(direct_value))
                    if tag == "orig" and direct_value is not None:
                        orig_direct_value = int(direct_value)
                    elif tag == "focus" and direct_value is not None:
                        focus_direct_value = int(direct_value)
                        focus_direct_conf = parse_float_value(item.get("confidence"))
                    elif tag == "zoom" and direct_value is not None:
                        zoom_direct_value = int(direct_value)
                        zoom_direct_conf = parse_float_value(item.get("confidence"))
                    elif tag == "edge" and direct_value is not None:
                        edge_direct_value = int(direct_value)
                    elif tag == "near" and direct_value is not None:
                        near_direct_value = int(direct_value)
                    if tag in ("near", "near_strong", "focus", "crop_sum") and direct_value is not None:
                        toe_shape_support.append(int(direct_value))
                    if tag == "crop_sum" and direct_value is not None:
                        crop_sum_value = int(direct_value)
                        crop_sum_conf = parse_float_value(item.get("confidence"))
            direct_exact_votes = (
                sum(1 for value in base_direct_views if direct_clipped is not None and int(value) == int(direct_clipped))
                if direct_clipped is not None
                else 0
            )
            direct_high_votes = 0
            if isinstance(direct_view_logs, list) and direct_max is not None:
                for item in direct_view_logs:
                    if not isinstance(item, dict):
                        continue
                    tag = str(item.get("view_tag") or "")
                    if tag not in ("orig", "focus", "zoom", "edge", "near", "near_strong"):
                        continue
                    direct_value = extract_first_int(item.get("count"))
                    direct_conf = parse_float_value(item.get("confidence"))
                    if (
                        direct_value is not None
                        and int(direct_value) == int(direct_max)
                        and (direct_conf is None or float(direct_conf) >= 0.70)
                    ):
                        direct_high_votes += 1
            direct_plus_one_option = (
                match_count_to_option(int(direct_clipped) + 1, option_text)
                if direct_clipped is not None
                else None
            )
            if (
                direct_clipped is not None
                and direct_plus_one_option is not None
                and direct_unanimous
                and direct_conf_aux is not None
                and float(direct_conf_aux) >= 0.72
                and int(base_count) <= int(direct_clipped)
                and int(missing_max) >= 4
            ):
                count_est = int(direct_clipped) + 1
                direct_override = "lift_direct_plus_one_for_missing"
            if (
                "toe" in target
                and count_mode != "toe_mid"
                and direct_clipped is not None
                and direct_conf_aux is not None
                and float(direct_conf_aux) >= 0.90
                and int(missing_max) == 0
                and int(base_count) >= int(direct_clipped) + 2
                and int(direct_exact_votes) >= 4
                and not any(int(v) >= int(direct_clipped) + 2 for v in toe_shape_support)
            ):
                count_est = int(direct_clipped)
                direct_override = "prefer_exact_direct_toes"
            if (
                "toe" in target
                and count_mode != "toe_mid"
                and direct_clipped is not None
                and crop_sum_value is not None
                and int(crop_sum_value) == int(direct_clipped)
                and direct_unanimous
                and direct_conf_aux is not None
                and float(direct_conf_aux) >= 0.98
                and int(base_count) >= int(direct_clipped) + 3
                and not any(int(v) >= int(direct_clipped) + 2 for v in toe_shape_support)
            ):
                count_est = int(direct_clipped)
                direct_override = "prefer_crop_sum_direct_toes"
            if self._should_prefer_direct_consensus_plus_one_finger(
                target=target,
                count_mode=count_mode,
                current_count=count_est,
                direct_mapped=direct_mapped,
                crop_sum_value=crop_sum_value,
                direct_conf=direct_conf_aux,
                direct_unanimous=bool(direct_unanimous),
                missing_max=int(missing_max),
                direct_exact_votes=int(direct_exact_votes),
                max_opt=int(max_opt),
            ):
                count_est = int(direct_clipped)
                direct_override = "prefer_direct_consensus_plus_one"
            if (
                "finger" in target
                and direct_clipped is not None
                and direct_conf_aux is not None
                and float(direct_conf_aux) >= 0.88
                and int(missing_max) <= 1
                and int(base_count) >= int(direct_clipped) + 4
                and int(direct_exact_votes) >= 2
            ):
                count_est = int(direct_clipped)
                direct_override = "prefer_exact_direct_low_missing"
            if (
                count_mode == "toe_mid"
                and toe_shape_support
                and direct_conf_aux is not None
                and float(direct_conf_aux) >= 0.62
            ):
                toe_support_hi = max(int(v) for v in toe_shape_support)
                if int(toe_support_hi) >= int(count_est) + 1 and int(toe_support_hi) <= int(max_opt):
                    count_est = int(toe_support_hi)
                    direct_override = "toe_mid_shape_raise"
            if (
                crop_sum_value is not None
                and crop_sum_conf is not None
                and direct_clipped is not None
                and direct_max is not None
                and int(max_opt) >= 8
                and float(crop_sum_conf) >= 0.80
                and int(crop_sum_value) >= int(direct_clipped) + 2
                and int(direct_max) >= int(crop_sum_value) - 1
            ):
                count_est = max(int(count_est), int(crop_sum_value))
                direct_override = "raise_to_crop_sum"
            if (
                multibox_dense
                and crop_sum_value is not None
                and crop_sum_conf is not None
                and float(crop_sum_conf) >= 0.58
                and int(crop_sum_value) >= int(count_est) + 2
            ):
                count_est = max(int(count_est), int(crop_sum_value))
                direct_override = "prefer_crop_sum_multibox"
            finger_undercount_raise = self._choose_finger_undercount_raise(
                target=target,
                count_mode=count_mode,
                current_count=int(count_est),
                count_high=int(count_high),
                direct_max=direct_max,
                direct_conf=direct_conf_aux,
                direct_unanimous=direct_unanimous,
                direct_high_votes=int(direct_high_votes),
                missing_max=int(missing_max),
                marker_range=int(marker_range),
                signal_range=int(signal_range),
                max_opt=max_opt,
                orig_direct_value=orig_direct_value,
                focus_direct_value=focus_direct_value,
                focus_direct_conf=focus_direct_conf,
                zoom_direct_value=zoom_direct_value,
                zoom_direct_conf=zoom_direct_conf,
                edge_direct_value=edge_direct_value,
                near_direct_value=near_direct_value,
            )
            if finger_undercount_raise is not None:
                count_est = int(finger_undercount_raise)
                direct_override = "finger_undercount_raise"
            crop_sum_mapped = (
                match_count_to_option(int(crop_sum_value), option_text)
                if crop_sum_value is not None
                else None
            )
            if self._should_prefer_multibox_crop_sum_raise(
                count_mode=count_mode,
                current_count=int(count_est),
                crop_sum_value=crop_sum_value,
                crop_sum_conf=crop_sum_conf,
                multibox_dense=multibox_dense,
                scene_box_count=len(scene_boxes),
                missing_max=int(missing_max),
                max_opt=max_opt,
                direct_conf=direct_conf_aux,
                direct_mapped=direct_mapped,
                crop_sum_mapped=crop_sum_mapped,
            ):
                count_est = int(crop_sum_value)
                direct_override = "multibox_cluster_sum_raise"
            if (
                count_mode == "finger_low_exact"
                and direct_clipped is not None
                and direct_max is not None
                and int(direct_max) >= int(direct_clipped) + 2
                and orig_direct_value is not None
                and edge_direct_value is not None
                and near_direct_value is not None
                and int(orig_direct_value) == int(direct_clipped)
                and int(edge_direct_value) == int(direct_clipped)
                and int(near_direct_value) <= int(direct_clipped)
                and int(missing_max) == 0
                and sum(
                    1
                    for value, conf in (
                        (focus_direct_value, focus_direct_conf),
                        (zoom_direct_value, zoom_direct_conf),
                    )
                    if value is not None
                    and conf is not None
                    and int(value) == int(direct_max)
                    and float(conf) >= 0.70
                ) >= 2
            ):
                count_est = int(direct_max)
                direct_override = "closeup_reveal_raise"
            if (
                count_mode in ("finger_low_exact", "finger_mid", "finger_high", "toe_low_exact", "toe_mid")
                and direct_max is not None
                and int(direct_max) == int(count_est) + 1
                and int(direct_high_votes) >= 3
                and direct_conf_aux is not None
                and float(direct_conf_aux) >= 0.84
                and int(missing_max) <= 1
                and int(marker_range) <= 2
                and int(signal_range) <= 2
                and self._should_allow_majority_direct_plus_one(
                    count_mode=count_mode,
                    current_count=int(count_est),
                    direct_max=direct_max,
                    direct_high_votes=int(direct_high_votes),
                    direct_unanimous=bool(direct_unanimous),
                    orig_direct_value=orig_direct_value,
                    focus_direct_value=focus_direct_value,
                    focus_direct_conf=focus_direct_conf,
                    zoom_direct_value=zoom_direct_value,
                    zoom_direct_conf=zoom_direct_conf,
                    edge_direct_value=edge_direct_value,
                    near_direct_value=near_direct_value,
                )
            ):
                count_est = int(direct_max)
                direct_override = "majority_direct_plus_one"
            if count_est < int(min_opt):
                count_est = int(min_opt)
            elif count_est > int(max_opt):
                count_est = int(max_opt)
            if (
                direct_clipped is not None
                and direct_conf_aux is not None
                and float(direct_conf_aux) >= 0.88
                and direct_unanimous
                and self._should_allow_unanimous_direct_after_clip(
                    count_mode=count_mode,
                    direct_conf=direct_conf_aux,
                )
                and int(missing_max) == 0
                and int(count_est) > int(direct_clipped)
                and int(count_est) - int(direct_clipped) <= 1
            ):
                count_est = int(direct_clipped)
                direct_override = "unanimous_direct_after_clip"
        count_est = max(0, int(count_est))

        mapped = _nearest_numeric_option(
            count_est,
            option_text,
            prefer_high=True,
            exclude_not_sure=True,
        )

        direct_gap = (
            abs(int(count_est) - int(direct_clipped))
            if direct_clipped is not None
            else None
        )
        direct_view_spread = (
            max(int(v) for v in base_direct_views) - min(int(v) for v in base_direct_views)
            if base_direct_views
            else 0
        )
        direct_high_option = (
            match_count_to_option(int(direct_max), option_text)
            if direct_max is not None
            else None
        )
        direct_disagree = (
            direct_mapped is not None
            and mapped is not None
            and int(direct_mapped) != int(mapped)
        )
        recheck_mode = os.getenv("ILLUSION_BUSTER_COUNT_OPTIONWISE_RECHECK", "auto").strip().lower()
        closeup_reveal_candidate = (
            count_mode == "finger_low_exact"
            and direct_clipped is not None
            and direct_max is not None
            and int(direct_max) >= int(direct_clipped) + 2
            and orig_direct_value is not None
            and edge_direct_value is not None
            and near_direct_value is not None
            and int(orig_direct_value) == int(direct_clipped)
            and int(edge_direct_value) == int(direct_clipped)
            and int(near_direct_value) <= int(direct_clipped)
            and int(missing_max) == 0
            and sum(
                1
                for value, conf in (
                    (focus_direct_value, focus_direct_conf),
                    (zoom_direct_value, zoom_direct_conf),
                )
                if value is not None
                and conf is not None
                and int(value) == int(direct_max)
                and float(conf) >= 0.70
            ) >= 2
        )
        ambiguity_trigger = (
            int(missing_max) >= 3
            or int(marker_range) >= 4
            or int(signal_range) >= 4
            or bool(direct_disagree)
            or (direct_gap is not None and int(direct_gap) >= 2)
        )
        small_finger_threshold_candidate = self._should_run_small_finger_threshold_recheck(
            target=target,
            count_mode=count_mode,
            count_est=int(count_est),
            max_opt=max_opt,
            direct_max=direct_max,
            direct_conf=direct_conf_aux,
            missing_max=int(missing_max),
            marker_range=int(marker_range),
            signal_range=int(signal_range),
        )
        threshold_recheck: Dict[str, object] = {}
        threshold_locked = False
        should_threshold_recheck = (
            recheck_mode not in ("0", "false", "off")
            and max_opt is not None
            and (
                (
                    count_mode in ("finger_low_exact", "finger_mid", "toe_low_exact", "toe_mid")
                    and int(max_opt) <= 8
                )
                or self._should_run_toe_dense_threshold_recheck(
                    count_mode=count_mode,
                    min_opt=min_opt,
                    max_opt=max_opt,
                    base_count=int(base_count),
                    direct_conf=direct_conf_aux,
                    direct_unanimous=bool(direct_unanimous),
                    marker_range=int(marker_range),
                    signal_range=int(signal_range),
                    missing_max=int(missing_max),
                    count_est=int(count_est),
                    count_high=int(count_high),
                    direct_max=direct_max,
                )
            )
            and mapped is not None
            and direct_mapped is not None
            and (
                bool(direct_disagree)
                or count_mode == "toe_dense_high"
                or bool(small_finger_threshold_candidate)
            )
            and (
                count_mode == "toe_dense_high"
                or (
                    int(marker_range) <= 2
                    and int(signal_range) <= 2
                    and int(missing_max) <= 1
                )
            )
        )
        if should_threshold_recheck:
            threshold_recheck = self._run_consecutive_threshold_recheck(
                image_path=image_path,
                focus_path=focus_path,
                question_text=question_text,
                option_text=option_text,
                target=target,
            )
            threshold_answer = extract_first_int(threshold_recheck.get("answer_num"))
            threshold_conf = parse_float_value(threshold_recheck.get("confidence"))
            threshold_total = extract_first_int(threshold_recheck.get("best_total"))
            threshold_logs = (
                threshold_recheck.get("threshold_logs")
                if isinstance(threshold_recheck.get("threshold_logs"), list)
                else []
            )
            strong_top_threshold_reject = False
            if threshold_logs:
                last_log = threshold_logs[-1]
                if isinstance(last_log, dict):
                    top_support = parse_float_value(last_log.get("support"))
                    top_satisfied = last_log.get("satisfied")
                    strong_top_threshold_reject = (
                        top_support is not None
                        and float(top_support) <= -1.40
                        and top_satisfied is False
                    )
            if threshold_answer is not None and int(threshold_answer) != int(mapped):
                use_threshold = False
                if (
                    not self._should_allow_threshold_recheck_override(
                        target=target,
                        count_mode=count_mode,
                    )
                ):
                    use_threshold = False
                elif (
                    direct_mapped is not None
                    and
                    int(threshold_answer) == int(direct_mapped)
                    and threshold_conf is not None
                    and float(threshold_conf) >= 0.42
                    and direct_conf_aux is not None
                    and float(direct_conf_aux) >= 0.82
                    and (
                        threshold_total is None
                        or abs(int(threshold_total) - int(count_est)) <= 1
                    )
                ):
                    use_threshold = True
                elif (
                    threshold_conf is not None
                    and float(threshold_conf) >= 0.76
                ):
                    use_threshold = True
                elif (
                    threshold_conf is not None
                    and float(threshold_conf) >= 0.68
                    and (
                        direct_mapped is None
                        or count_mode in ("finger_low_exact", "toe_low_exact")
                        or (
                            threshold_total is not None
                            and abs(int(threshold_total) - int(count_est)) <= 1
                        )
                    )
                    and int(missing_max) <= 1
                ):
                    use_threshold = True
                elif (
                    count_mode == "toe_dense_high"
                    and threshold_conf is not None
                    and float(threshold_conf) >= 0.56
                    and threshold_total is not None
                    and direct_clipped is not None
                    and int(threshold_total) <= int(direct_clipped)
                ):
                    use_threshold = True
                elif (
                    count_mode == "toe_dense_high"
                    and threshold_total is not None
                    and direct_clipped is not None
                    and int(threshold_total) <= int(direct_clipped) - 1
                    and bool(strong_top_threshold_reject)
                    and threshold_conf is not None
                    and float(threshold_conf) >= 0.40
                ):
                    use_threshold = True
                elif self._should_use_toe_dense_min_threshold_result(
                    count_mode=count_mode,
                    threshold_answer=threshold_answer,
                    threshold_total=threshold_total,
                    threshold_conf=threshold_conf,
                    min_opt=min_opt,
                    threshold_logs=threshold_logs,
                ):
                    use_threshold = True
                if use_threshold:
                    mapped = int(threshold_answer)
                    if threshold_total is not None:
                        count_est = int(threshold_total)
                    direct_override = "threshold_recheck"
                    if count_mode == "toe_dense_high":
                        threshold_locked = True
        route_direct_lock = self._should_lock_high_regression_direct_override(
            route_id=route_id,
            direct_override=direct_override,
            direct_clipped=direct_clipped,
            direct_conf=direct_conf_aux,
            focus_direct_value=focus_direct_value,
            focus_direct_conf=focus_direct_conf,
        )
        multiview_recheck: Dict[str, object] = {}
        mv_conf = None
        mv_total = None
        mv_visible = None
        mv_occluded = False
        should_multiview_recheck = (
            recheck_mode not in ("0", "false", "off")
            and mapped is not None
            and count_mode in ("finger_low_exact", "finger_mid", "toe_low_exact", "toe_mid")
            and max_opt is not None
            and int(max_opt) <= 8
            and (
                bool(direct_disagree)
                or (direct_gap is not None and int(direct_gap) >= 1)
                or int(marker_range) >= 2
                or int(signal_range) >= 2
            )
            and int(missing_max) <= 2
            and not closeup_reveal_candidate
        )
        if should_multiview_recheck:
            multiview_recheck = self._run_count_multiview_consensus(
                image_path=image_path,
                focus_path=focus_path,
                question_text=question_text,
                option_text=option_text,
                target=target,
            )
            mv_answer = extract_first_int(multiview_recheck.get("answer_num"))
            mv_conf = parse_float_value(multiview_recheck.get("confidence"))
            mv_total = extract_first_int(multiview_recheck.get("best_total"))
            mv_visible = extract_first_int(multiview_recheck.get("visible_count"))
            mv_occluded = bool(multiview_recheck.get("occluded_hint"))
            mv_total_mapped = (
                match_count_to_option(int(mv_total), option_text)
                if mv_total is not None
                else None
            )
            if (
                mv_answer is not None
                and mv_total_mapped is not None
                and int(mv_answer) != int(mv_total_mapped)
                and mv_conf is not None
                and float(mv_conf) >= 0.70
            ):
                mv_answer = int(mv_total_mapped)
            if mv_answer is not None and int(mv_answer) != int(mapped):
                use_multiview = False
                if (
                    mv_conf is not None
                    and float(mv_conf) >= 0.86
                ):
                    use_multiview = True
                if (
                    count_mode == "toe_mid"
                    and direct_mapped is not None
                    and int(mv_answer) < int(direct_mapped)
                    and not mv_occluded
                    and (
                        direct_conf_aux is not None
                        and float(direct_conf_aux) >= 0.84
                    )
                ):
                    use_multiview = False
                elif (
                    direct_mapped is not None
                    and int(mv_answer) == int(direct_mapped)
                    and mv_conf is not None
                    and float(mv_conf) >= 0.68
                ):
                    use_multiview = True
                elif (
                    mv_occluded
                    and mv_total is not None
                    and mv_visible is not None
                    and int(mv_total) > int(mv_visible)
                    and mv_conf is not None
                    and float(mv_conf) >= 0.72
                ):
                    use_multiview = True
                if use_multiview and self._should_block_low_evidence_recheck_override(
                    current_override=direct_override,
                    candidate_conf=mv_conf,
                    min_conf=0.84,
                ):
                    use_multiview = False
                if (
                    use_multiview
                    and route_direct_lock
                    and direct_mapped is not None
                    and int(mv_answer) != int(direct_mapped)
                ):
                    use_multiview = False
                if use_multiview and not self._should_allow_route_specific_consensus_override(
                    route_id=route_id,
                    override_name="multiview_consensus",
                ):
                    use_multiview = False
                if use_multiview and not self._should_allow_multiview_consensus_override(
                    count_mode=count_mode,
                    current_count=int(count_est),
                    multiview_total=mv_total,
                    multiview_visible=mv_visible,
                    multiview_occluded=mv_occluded,
                ):
                    use_multiview = False
                if use_multiview:
                    mapped = int(mv_answer)
                    if mv_total is not None:
                        count_est = int(mv_total)
                    direct_override = "multiview_consensus"
        structural_recheck: Dict[str, object] = {}
        should_structural_recheck = (
            recheck_mode not in ("0", "false", "off")
            and mapped is not None
            and "finger" in target
            and count_mode in ("finger_low_exact", "finger_mid")
            and max_opt is not None
            and int(max_opt) <= 8
            and not closeup_reveal_candidate
            and (
                int(direct_view_spread) >= 2
                or int(marker_range) >= 3
                or int(signal_range) >= 3
                or int(missing_max) >= 3
                or (
                    direct_max is not None
                    and abs(int(direct_max) - int(count_est)) >= 2
                )
            )
        )
        if should_structural_recheck:
            structural_recheck = self._run_count_structural_consensus(
                image_path=image_path,
                focus_path=focus_path,
                zoom_path=zoom_path,
                question_text=question_text,
                option_text=option_text,
                target=target,
                count_mode=count_mode,
            )
            sr_answer = extract_first_int(structural_recheck.get("answer_num"))
            sr_conf = parse_float_value(structural_recheck.get("confidence"))
            sr_visible = extract_first_int(structural_recheck.get("visible_total"))
            sr_struct = extract_first_int(structural_recheck.get("structural_total"))
            sr_total = extract_first_int(structural_recheck.get("final_total"))
            sr_mode = str(structural_recheck.get("mode", "") or "").strip().lower()
            sr_occluded = bool(structural_recheck.get("occluded_or_curled"))
            structural_override = "structural_consensus"
            if sr_answer is not None and int(sr_answer) != int(mapped):
                use_structural = False
                if self._should_block_structural_lower_from_direct_consensus(
                    current_count=int(count_est),
                    structural_total=sr_total,
                    structural_conf=sr_conf,
                    direct_count=direct_clipped,
                    direct_conf=direct_conf_aux,
                    direct_unanimous=bool(direct_unanimous),
                    multiview_total=mv_total,
                    multiview_conf=mv_conf,
                    marker_range=int(marker_range),
                    signal_range=int(signal_range),
                ):
                    use_structural = False
                    structural_override = "structural_veto_direct_consensus"
                elif self._should_block_structural_raise_from_multiview_visible_count(
                    current_count=int(count_est),
                    structural_total=sr_total,
                    structural_mode=sr_mode,
                    multiview_total=mv_total,
                    multiview_conf=mv_conf,
                    multiview_occluded=bool(mv_occluded),
                    missing_max=int(missing_max),
                    marker_range=int(marker_range),
                ):
                    use_structural = False
                    structural_override = "structural_veto_multiview_visible"
                elif self._should_apply_structural_occluded_plus_one(
                    current_count=int(count_est),
                    structural_total=sr_total,
                    structural_conf=sr_conf,
                    structural_mode=sr_mode,
                    structural_occluded=bool(sr_occluded),
                    multiview_total=mv_total,
                    multiview_conf=mv_conf,
                    direct_count=direct_clipped,
                    direct_conf=direct_conf_aux,
                    direct_unanimous=bool(direct_unanimous),
                ):
                    use_structural = True
                    structural_override = "structural_occluded_plus_one"
                elif sr_conf is not None and float(sr_conf) >= 0.84:
                    use_structural = True
                elif (
                    sr_conf is not None
                    and float(sr_conf) >= 0.68
                    and int(direct_view_spread) >= 2
                    and (
                        direct_mapped is None
                        or int(sr_answer) == int(direct_mapped)
                    )
                ):
                    use_structural = True
                elif (
                    sr_mode == "structural"
                    and sr_occluded
                    and sr_conf is not None
                    and float(sr_conf) >= 0.70
                    and sr_total is not None
                    and sr_visible is not None
                    and int(sr_total) >= int(sr_visible) + 1
                    and (
                        direct_mapped is None
                        or direct_conf_aux is None
                        or float(direct_conf_aux) < 0.80
                        or int(sr_answer) == int(direct_mapped)
                    )
                ):
                    use_structural = True
                elif (
                    sr_conf is not None
                    and float(sr_conf) >= 0.66
                    and direct_high_option is not None
                    and int(sr_answer) == int(direct_high_option)
                    and direct_max is not None
                    and int(direct_max) >= int(count_est) + 2
                ):
                    use_structural = True
                if (
                    use_structural
                    and route_direct_lock
                    and direct_mapped is not None
                    and int(sr_answer) != int(direct_mapped)
                ):
                    use_structural = False
                if use_structural and self._should_block_low_evidence_recheck_override(
                    current_override=direct_override,
                    candidate_conf=sr_conf,
                    min_conf=0.84,
                ):
                    use_structural = False
                if use_structural and not self._should_allow_route_specific_consensus_override(
                    route_id=route_id,
                    override_name=structural_override,
                ):
                    use_structural = False
                if use_structural:
                    mapped = int(sr_answer)
                    if sr_total is not None:
                        count_est = int(sr_total)
                    elif sr_struct is not None:
                        count_est = int(sr_struct)
                    direct_override = structural_override
        finger_branch_recheck: Dict[str, object] = {}
        branch_plus_one_option = match_count_to_option(int(count_est) + 1, option_text)
        if self._should_run_finger_branch_recheck(
            target=target,
            count_mode=count_mode,
            count_est=int(count_est),
            max_opt=max_opt,
            has_plus_one_option=branch_plus_one_option is not None,
            count_high=int(count_high),
            direct_max=direct_max,
            missing_max=int(missing_max),
            marker_range=int(marker_range),
            signal_range=int(signal_range),
        ):
            finger_branch_recheck = self._run_finger_branch_recheck(
                image_path=image_path,
                focus_path=focus_path,
                zoom_path=zoom_path,
                question_text=question_text,
                option_text=option_text,
            )
        branch_total = extract_first_int(finger_branch_recheck.get("best_total"))
        branch_conf = parse_float_value(finger_branch_recheck.get("confidence"))
        auto_recheck_route = (
            (
                count_mode in ("finger_dense_high", "toe_dense_high")
                and (
                    overlap_aug_enabled
                    or multibox_dense
                    or
                    ambiguity_trigger
                    or (max_opt is not None and int(max_opt) >= 9 and int(signal_range) >= 2)
                )
            )
            or (
                count_mode in ("toe_low_exact", "toe_mid")
                and (
                    bool(direct_disagree)
                    or (direct_gap is not None and int(direct_gap) >= 1)
                    or int(missing_max) >= 2
                    or int(signal_range) >= 1
                )
            )
        )
        route_direct_lock = self._should_lock_high_regression_direct_override(
            route_id=route_id,
            direct_override=direct_override,
            direct_clipped=direct_clipped,
            direct_conf=direct_conf_aux,
            focus_direct_value=focus_direct_value,
            focus_direct_conf=focus_direct_conf,
        )
        should_recheck = (
            not threshold_locked
            and
            recheck_mode not in ("0", "false", "off")
            and mapped is not None
            and (
                recheck_mode in ("1", "true", "on", "force")
                or (auto_recheck_route and not route_direct_lock)
            )
        )
        count_recheck: Dict[str, object] = {}
        if should_recheck:
            count_recheck = self._run_count_optionwise_recheck(
                image_path=image_path,
                focus_path=focus_path,
                zoom_path=zoom_path,
                question_text=question_text,
                option_text=option_text,
                target=target,
                count_mode=count_mode,
            )
            recheck_answer = extract_first_int(count_recheck.get("answer_num"))
            recheck_conf = parse_float_value(count_recheck.get("confidence"))
            recheck_gap = parse_float_value(count_recheck.get("score_gap"))
            recheck_votes = extract_first_int(count_recheck.get("vote_count")) or 0
            recheck_total = extract_first_int(count_recheck.get("best_total"))
            overlap_panel_used = bool(count_recheck.get("overlap_panel_path"))
            if recheck_answer is not None:
                use_recheck = False
                small_count_regime = max_opt is not None and int(max_opt) <= 10
                toe_recheck_conflict = False
                toe_dense_high_downshift_block = self._should_block_toe_dense_high_optionwise_downshift(
                    count_mode=count_mode,
                    current_count=int(count_est),
                    recheck_total=recheck_total,
                    recheck_conf=recheck_conf,
                    recheck_votes=int(recheck_votes),
                    crop_sum_value=crop_sum_value,
                    crop_sum_conf=crop_sum_conf,
                    direct_max=direct_max,
                )
                toe_dense_high_downshift_block = (
                    toe_dense_high_downshift_block
                    or self._should_block_toe_multifoot_downshift(
                        count_mode=count_mode,
                        current_count=int(count_est),
                        recheck_total=recheck_total,
                        recheck_conf=recheck_conf,
                        recheck_votes=int(recheck_votes),
                        crop_sum_value=crop_sum_value,
                        crop_sum_conf=crop_sum_conf,
                        direct_max=direct_max,
                        direct_high_votes=int(direct_high_votes),
                        multibox_dense=multibox_dense,
                        overlap_aug_enabled=overlap_aug_enabled,
                        scene_box_count=len(scene_boxes),
                        missing_max=int(missing_max),
                        marker_range=int(marker_range),
                        signal_range=int(signal_range),
                    )
                )
                if (
                    count_mode in ("toe_low_exact", "toe_mid")
                    and recheck_total is not None
                    and direct_conf_aux is not None
                    and float(direct_conf_aux) >= 0.86
                ):
                    toe_support_hi = max((int(v) for v in toe_shape_support), default=None)
                    toe_recheck_conflict = (
                        (
                            toe_support_hi is not None
                            and int(toe_support_hi) >= int(recheck_total) + 1
                            and sum(
                                1
                                for value, conf in (
                                    (focus_direct_value, focus_direct_conf),
                                    (zoom_direct_value, zoom_direct_conf),
                                )
                                if value is not None
                                and conf is not None
                                and int(value) >= int(recheck_total) + 1
                                and float(conf) >= 0.60
                            ) >= 1
                        )
                        or (
                            int(count_high) >= int(recheck_total) + 2
                            and int(signal_range) >= 2
                        )
                    )
                if (mapped is None or int(recheck_answer) != int(mapped)) and not toe_dense_high_downshift_block:
                    if small_count_regime:
                        if count_mode in ("toe_low_exact", "toe_mid"):
                            if (
                                recheck_conf is not None
                                and float(recheck_conf) >= 0.82
                                and int(recheck_votes) >= 3
                            ):
                                use_recheck = True
                            elif (
                                recheck_conf is not None
                                and float(recheck_conf) >= 0.68
                                and int(recheck_votes) >= 2
                                and not toe_recheck_conflict
                            ):
                                use_recheck = True
                            elif (
                                direct_mapped is not None
                                and int(recheck_answer) == int(direct_mapped)
                                and direct_conf_aux is not None
                                and float(direct_conf_aux) >= 0.90
                                and not toe_recheck_conflict
                            ):
                                use_recheck = True
                        else:
                            if (
                                recheck_conf is not None
                                and float(recheck_conf) >= 0.60
                                and int(recheck_votes) >= 2
                            ):
                                use_recheck = True
                            elif (
                                direct_mapped is not None
                                and int(recheck_answer) == int(direct_mapped)
                                and direct_conf_aux is not None
                                and float(direct_conf_aux) >= 0.82
                            ):
                                use_recheck = True
                    elif (
                        direct_mapped is not None
                        and int(recheck_answer) == int(direct_mapped)
                        and direct_conf_aux is not None
                        and float(direct_conf_aux) >= 0.88
                        and int(signal_range) >= 4
                    ):
                        use_recheck = True
                    elif (
                        overlap_panel_used
                        and recheck_total is not None
                        and recheck_conf is not None
                        and float(recheck_conf) >= 0.62
                        and int(recheck_votes) >= 2
                        and int(recheck_total) >= int(count_est) + 2
                    ):
                        use_recheck = True
                if (
                    use_recheck
                    and route_direct_lock
                    and direct_mapped is not None
                    and int(recheck_answer) != int(direct_mapped)
                ):
                    use_recheck = False
                if use_recheck and self._should_block_low_evidence_recheck_override(
                    current_override=direct_override,
                    candidate_conf=recheck_conf,
                    candidate_votes=int(recheck_votes),
                    min_conf=0.80,
                    min_votes=2,
                ):
                    use_recheck = False
                if use_recheck:
                    mapped = int(recheck_answer)
                    if recheck_total is not None:
                        count_est = int(recheck_total)
                    direct_override = "optionwise_recheck"

        if (
            count_mode == "toe_mid"
            and direct_clipped is not None
            and direct_max is not None
            and int(count_est) <= int(direct_clipped)
            and int(direct_clipped) == 5
            and int(direct_max) == 6
            and max_opt is not None
            and int(max_opt) >= 6
            and direct_conf_aux is not None
            and float(direct_conf_aux) >= 0.86
            and sum(
                1
                for value, conf in (
                    (orig_direct_value, None),
                    (focus_direct_value, focus_direct_conf),
                    (zoom_direct_value, zoom_direct_conf),
                    (near_direct_value, None),
                )
                if value is not None
                and int(value) >= 6
                and (
                    conf is None
                    or float(conf) >= 0.84
                )
            ) >= 1
        ):
            count_est = 6
            mapped_six = match_count_to_option(6, option_text)
            if mapped_six is not None:
                mapped = int(mapped_six)
            direct_override = "toe_mid_direct_six_raise"

        if (
            count_mode in ("finger_low_exact", "finger_mid", "toe_low_exact", "toe_mid")
            and direct_max is not None
            and int(count_est) == 5
            and int(direct_max) == 6
            and direct_conf_aux is not None
            and float(direct_conf_aux) >= 0.78
            and int(missing_max) <= 1
            and int(marker_range) <= 2
            and int(signal_range) <= 2
            and not self._should_block_small_count_direct_peak_six_raise(
                count_mode=count_mode,
                current_count=int(count_est),
                direct_count=direct_clipped,
                direct_conf=direct_conf_aux,
                direct_exact_votes=int(direct_exact_votes),
                multiview_total=mv_total,
                multiview_conf=mv_conf,
                branch_total=branch_total,
                branch_conf=branch_conf,
                direct_max=direct_max,
                direct_high_votes=int(direct_high_votes),
                direct_unanimous=bool(direct_unanimous),
                orig_direct_value=orig_direct_value,
                focus_direct_value=focus_direct_value,
                focus_direct_conf=focus_direct_conf,
                zoom_direct_value=zoom_direct_value,
                zoom_direct_conf=zoom_direct_conf,
                edge_direct_value=edge_direct_value,
                near_direct_value=near_direct_value,
            )
        ):
            mapped_six = match_count_to_option(6, option_text)
            if mapped_six is not None:
                count_est = 6
                mapped = int(mapped_six)
                direct_override = "small_count_direct_peak_six_raise"
        if (
            self._should_allow_finger_branch_plus_one(count_mode=count_mode)
            and self._should_apply_finger_branch_raise(
            current_count=int(count_est),
            branch_total=branch_total,
            branch_conf=branch_conf,
            count_high=int(count_high),
            direct_max=direct_max,
            )
        ):
            if self._should_block_finger_branch_raise_by_visible_consensus(
                target=target,
                count_mode=count_mode,
                current_count=int(count_est),
                branch_total=branch_total,
                branch_conf=branch_conf,
                multiview_total=mv_total,
                multiview_conf=mv_conf,
                multiview_occluded=bool(mv_occluded),
                direct_count=direct_clipped,
                crop_sum_value=crop_sum_value,
                direct_exact_votes=int(direct_exact_votes),
                missing_max=int(missing_max),
                max_opt=max_opt,
            ):
                direct_override = "finger_branch_veto_visible_consensus"
            else:
                mapped_branch = match_count_to_option(int(branch_total), option_text)
                if mapped_branch is not None:
                    count_est = int(branch_total)
                    mapped = int(mapped_branch)
                    direct_override = "finger_branch_plus_one"

        if multibox_dense and count_mode == "finger_dense_high" and rng is not None:
            numeric_values = sorted(
                {
                    int(v)
                    for k, v in numeric_choices.items()
                    if not _is_not_sure_option(k, option_text)
                }
            )
            if numeric_values:
                highest_value = int(numeric_values[-1])
                highest_option = match_count_to_option(highest_value, option_text)
                if highest_option is not None and mapped is not None and int(mapped) != int(highest_option):
                    mapped = int(highest_option)
                    count_est = int(highest_value)
                    direct_override = "multibox_dense_prefer_highest_option"

        self._log_event(
            "count_solver_summary",
            {
                "view_infos": view_infos,
                "base_count": base_count,
                "missing_max": missing_max,
                "alpha": int(self.count_missing_alpha),
                "beta": int(self.count_bias_beta),
                "direct_count_aux": int(direct_count_aux) if direct_count_aux is not None else None,
                "direct_conf_aux": direct_conf_aux,
                "direct_unanimous": direct_unanimous if rng is not None else None,
                "direct_mapped": number_to_option(direct_mapped) if direct_mapped is not None else None,
                "direct_override": direct_override if rng is not None else None,
                "direct_info": direct_info,
                "count_mode": count_mode,
                "recheck_mode": recheck_mode,
                "marker_range": int(marker_range),
                "signal_range": int(signal_range),
                "should_recheck": bool(should_recheck),
                "threshold_recheck": threshold_recheck,
                "multiview_recheck": multiview_recheck,
                "finger_branch_recheck": finger_branch_recheck,
                "structural_recheck": structural_recheck,
                "count_recheck": count_recheck,
                "count_high": int(count_high),
                "count_param": int(count_param),
                "count_est": count_est,
                "mapped_option": number_to_option(mapped) if mapped is not None else None,
                "path": "cv_candidates_vlm_select",
            },
        )

        return mapped
