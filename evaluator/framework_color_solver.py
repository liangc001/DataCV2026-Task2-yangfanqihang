from __future__ import annotations

import colorsys
import json
import math
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from .constants import *
from .image_utils import *
from .parsing import *


class FrameworkColorSolverMixin:
    """Color-arrow specialized solver."""

    @staticmethod
    def _should_allow_chroma_generic_fallback(
        *,
        orig_rgb_dist: Optional[float],
        orig_rgb_dist_tiny: Optional[float],
        hue_diff: Optional[float],
        sat_diff: Optional[float],
        val_diff: Optional[float],
    ) -> bool:
        """Detect near-uniform same-color cases that VLM panels still over-separate."""
        if (
            orig_rgb_dist is None
            or orig_rgb_dist_tiny is None
            or hue_diff is None
            or sat_diff is None
            or val_diff is None
        ):
            return False
        return (
            orig_rgb_dist <= 28.0
            and orig_rgb_dist_tiny <= 24.0
            and hue_diff <= 8.0
            and sat_diff <= 0.005
            and val_diff <= 0.07
        )

    @staticmethod
    def _should_block_ab_yes_fallback_on_valid_diff(
        *,
        valid_rgb_dist: Optional[float],
        valid_gray_diff: Optional[float],
        valid_sat_diff: Optional[float],
        valid_hue_diff: Optional[float],
    ) -> bool:
        """Block generic YES fallback when validated-channel difference evidence is very strong."""
        if valid_rgb_dist is None:
            return False
        gray_gap = float(valid_gray_diff) if valid_gray_diff is not None else 0.0
        sat_gap = float(valid_sat_diff) if valid_sat_diff is not None else 0.0
        hue_gap = float(valid_hue_diff) if valid_hue_diff is not None else 0.0
        return bool(
            float(valid_rgb_dist) >= 120.0
            or (float(valid_rgb_dist) >= 95.0 and gray_gap >= 14.0)
            or (float(valid_rgb_dist) >= 85.0 and sat_gap >= 0.16 and hue_gap >= 14.0)
        )

    @staticmethod
    def _should_accept_ab_retry_letter(
        *,
        retry_option: int,
        best_opt: Optional[int],
        best_weight: float,
        second_weight: float,
        votes: List[int],
    ) -> bool:
        """Gate retry-letter overrides to avoid unstable same/different flips."""
        if best_opt is None:
            return True
        if int(retry_option) == int(best_opt):
            return True
        if not votes:
            return True
        supporting_votes = sum(1 for vote in votes if int(vote) == int(best_opt))
        unanimous_best = supporting_votes == len(votes)
        margin = float(best_weight) - float(second_weight)
        if unanimous_best:
            return False
        if supporting_votes >= max(2, len(votes) - 1) and margin >= 1.15:
            return False
        return True

    @staticmethod
    def _color_arrow_sample_shift(
        source_points: List[Dict],
        target_points: List[Dict],
    ) -> Tuple[float, float]:
        """Measure mean/max coordinate shift between two labeled point sets."""
        source = {
            str(point.get("label", "")).upper().strip(): point
            for point in (source_points or [])
            if point.get("label") is not None
        }
        target = {
            str(point.get("label", "")).upper().strip(): point
            for point in (target_points or [])
            if point.get("label") is not None
        }
        dists: List[float] = []
        for label, source_point in source.items():
            target_point = target.get(label)
            if not target_point:
                continue
            try:
                dx = float(source_point.get("x")) - float(target_point.get("x"))
                dy = float(source_point.get("y")) - float(target_point.get("y"))
            except Exception:
                continue
            dists.append(math.sqrt(dx * dx + dy * dy))
        if not dists:
            return 0.0, 0.0
        return float(sum(dists) / len(dists)), float(max(dists))

    @staticmethod
    def _rgb_to_hsv_tuple(rgb: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        if rgb is None:
            return None
        r, g, b = [max(0.0, min(255.0, float(v))) / 255.0 for v in rgb]
        return colorsys.rgb_to_hsv(r, g, b)

    def _run_color_arrow_channel(
        self,
        image_path: str,
        question_text: str,
        option_text: str,
        yn_map: Dict[str, int],
        a_samples: List[Dict],
        b_samples: List[Dict],
        *,
        channel_tag: str,
        experimental: bool = False,
    ) -> Optional[Dict[str, object]]:
        """Evaluate one A/B sample channel and return its decision with metrics."""
        marked_points = []
        for i, point in enumerate(a_samples, start=1):
            marked_points.append({"x": point.get("x"), "y": point.get("y"), "label": f"A{i}", "color": (255, 90, 90)})
        for i, point in enumerate(b_samples, start=1):
            marked_points.append({"x": point.get("x"), "y": point.get("y"), "label": f"B{i}", "color": (90, 180, 255)})

        gray_only_path = self._temp_image_path(image_path, f"ab_gray_only_{channel_tag}")
        generate_grayscale_image(image_path, gray_only_path)
        defocus_path = self._temp_image_path(image_path, f"ab_defocus_{channel_tag}")
        generate_myopia_view(image_path, defocus_path, scale=0.45, blur_radius=1.0)
        defocus_gray_path = self._temp_image_path(image_path, f"ab_defocus_gray_{channel_tag}")
        generate_grayscale_image(defocus_path, defocus_gray_path)
        hue_path = self._temp_image_path(image_path, f"ab_hue_{channel_tag}")
        generate_hue_map_image(image_path, hue_path)

        orig_marked_path = self._temp_image_path(image_path, f"ab_marked_orig_{channel_tag}")
        gray_marked_path = self._temp_image_path(image_path, f"ab_marked_gray_{channel_tag}")
        defocus_marked_path = self._temp_image_path(image_path, f"ab_marked_defocus_{channel_tag}")
        defocus_gray_marked_path = self._temp_image_path(image_path, f"ab_marked_defocus_gray_{channel_tag}")
        hue_marked_path = self._temp_image_path(image_path, f"ab_marked_hue_{channel_tag}")
        draw_labeled_points(image_path, marked_points, orig_marked_path)
        draw_labeled_points(gray_only_path, marked_points, gray_marked_path)
        draw_labeled_points(defocus_path, marked_points, defocus_marked_path)
        draw_labeled_points(defocus_gray_path, marked_points, defocus_gray_marked_path)
        draw_labeled_points(hue_path, marked_points, hue_marked_path)

        panel_main = self._temp_image_path(image_path, f"ab_panel_main_{channel_tag}")
        panel_defocus = self._temp_image_path(image_path, f"ab_panel_defocus_{channel_tag}")
        panel_hue = self._temp_image_path(image_path, f"ab_panel_hue_{channel_tag}")
        create_side_by_side_panel(
            orig_marked_path,
            gray_marked_path,
            panel_main,
            left_label="Original (A/B marked)",
            right_label="Grayscale (A/B marked)",
        )
        create_side_by_side_panel(
            defocus_marked_path,
            defocus_gray_marked_path,
            panel_defocus,
            left_label="Defocus (A/B marked)",
            right_label="Defocus Grayscale",
        )
        create_side_by_side_panel(
            orig_marked_path,
            hue_marked_path,
            panel_hue,
            left_label="Original (A/B marked)",
            right_label="Hue Map (A/B marked)",
        )

        patch_panel_small = None
        patch_panel_large = None
        if Image is not None:
            try:
                with Image.open(image_path) as image_obj:
                    min_side = min(image_obj.size)
            except Exception:
                min_side = 0
            if min_side > 0:
                patch_small = max(56, int(round(min_side * 0.12)))
                patch_large = max(patch_small + 16, int(round(min_side * 0.18)))
                patch_panel_small = self._temp_image_path(image_path, f"ab_patch_small_{channel_tag}")
                patch_panel_large = self._temp_image_path(image_path, f"ab_patch_large_{channel_tag}")
                patch_panel_small = create_labeled_patch_grid_panel(
                    image_path,
                    a_samples,
                    b_samples,
                    patch_panel_small,
                    top_label="A local patches",
                    bottom_label="B local patches",
                    crop_size_px=patch_small,
                    target_patch_px=128,
                )
                patch_panel_large = create_labeled_patch_grid_panel(
                    image_path,
                    a_samples,
                    b_samples,
                    patch_panel_large,
                    top_label="A broader context",
                    bottom_label="B broader context",
                    crop_size_px=patch_large,
                    target_patch_px=128,
                )

        gray_a_tiny = sample_grayscale_mean_multi(gray_only_path, a_samples, patch_ratio=0.006)
        gray_b_tiny = sample_grayscale_mean_multi(gray_only_path, b_samples, patch_ratio=0.006)
        rgb_a_tiny = sample_rgb_mean_multi(image_path, a_samples, patch_ratio=0.006)
        rgb_b_tiny = sample_rgb_mean_multi(image_path, b_samples, patch_ratio=0.006)
        gray_a = sample_grayscale_mean_multi(gray_only_path, a_samples, patch_ratio=0.015)
        gray_b = sample_grayscale_mean_multi(gray_only_path, b_samples, patch_ratio=0.015)
        rgb_a = sample_rgb_mean_multi(image_path, a_samples, patch_ratio=0.015)
        rgb_b = sample_rgb_mean_multi(image_path, b_samples, patch_ratio=0.015)
        rgb_dist_scales: List[float] = []
        gray_diff_scales: List[float] = []
        for patch_ratio in (0.012, 0.020, 0.032):
            rgb_a_scale = sample_rgb_mean_multi(image_path, a_samples, patch_ratio=patch_ratio)
            rgb_b_scale = sample_rgb_mean_multi(image_path, b_samples, patch_ratio=patch_ratio)
            if rgb_a_scale is not None and rgb_b_scale is not None:
                rgb_dist_scales.append(
                    math.sqrt(
                        (rgb_a_scale[0] - rgb_b_scale[0]) ** 2
                        + (rgb_a_scale[1] - rgb_b_scale[1]) ** 2
                        + (rgb_a_scale[2] - rgb_b_scale[2]) ** 2
                    )
                )
            gray_a_scale = sample_grayscale_mean_multi(gray_only_path, a_samples, patch_ratio=patch_ratio)
            gray_b_scale = sample_grayscale_mean_multi(gray_only_path, b_samples, patch_ratio=patch_ratio)
            if gray_a_scale is not None and gray_b_scale is not None:
                gray_diff_scales.append(abs(gray_a_scale - gray_b_scale))

        gray_diff = None
        gray_diff_tiny = None
        rgb_dist = None
        rgb_dist_tiny = None
        diff_hint = ""
        if experimental and gray_a_tiny is not None and gray_b_tiny is not None:
            gray_diff_tiny = abs(gray_a_tiny - gray_b_tiny)
            diff_hint = f"\nTiny-patch grayscale difference: {gray_diff_tiny:.2f}\n"
        if experimental and rgb_a_tiny is not None and rgb_b_tiny is not None:
            rgb_dist_tiny = math.sqrt(
                (rgb_a_tiny[0] - rgb_b_tiny[0]) ** 2
                + (rgb_a_tiny[1] - rgb_b_tiny[1]) ** 2
                + (rgb_a_tiny[2] - rgb_b_tiny[2]) ** 2
            )
            diff_hint += (
                f"Tiny-patch RGB near A: ({rgb_a_tiny[0]:.1f}, {rgb_a_tiny[1]:.1f}, {rgb_a_tiny[2]:.1f})\n"
                f"Tiny-patch RGB near B: ({rgb_b_tiny[0]:.1f}, {rgb_b_tiny[1]:.1f}, {rgb_b_tiny[2]:.1f})\n"
                f"Tiny-patch RGB distance: {rgb_dist_tiny:.2f}\n"
            )
        if gray_a is not None and gray_b is not None:
            gray_diff = abs(gray_a - gray_b)
            tendency = "similar" if gray_diff <= 8.0 else "different"
            diff_hint += (
                f"Numeric grayscale near A: {gray_a:.2f}\n"
                f"Numeric grayscale near B: {gray_b:.2f}\n"
                f"Absolute difference: {gray_diff:.2f} ({tendency})\n"
            )
        if rgb_a is not None and rgb_b is not None:
            rgb_dist = math.sqrt(
                (rgb_a[0] - rgb_b[0]) ** 2 + (rgb_a[1] - rgb_b[1]) ** 2 + (rgb_a[2] - rgb_b[2]) ** 2
            )
            diff_hint += (
                f"RGB near A: ({rgb_a[0]:.1f}, {rgb_a[1]:.1f}, {rgb_a[2]:.1f})\n"
                f"RGB near B: ({rgb_b[0]:.1f}, {rgb_b[1]:.1f}, {rgb_b[2]:.1f})\n"
                f"RGB distance: {rgb_dist:.2f}\n"
            )
        if gray_diff_scales:
            diff_hint += f"Grayscale diffs across patch scales: {[round(v, 2) for v in gray_diff_scales]}\n"
        if rgb_dist_scales:
            diff_hint += f"RGB distances across patch scales: {[round(v, 2) for v in rgb_dist_scales]}\n"

        decision_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "A/B points are already marked on the two panels.\n"
            "Decide whether region A and region B are the same color under true reflectance.\n"
            "Return strict JSON only: "
            "{\"final_option\":\"A|B|C|D\", \"same_color\": <true/false>, \"confidence\": <0-1>}"
        )
        patch_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "This panel shows local patches sampled from region A and region B.\n"
            "Compare the central surface color of the A patches and B patches.\n"
            "Ignore the arrow pixels, thin borders, and background gradients near the crop edges.\n"
            "Return strict JSON only: "
            "{\"final_option\":\"A|B|C|D\", \"same_color\": <true/false>, \"confidence\": <0-1>}"
        )

        votes: List[int] = []
        vote_weights: List[float] = []
        panel_specs = [
            ("main", panel_main, decision_prompt + diff_hint, 1.00),
            ("defocus", panel_defocus, decision_prompt + diff_hint, 0.85),
            ("hue", panel_hue, decision_prompt + diff_hint, 1.05),
        ]
        if patch_panel_small:
            panel_specs.append(("patch_small", patch_panel_small, patch_prompt + "\n\n" + diff_hint, 1.20))
        if patch_panel_large:
            panel_specs.append(("patch_large", patch_panel_large, patch_prompt + "\n\n" + diff_hint, 1.10))

        for tag, panel_path, prompt_text, weight_scale in panel_specs:
            obj2, raw2 = self._chat_json(
                image_path=panel_path,
                prompt=prompt_text,
                system_prompt="You are a strict color-equivalence judge. Output JSON only.",
                max_tokens=200,
                temperature=0.0,
                tag=f"ab_decide_{channel_tag}_{tag}",
            )
            conf_val = parse_float_value(obj2.get("confidence"))
            if conf_val is None:
                conf_val = 0.5
            conf_val = max(0.0, min(1.0, conf_val))

            letter = self._extract_option_from_obj_or_text(obj2, raw2)
            vote = OPTION_TO_NUMBER.get(letter) if letter in OPTION_TO_NUMBER else None
            if vote is None:
                same_flag = parse_bool_value(obj2.get("same_color"))
                if same_flag is not None:
                    vote = yn_map["yes"] if same_flag else yn_map["no"]
            if vote is None:
                lower = raw2.lower()
                if "different" in lower or "not same" in lower:
                    vote = yn_map["no"]
                elif "same" in lower or "identical" in lower:
                    vote = yn_map["yes"]

            if vote is not None:
                votes.append(vote)
                vote_weights.append(conf_val * weight_scale)

        if not votes:
            return None

        weight_by_option: Dict[int, float] = {}
        for vote, weight in zip(votes, vote_weights):
            weight_by_option[vote] = weight_by_option.get(vote, 0.0) + max(0.05, weight)

        median_rgb_dist = None
        if rgb_dist_scales:
            rgb_sorted = sorted(float(v) for v in rgb_dist_scales)
            median_rgb_dist = rgb_sorted[len(rgb_sorted) // 2]
        median_gray_diff = None
        if gray_diff_scales:
            gray_sorted = sorted(float(v) for v in gray_diff_scales)
            median_gray_diff = gray_sorted[len(gray_sorted) // 2]

        if rgb_dist is not None and rgb_dist >= 40.0:
            weight_by_option[yn_map["no"]] = weight_by_option.get(yn_map["no"], 0.0) + 0.35
        elif rgb_dist is not None and rgb_dist <= 10.0 and gray_diff is not None and gray_diff <= 8.0:
            weight_by_option[yn_map["yes"]] = weight_by_option.get(yn_map["yes"], 0.0) + 0.25
        if median_rgb_dist is not None and median_rgb_dist >= 32.0:
            weight_by_option[yn_map["no"]] = weight_by_option.get(yn_map["no"], 0.0) + 0.40
        elif (
            median_rgb_dist is not None
            and median_rgb_dist <= 12.0
            and median_gray_diff is not None
            and median_gray_diff <= 10.0
        ):
            weight_by_option[yn_map["yes"]] = weight_by_option.get(yn_map["yes"], 0.0) + 0.30

        ranked = sorted(weight_by_option.items(), key=lambda kv: kv[1], reverse=True)
        best_opt, best_weight = ranked[0]
        second_weight = ranked[1][1] if len(ranked) > 1 else 0.0

        adjud_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            f"Votes by panels (numeric option ids): {votes}\n"
            f"Weighted scores by option id: {weight_by_option}\n"
            f"Gray difference: {gray_diff}\n"
            f"RGB distance: {rgb_dist}\n\n"
            f"Multi-scale grayscale diffs: {gray_diff_scales}\n"
            f"Multi-scale RGB distances: {rgb_dist_scales}\n\n"
            "Important cue: high RGB distance (>40) often means physically different colors even if brightness is similar.\n"
            "Return strict JSON only: {\"final_option\":\"A|B|C|D\", \"confidence\": <0-1>}"
        )
        obj_final, raw_final = self._chat_json(
            image_path=panel_hue,
            prompt=adjud_prompt,
            system_prompt="You are a strict final color judge. Output JSON only.",
            max_tokens=140,
            temperature=0.0,
            tag=f"ab_final_judge_{channel_tag}",
        )

        final_letter = self._extract_option_from_obj_or_text(obj_final, raw_final)
        answer_num = OPTION_TO_NUMBER.get(final_letter) if final_letter in OPTION_TO_NUMBER else None
        final_confidence = parse_float_value(obj_final.get("confidence"))
        unanimous_best = bool(votes) and all(int(vote) == int(best_opt) for vote in votes)
        strong_consensus = unanimous_best or float(best_weight) >= float(second_weight) + 1.2
        if experimental and answer_num is not None and int(answer_num) != int(best_opt) and strong_consensus:
            answer_num = int(best_opt)
        if answer_num is None:
            raw_retry = self._chat(
                image_path=panel_hue,
                prompt=(
                    f"{question_text.strip()}\n{option_text.strip()}\n\n"
                    "Answer with the single option letter only (A/B/C)."
                ),
                system_prompt="You are a strict grader. Output a single letter only.",
                max_tokens=10,
                temperature=0.0,
                tag=f"ab_final_retry_letter_{channel_tag}",
            )
            retry_letter = extract_option_letter(raw_retry)
            retry_num = OPTION_TO_NUMBER.get(retry_letter) if retry_letter in OPTION_TO_NUMBER else None
            if retry_num is not None:
                if self._should_accept_ab_retry_letter(
                    retry_option=int(retry_num),
                    best_opt=int(best_opt),
                    best_weight=float(best_weight),
                    second_weight=float(second_weight),
                    votes=votes,
                ):
                    answer_num = int(retry_num)
                else:
                    answer_num = int(best_opt)
            elif strong_consensus:
                answer_num = int(best_opt)

        hsv_a = self._rgb_to_hsv_tuple(rgb_a)
        hsv_b = self._rgb_to_hsv_tuple(rgb_b)
        hue_diff = None
        sat_diff = None
        val_diff = None
        if hsv_a is not None and hsv_b is not None:
            hue_diff = min(abs(hsv_a[0] - hsv_b[0]), 1.0 - abs(hsv_a[0] - hsv_b[0])) * 360.0
            sat_diff = abs(hsv_a[1] - hsv_b[1])
            val_diff = abs(hsv_a[2] - hsv_b[2])

        return {
            "answer_num": answer_num,
            "votes": votes,
            "weight_by_option": weight_by_option,
            "best_opt": best_opt,
            "best_weight": best_weight,
            "second_weight": second_weight,
            "gray_diff": gray_diff,
            "gray_diff_tiny": gray_diff_tiny,
            "rgb_dist": rgb_dist,
            "rgb_dist_tiny": rgb_dist_tiny,
            "gray_diff_scales": gray_diff_scales,
            "rgb_dist_scales": rgb_dist_scales,
            "median_gray_diff": median_gray_diff,
            "median_rgb_dist": median_rgb_dist,
            "rgb_a": rgb_a,
            "rgb_b": rgb_b,
            "hue_diff": hue_diff,
            "sat_diff": sat_diff,
            "val_diff": val_diff,
            "final_confidence": final_confidence,
        }

    def _solve_color_arrow_ab_question(
        self, image_path: str, question_text: str, option_text: str
    ) -> Optional[int]:
        q = self._normalized_question(question_text)
        if "are the areas pointed to by arrows a and b the same color" not in q:
            return None

        yn_map = map_yes_no_options(option_text)
        if "yes" not in yn_map or "no" not in yn_map:
            return None
        experimental = os.getenv("ILLUSION_BUSTER_COLOR_EXPERIMENTAL", "0").strip() == "1"

        locate_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Arrows A and B point to two regions. We need sample points INSIDE the target regions (not on the arrow pixels).\n"
            "Return 2-3 sample points per label, using labels A1/A2/A3 and B1/B2/B3.\n"
            "IMPORTANT: output coordinates normalized to this image (0-1), not pixels.\n"
            "Return strict JSON only:\n"
            "{\"points\":["
            "{\"label\":\"A1\",\"x\":...,\"y\":...}, {\"label\":\"A2\",\"x\":...,\"y\":...},"
            "{\"label\":\"B1\",\"x\":...,\"y\":...}, {\"label\":\"B2\",\"x\":...,\"y\":...}"
            "]}"
        )
        obj1, raw1 = self._chat_json(
            image_path=image_path,
            prompt=locate_prompt,
            system_prompt="You are a precise region sampler. Output JSON only.",
            max_tokens=260,
            temperature=0.0,
            tag="ab_locate_orig",
        )

        labeled = parse_labeled_points(obj1)
        if not labeled:
            plain = deduplicate_points(parse_landmark_points(obj1), image_path)
            if len(plain) >= 2:
                labeled = [
                    {"x": plain[0]["x"], "y": plain[0]["y"], "label": "A1"},
                    {"x": plain[1]["x"], "y": plain[1]["y"], "label": "B1"},
                ]

        a_samples_orig: List[Dict] = []
        b_samples_orig: List[Dict] = []
        for p in labeled:
            lab = str(p.get("label", "")).upper().strip()
            if lab.startswith("A"):
                a_samples_orig.append(p)
            elif lab.startswith("B"):
                b_samples_orig.append(p)
        a_samples_orig = a_samples_orig[:3]
        b_samples_orig = b_samples_orig[:3]
        if not a_samples_orig or not b_samples_orig:
            self._log_event(
                "ab_solver_summary",
                {"fallback_reason": "no_samples", "raw": raw1[:3000]},
            )
            return None

        marked_points = []
        for i, p in enumerate(a_samples_orig, start=1):
            marked_points.append({"x": p.get("x"), "y": p.get("y"), "label": f"A{i}", "color": (255, 90, 90)})
        for i, p in enumerate(b_samples_orig, start=1):
            marked_points.append({"x": p.get("x"), "y": p.get("y"), "label": f"B{i}", "color": (90, 180, 255)})

        # Quick validation: ensure sample points fall into the intended regions, not on arrow shafts/heads.
        loc_marked = self._temp_image_path(image_path, "ab_samples_marked")
        draw_labeled_points(image_path, marked_points, loc_marked)
        validate_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Validate the sample points on this image.\n"
            "If any Ai/Bi point lies on the arrow itself, on a boundary, or outside the target region, correct it.\n"
            "Prefer interior sample points with a visible margin from arrows and region borders.\n"
            "IMPORTANT: output coordinates normalized to THIS image (0-1), not pixels.\n"
            "Return strict JSON only: {\"points\": [{\"label\":\"A1\",\"x\":...,\"y\":...}, ...]}"
        )
        objv, _ = self._chat_json(
            image_path=loc_marked,
            prompt=validate_prompt,
            system_prompt="You are a strict sample-point validator. Output JSON only.",
            max_tokens=260,
            temperature=0.0,
            tag="ab_validate_samples",
        )
        labeled_v = parse_labeled_points(objv) or labeled
        a_samples_valid = [p for p in labeled_v if str(p.get("label", "")).upper().strip().startswith("A")][:3]
        b_samples_valid = [p for p in labeled_v if str(p.get("label", "")).upper().strip().startswith("B")][:3]
        if not a_samples_valid or not b_samples_valid:
            return None
        mean_shift, max_shift = self._color_arrow_sample_shift(labeled, labeled_v)
        valid_channel = self._run_color_arrow_channel(
            image_path,
            question_text,
            option_text,
            yn_map,
            a_samples_valid,
            b_samples_valid,
            channel_tag="valid",
            experimental=experimental,
        )
        if valid_channel is None:
            return None

        if not experimental:
            valid_answer = valid_channel.get("answer_num")
            self._log_event(
                "ab_solver_summary",
                {
                    "path": "validated_channel",
                    "experimental": False,
                    "mean_shift": mean_shift,
                    "max_shift": max_shift,
                    "valid_channel": valid_channel,
                },
            )
            return int(valid_answer) if valid_answer is not None else None

        fallback_generic = None
        valid_answer = valid_channel.get("answer_num")
        valid_rgb_dist = parse_float_value(valid_channel.get("rgb_dist"))
        valid_gray_diff = parse_float_value(valid_channel.get("gray_diff"))
        valid_hue_diff = parse_float_value(valid_channel.get("hue_diff"))
        valid_sat_diff = parse_float_value(valid_channel.get("sat_diff"))
        if valid_answer == yn_map["no"]:
            orig_rgb = self._run_color_arrow_channel(
                image_path,
                question_text,
                option_text,
                yn_map,
                a_samples_orig,
                b_samples_orig,
                channel_tag="orig",
                experimental=experimental,
            )
            if orig_rgb is not None:
                orig_answer = orig_rgb.get("answer_num")
                orig_rgb_dist = parse_float_value(orig_rgb.get("rgb_dist"))
                orig_rgb_dist_tiny = parse_float_value(orig_rgb.get("rgb_dist_tiny"))
                hue_diff = parse_float_value(orig_rgb.get("hue_diff"))
                sat_diff = parse_float_value(orig_rgb.get("sat_diff"))
                val_diff = parse_float_value(orig_rgb.get("val_diff"))
                orig_confirms_same = orig_answer == yn_map["yes"]

                shift_regression = (
                    orig_confirms_same
                    and orig_rgb_dist is not None
                    and valid_rgb_dist is not None
                    and (
                        (
                            mean_shift >= 0.10
                            and valid_rgb_dist >= 80.0
                            and orig_rgb_dist <= 55.0
                            and valid_rgb_dist >= orig_rgb_dist + 80.0
                        )
                        or (
                            mean_shift >= 0.045
                            and valid_rgb_dist >= 65.0
                            and orig_rgb_dist <= 35.0
                            and valid_rgb_dist >= orig_rgb_dist * 1.8
                        )
                    )
                )
                shadow_same_surface = (
                    hue_diff is not None
                    and sat_diff is not None
                    and val_diff is not None
                    and hue_diff <= 8.0
                    and sat_diff <= 0.05
                    and val_diff >= 0.18
                )
                flat_uniform_same = (
                    hue_diff is not None
                    and sat_diff is not None
                    and val_diff is not None
                    and orig_rgb_dist is not None
                    and hue_diff <= 25.0
                    and sat_diff <= 0.02
                    and val_diff <= 0.02
                    and 60.0 <= orig_rgb_dist <= 120.0
                )
                chroma_aligned_same = self._should_allow_chroma_generic_fallback(
                    orig_rgb_dist=orig_rgb_dist,
                    orig_rgb_dist_tiny=orig_rgb_dist_tiny,
                    hue_diff=hue_diff,
                    sat_diff=sat_diff,
                    val_diff=val_diff,
                )
                micro_patch_recovery = (
                    orig_rgb_dist_tiny is not None
                    and valid_rgb_dist is not None
                    and valid_sat_diff is not None
                    and orig_rgb_dist_tiny <= 45.0
                    and valid_rgb_dist >= 65.0
                    and valid_sat_diff >= 0.10
                )
                strong_valid_diff_signal = self._should_block_ab_yes_fallback_on_valid_diff(
                    valid_rgb_dist=valid_rgb_dist,
                    valid_gray_diff=valid_gray_diff,
                    valid_sat_diff=valid_sat_diff,
                    valid_hue_diff=valid_hue_diff,
                )
                allow_invariant_or_micro = orig_confirms_same and (
                    shadow_same_surface
                    or flat_uniform_same
                    or chroma_aligned_same
                    or micro_patch_recovery
                )

                if shift_regression or allow_invariant_or_micro:
                    fallback_generic = self._optionwise_falsification_answer(
                        image_path=image_path,
                        question_text=question_text,
                        option_text=option_text,
                        illusion_type="CI",
                        binary_mode=True,
                        tag_prefix=f"ab_generic_fallback_{Path(image_path).stem}",
                    )
                    if shift_regression and fallback_generic == yn_map["yes"]:
                        self._log_event(
                            "ab_solver_summary",
                            {
                                "path": "orig_plus_generic_fallback",
                                "mean_shift": mean_shift,
                                "max_shift": max_shift,
                                "valid_channel": valid_channel,
                                "orig_channel": orig_rgb,
                                "generic_answer": fallback_generic,
                            },
                        )
                        return int(yn_map["yes"])
                    if (
                        micro_patch_recovery
                        and fallback_generic == yn_map["yes"]
                        and not strong_valid_diff_signal
                    ):
                        self._log_event(
                            "ab_solver_summary",
                            {
                                "path": "micro_patch_generic_fallback",
                                "mean_shift": mean_shift,
                                "max_shift": max_shift,
                                "valid_channel": valid_channel,
                                "orig_channel": orig_rgb,
                                "generic_answer": fallback_generic,
                            },
                        )
                        return int(yn_map["yes"])
                    if (
                        (shadow_same_surface or flat_uniform_same or chroma_aligned_same)
                        and fallback_generic == yn_map["yes"]
                        and not strong_valid_diff_signal
                    ):
                        self._log_event(
                            "ab_solver_summary",
                            {
                                "path": (
                                    "generic_ci_chroma_fallback"
                                    if chroma_aligned_same and not (shadow_same_surface or flat_uniform_same)
                                    else "generic_ci_invariant_fallback"
                                ),
                                "mean_shift": mean_shift,
                                "max_shift": max_shift,
                                "valid_channel": valid_channel,
                                "orig_channel": orig_rgb,
                                "generic_answer": fallback_generic,
                            },
                        )
                        return int(yn_map["yes"])
                    if (
                        fallback_generic == yn_map["yes"]
                        and strong_valid_diff_signal
                        and allow_invariant_or_micro
                    ):
                        self._log_event(
                            "ab_solver_summary",
                            {
                                "path": "generic_yes_blocked_by_valid_diff",
                                "mean_shift": mean_shift,
                                "max_shift": max_shift,
                                "valid_rgb_dist": valid_rgb_dist,
                                "valid_gray_diff": valid_gray_diff,
                                "valid_hue_diff": valid_hue_diff,
                                "valid_sat_diff": valid_sat_diff,
                                "valid_channel": valid_channel,
                                "orig_channel": orig_rgb,
                                "generic_answer": fallback_generic,
                            },
                        )

        self._log_event(
            "ab_solver_summary",
            {
                "path": "validated_channel",
                "mean_shift": mean_shift,
                "max_shift": max_shift,
                "valid_rgb_dist": valid_rgb_dist,
                "valid_gray_diff": valid_gray_diff,
                "valid_channel": valid_channel,
                "generic_answer": fallback_generic,
            },
        )
        return int(valid_answer) if valid_answer is not None else None
