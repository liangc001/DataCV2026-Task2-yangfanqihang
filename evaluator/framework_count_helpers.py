from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple

from .constants import *
from .image_annotation import create_labeled_grid_panel, draw_labeled_cells
from .image_utils import *
from .parsing import *
from .parsing_options import _is_not_sure_option, _nearest_numeric_option


class FrameworkCountHelperMixin:
    """Candidate selection and direct count helpers."""

    @staticmethod
    def _expand_normalized_box(
        box: Tuple[float, float, float, float],
        *,
        pad_frac: float = 0.18,
    ) -> Tuple[float, float, float, float]:
        """Expand a normalized xyxy box by a fraction of its size and clip to image bounds."""
        try:
            x0, y0, x1, y1 = [float(v) for v in box]
        except Exception:
            return box
        bw = max(1e-6, x1 - x0)
        bh = max(1e-6, y1 - y0)
        px = bw * float(max(0.0, pad_frac))
        py = bh * float(max(0.0, pad_frac))
        return (
            max(0.0, x0 - px),
            max(0.0, y0 - py),
            min(1.0, x1 + px),
            min(1.0, y1 + py),
        )


    def _run_consecutive_threshold_recheck(
        self,
        *,
        image_path: str,
        focus_path: str,
        question_text: str,
        option_text: str,
        target: str,
    ) -> Dict[str, object]:
        """Resolve consecutive numeric options via threshold yes/no checks."""
        numeric_choices = extract_numeric_choices(option_text)
        if len(numeric_choices) < 3:
            return {}

        choice_values = sorted(
            {int(v) for k, v in numeric_choices.items() if not _is_not_sure_option(k, option_text)}
        )
        if len(choice_values) != 3:
            return {}
        if not (choice_values[1] == choice_values[0] + 1 and choice_values[2] == choice_values[1] + 1):
            return {}

        near_path = self._temp_image_path(image_path, "count_threshold_near")
        generate_myopia_view(image_path, near_path, scale=0.24, blur_radius=2.2)
        views = [("original", image_path), ("foreground_zoom", focus_path), ("near", near_path)]

        target_hint = (
            "Toes may be short, crowded, or partly fused. Count tiny edge toes if a distinct terminal tip is visible."
            if "toe" in str(target or "").lower()
            else "Count visible digits only."
        )

        threshold_logs: List[Dict[str, object]] = []
        satisfied = {int(choice_values[1]): False, int(choice_values[2]): False}
        support_scores = {int(choice_values[1]): 0.0, int(choice_values[2]): 0.0}

        for threshold in (int(choice_values[1]), int(choice_values[2])):
            yes_score = 0.0
            no_score = 0.0
            view_judgments: List[Dict[str, object]] = []
            for view_name, view_path in views:
                prompt = (
                    f"{question_text.strip()}\n{option_text.strip()}\n\n"
                    f"Question: are there AT LEAST {threshold} visible {target} in this image?\n"
                    "Rules:\n"
                    f"- {target_hint}\n"
                    f"- Answer Yes only if the image visibly supports {threshold} or more.\n"
                    f"- Answer No if fewer than {threshold} visible targets are supported.\n"
                    "- Use Not Sure only when the view is too ambiguous.\n"
                    "Return strict JSON only:\n"
                    '{"answer":"Yes|No|Not Sure","confidence":<0-1>,"rationale":"short"}'
                )
                obj, raw = self._chat_json(
                    image_path=view_path,
                    prompt=prompt,
                    system_prompt="You are a threshold-based digit counter. Output JSON only.",
                    max_tokens=120,
                    temperature=0.0,
                    tag=f"count_threshold_{threshold}_{view_name}",
                )
                answer_text = str(obj.get("answer", "") or "").strip().lower()
                if not answer_text:
                    raw_lower = str(raw or "").lower()
                    if "not sure" in raw_lower or "unsure" in raw_lower:
                        answer_text = "not sure"
                    elif re.search(r"\byes\b", raw_lower):
                        answer_text = "yes"
                    elif re.search(r"\bno\b", raw_lower):
                        answer_text = "no"
                confidence = parse_float_value(obj.get("confidence"))
                if confidence is None:
                    confidence = 0.55 if answer_text in ("yes", "no") else 0.0
                confidence = max(0.0, min(1.0, float(confidence)))
                if answer_text == "yes":
                    yes_score += confidence
                elif answer_text == "no":
                    no_score += confidence
                view_judgments.append(
                    {
                        "view_name": view_name,
                        "answer": answer_text,
                        "confidence": confidence,
                        "rationale": str(obj.get("rationale", "") or "").strip(),
                    }
                )

            support_scores[int(threshold)] = yes_score - no_score
            satisfied[int(threshold)] = yes_score >= max(1.25, no_score + 0.15)
            threshold_logs.append(
                {
                    "threshold": int(threshold),
                    "yes_score": yes_score,
                    "no_score": no_score,
                    "support": support_scores[int(threshold)],
                    "satisfied": bool(satisfied[int(threshold)]),
                    "views": view_judgments,
                }
            )

        final_count = int(choice_values[0])
        if satisfied[int(choice_values[2])]:
            final_count = int(choice_values[2])
        elif satisfied[int(choice_values[1])]:
            final_count = int(choice_values[1])

        mapped = _nearest_numeric_option(final_count, option_text, prefer_high=True, exclude_not_sure=True)
        confidence = 0.45 + 0.15 * sum(1 for t in (choice_values[1], choice_values[2]) if satisfied[int(t)])
        confidence += 0.08 * max(0.0, support_scores[int(choice_values[1])])
        confidence = max(0.0, min(1.0, confidence))
        return {
            "best_total": int(final_count),
            "answer_num": int(mapped) if mapped is not None else None,
            "confidence": confidence,
            "threshold_logs": threshold_logs,
            "choice_values": choice_values,
        }


    def _build_count_crop_panel(
        self,
        image_path: str,
        crop_boxes: List[Tuple[float, float, float, float]],
        *,
        max_crops: int = 3,
    ) -> Optional[str]:
        """Build a labeled multi-crop panel for localized digit recounting."""
        if Image is None or not crop_boxes:
            return None
        try:
            original = Image.open(image_path).convert("RGB")
        except Exception:
            return None

        crops: List[Tuple[str, "Image.Image"]] = []
        w, h = original.size
        for crop_idx, box in enumerate(crop_boxes[: max(1, int(max_crops))], start=1):
            box = self._expand_normalized_box(box, pad_frac=0.18)
            try:
                x0 = max(0, min(w - 1, int(round(float(box[0]) * max(1, w - 1)))))
                y0 = max(0, min(h - 1, int(round(float(box[1]) * max(1, h - 1)))))
                x1 = max(x0 + 1, min(w, int(round(float(box[2]) * max(1, w - 1)))))
                y1 = max(y0 + 1, min(h, int(round(float(box[3]) * max(1, h - 1)))))
            except Exception:
                continue
            crop = original.crop((x0, y0, x1, y1)).convert("RGB")
            if crop.width < 2 or crop.height < 2:
                continue
            crops.append((f"Region {crop_idx}", crop))
        if len(crops) < 2:
            return None

        target_h = max(160, min(320, max(crop.height for _, crop in crops)))
        gap = 14
        title_h = 28
        footer_h = 12
        resized: List[Tuple[str, "Image.Image"]] = []
        total_w = gap
        for label, crop in crops:
            new_w = max(1, int(round(crop.width * (target_h / float(max(1, crop.height))))))
            crop_r = crop.resize((new_w, target_h), RESAMPLING_LANCZOS)
            resized.append((label, crop_r))
            total_w += crop_r.width + gap

        panel = Image.new("RGB", (total_w, target_h + title_h + footer_h), (18, 18, 18))
        draw = ImageDraw.Draw(panel)
        x = gap
        for label, crop in resized:
            draw.text((x, 6), label, fill=(235, 235, 235))
            panel.paste(crop, (x, title_h))
            x += crop.width + gap

        output_path = self._temp_image_path(image_path, "count_regions_panel")
        panel.save(output_path)
        return output_path

    def _augment_candidates_from_overlap_windows(
        self,
        view_path: str,
        candidates: List[Dict],
        *,
        max_candidates: int,
    ) -> List[Dict]:
        """Augment candidate tips by rescanning overlapping subwindows of one foreground region."""
        if Image is None:
            return candidates
        bbox = detect_primary_foreground_bbox(view_path, pad_frac=0.12)
        if bbox is None:
            return candidates
        try:
            img = Image.open(view_path).convert("RGB")
        except Exception:
            return candidates

        w, h = img.size
        x0 = max(0, min(w - 1, int(round(float(bbox[0]) * max(1, w - 1)))))
        y0 = max(0, min(h - 1, int(round(float(bbox[1]) * max(1, h - 1)))))
        x1 = max(x0 + 1, min(w, int(round(float(bbox[2]) * max(1, w - 1)))))
        y1 = max(y0 + 1, min(h, int(round(float(bbox[3]) * max(1, h - 1)))))
        bw = x1 - x0
        bh = y1 - y0
        if bw < 32 or bh < 32:
            return candidates

        windows = [
            ("left", 0.00, 0.00, 0.64, 1.00),
            ("right", 0.36, 0.00, 1.00, 1.00),
            ("top", 0.00, 0.00, 1.00, 0.64),
            ("center", 0.18, 0.18, 0.82, 0.82),
        ]
        extra: List[Dict] = []
        per_window_limit = max(8, int(max_candidates) // 2)
        for tag, fx0, fy0, fx1, fy1 in windows:
            cx0 = max(0, min(w - 1, x0 + int(round(float(bw) * fx0))))
            cy0 = max(0, min(h - 1, y0 + int(round(float(bh) * fy0))))
            cx1 = max(cx0 + 1, min(w, x0 + int(round(float(bw) * fx1))))
            cy1 = max(cy0 + 1, min(h, y0 + int(round(float(bh) * fy1))))
            if cx1 - cx0 < 18 or cy1 - cy0 < 18:
                continue
            crop_path = self._temp_image_path(view_path, f"overlap_{tag}")
            img.crop((cx0, cy0, cx1, cy1)).save(crop_path)
            local = propose_tip_candidates_cv(crop_path, max_candidates=per_window_limit)
            for point in local:
                try:
                    px = float(point.get("x"))
                    py = float(point.get("y"))
                except (TypeError, ValueError):
                    continue
                if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                    continue
                gx = (float(cx0) + px * float(max(1, cx1 - cx0 - 1))) / float(max(1, w - 1))
                gy = (float(cy0) + py * float(max(1, cy1 - cy0 - 1))) / float(max(1, h - 1))
                extra.append({"x": gx, "y": gy})

        merged = deduplicate_points(list(candidates or []) + extra, view_path)
        if len(merged) > int(max_candidates):
            merged = merged[: int(max_candidates)]
        return merged

    def _build_overlap_window_panel(
        self,
        image_path: str,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[str]:
        """Build a 2x2 panel of overlapping local windows for single-box dense scenes."""
        if Image is None or bbox is None:
            return None
        try:
            original = Image.open(image_path).convert("RGB")
        except Exception:
            return None

        w, h = original.size
        try:
            x0 = max(0, min(w - 1, int(round(float(bbox[0]) * max(1, w - 1)))))
            y0 = max(0, min(h - 1, int(round(float(bbox[1]) * max(1, h - 1)))))
            x1 = max(x0 + 1, min(w, int(round(float(bbox[2]) * max(1, w - 1)))))
            y1 = max(y0 + 1, min(h, int(round(float(bbox[3]) * max(1, h - 1)))))
        except Exception:
            return None
        bw = x1 - x0
        bh = y1 - y0
        if bw < 24 or bh < 24:
            return None

        def _crop(label: str, fx0: float, fy0: float, fx1: float, fy1: float):
            cx0 = max(0, min(w - 1, x0 + int(round(float(bw) * fx0))))
            cy0 = max(0, min(h - 1, y0 + int(round(float(bh) * fy0))))
            cx1 = max(cx0 + 1, min(w, x0 + int(round(float(bw) * fx1))))
            cy1 = max(cy0 + 1, min(h, y0 + int(round(float(bh) * fy1))))
            if cx1 - cx0 < 12 or cy1 - cy0 < 12:
                return None
            return (label, original.crop((cx0, cy0, cx1, cy1)).convert("RGB"))

        crops = [
            _crop("Left", 0.00, 0.00, 0.64, 1.00),
            _crop("Right", 0.36, 0.00, 1.00, 1.00),
            _crop("Top", 0.00, 0.00, 1.00, 0.64),
            _crop("Center", 0.18, 0.18, 0.82, 0.82),
        ]
        crops = [item for item in crops if item is not None]
        if len(crops) < 4:
            return None

        target_w = 260
        target_h = 220
        pad = 12
        title_h = 24
        cell_w = target_w + pad * 2
        cell_h = target_h + title_h + pad * 2
        panel = Image.new("RGB", (cell_w * 2, cell_h * 2), (18, 18, 18))
        draw = ImageDraw.Draw(panel)

        for idx, (label, crop) in enumerate(crops[:4]):
            scale = min(target_w / float(max(1, crop.width)), target_h / float(max(1, crop.height)))
            new_w = max(1, int(round(crop.width * scale)))
            new_h = max(1, int(round(crop.height * scale)))
            crop_r = crop.resize((new_w, new_h), RESAMPLING_LANCZOS)
            row = idx // 2
            col = idx % 2
            base_x = col * cell_w
            base_y = row * cell_h
            draw.text((base_x + pad, base_y + 4), label, fill=(235, 235, 235))
            px = base_x + pad + (target_w - new_w) // 2
            py = base_y + title_h + pad + (target_h - new_h) // 2
            panel.paste(crop_r, (px, py))

        output_path = self._temp_image_path(image_path, "count_overlap_panel")
        panel.save(output_path)
        return output_path

    def _run_count_multiview_consensus(
        self,
        *,
        image_path: str,
        focus_path: str,
        question_text: str,
        option_text: str,
        target: str,
    ) -> Dict[str, object]:
        """Ask the VLM to reconcile multiple transformed views in one pass."""
        edge_path = self._temp_image_path(image_path, "count_mv_edge")
        near_path = self._temp_image_path(image_path, "count_mv_near")
        generate_edge_image(image_path, edge_path)
        generate_myopia_view(
            image_path,
            near_path,
            scale=(0.22 if "toe" in str(target or "").lower() else 0.26),
            blur_radius=(2.4 if "toe" in str(target or "").lower() else 2.1),
        )
        panel_path = self._temp_image_path(image_path, "count_mv_panel")
        panel_ok = create_labeled_grid_panel(
            [image_path, focus_path, edge_path, near_path],
            ["Original", "Foreground Zoom", "Edge", "Blur / Global Shape"],
            panel_path,
            cols=2,
            target_cell_w=300,
            target_cell_h=240,
        )
        if not panel_ok:
            return {}

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "The panel shows four complementary views of the SAME image.\n"
            "Use all views together to decide the exact final count.\n"
            "Rules:\n"
            "- Count visible digits/entities only.\n"
            "- Edge and blur views are support views: use them to separate true tips from joints/noise and to notice crowded tips.\n"
            "- Do NOT assume normal anatomy, but do use hand/foot structure when some digits are clearly curled or overlapped.\n"
            "- Prefer a concrete numeric option over Not Sure when the combined evidence supports one.\n"
            "Return strict JSON only:\n"
            '{"best_option":"A|B|C|D","best_total":<int|null>,"visible_count":<int|null>,'
            '"occluded_hint":<true|false>,"confidence":<0-1>,"rationale":"short"}'
        )
        obj, raw = self._chat_json(
            image_path=panel_path,
            prompt=prompt,
            system_prompt="You are a multi-view digit counter. Output JSON only.",
            max_tokens=180,
            temperature=0.0,
            tag="count_multiview_consensus",
        )
        letter = self._extract_option_from_obj_or_text(obj, raw)
        answer_num = OPTION_TO_NUMBER.get(letter) if letter in OPTION_TO_NUMBER else None
        confidence = parse_float_value(obj.get("confidence"))
        if confidence is None:
            confidence = 0.0
        confidence = max(0.0, min(1.0, float(confidence)))
        best_total = extract_first_int(obj.get("best_total"))
        visible_count = extract_first_int(obj.get("visible_count"))
        occluded_hint = parse_bool_value(obj.get("occluded_hint"))
        if occluded_hint is None:
            raw_lower = str(raw or "").lower()
            if "occluded" in raw_lower or "overlap" in raw_lower or "curled" in raw_lower:
                occluded_hint = True
        return {
            "answer_num": int(answer_num) if answer_num is not None else None,
            "confidence": confidence,
            "best_total": int(best_total) if best_total is not None else None,
            "visible_count": int(visible_count) if visible_count is not None else None,
            "occluded_hint": bool(occluded_hint),
            "panel_path": panel_path,
            "rationale": str(obj.get("rationale", "") or "").strip(),
        }

    def _run_count_structural_consensus(
        self,
        *,
        image_path: str,
        focus_path: str,
        zoom_path: str,
        question_text: str,
        option_text: str,
        target: str,
        count_mode: str = "",
    ) -> Dict[str, object]:
        """Ask the VLM to reconcile visible vs structural digit totals across multiple views."""
        edge_path = self._temp_image_path(image_path, "count_struct_edge")
        near_path = self._temp_image_path(image_path, "count_struct_near")
        generate_edge_image(image_path, edge_path)
        generate_myopia_view(
            image_path,
            near_path,
            scale=(0.22 if "toe" in str(target or "").lower() else 0.26),
            blur_radius=(2.5 if "toe" in str(target or "").lower() else 2.0),
        )

        image_paths = [image_path, focus_path, zoom_path, edge_path, near_path]
        labels = [
            "Original",
            "Foreground Zoom",
            "Center Zoom",
            "Edge",
            "Blur / Shape",
        ]

        crop_boxes = detect_foreground_bboxes(
            image_path,
            min_area_frac=0.008,
            max_contours=3,
            allow_projection_split=True,
        )
        region_panel = self._build_count_crop_panel(image_path, crop_boxes)
        if region_panel:
            image_paths.append(region_panel)
            labels.append("Region Panel")

        overlap_panel = None
        if "finger" in str(target or "").lower() and count_mode in ("finger_mid", "finger_high"):
            overlap_bbox = detect_primary_foreground_bbox(image_path, pad_frac=0.12)
            if overlap_bbox is not None:
                overlap_panel = self._build_overlap_window_panel(image_path, overlap_bbox)
                if overlap_panel:
                    image_paths.append(overlap_panel)
                    labels.append("Overlap Windows")

        image_paths = image_paths[:6]
        labels = labels[:6]
        panel_path = self._temp_image_path(image_path, "count_struct_panel")
        panel_ok = create_labeled_grid_panel(
            image_paths,
            labels,
            panel_path,
            cols=(3 if len(image_paths) >= 5 else 2),
            target_cell_w=280,
            target_cell_h=220,
        )
        if not panel_ok:
            return {}

        target_hint = (
            "Toe-specific hint: tiny side toes may be short, crowded, or partly fused. "
            "Count a toe when a distinct terminal toe tip or repeated toe structure is supported."
            if "toe" in str(target or "").lower()
            else "Finger-specific hint: curled or overlapping fingers may hide their tips; use palm outline, knuckle bases, and support views to infer whether extra fingers belong to the same visible hand."
        )
        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "The panel shows multiple complementary views of the SAME image.\n"
            "Reason in two layers:\n"
            "1. visible_total = digits whose tips are directly visible.\n"
            "2. structural_total = total digits belonging to the visible hand/foot parts when the support views clearly indicate curled, overlapped, or partly hidden digits.\n"
            "Rules:\n"
            f"- {target_hint}\n"
            "- Do NOT assume normal anatomy; extra or missing digits are possible.\n"
            "- Use structural_total only when the combined views make the extra digits part of the same visible limb plausible.\n"
            "- If the support views do NOT justify hidden digits, keep structural_total equal to visible_total.\n"
            "- Prefer the best numeric option over Not Sure when the combined evidence supports one.\n"
            "Return strict JSON only:\n"
            '{"visible_total":<int|null>,"structural_total":<int|null>,"final_total":<int|null>,'
            '"mode":"visible|structural","occluded_or_curled":<true|false>,"confidence":<0-1>,'
            '"final_option":"A|B|C|D","rationale":"short"}'
        )
        obj, raw = self._chat_json(
            image_path=panel_path,
            prompt=prompt,
            system_prompt="You are a structural digit counter. Output JSON only.",
            max_tokens=220,
            temperature=0.0,
            tag="count_structural_consensus",
        )
        letter = self._extract_option_from_obj_or_text(obj, raw)
        answer_num = OPTION_TO_NUMBER.get(letter) if letter in OPTION_TO_NUMBER else None
        visible_total = extract_first_int(obj.get("visible_total"))
        structural_total = extract_first_int(obj.get("structural_total"))
        final_total = extract_first_int(obj.get("final_total"))
        if final_total is None:
            final_total = structural_total if structural_total is not None else visible_total
        confidence = parse_float_value(obj.get("confidence"))
        if confidence is None:
            confidence = 0.0
        confidence = max(0.0, min(1.0, float(confidence)))
        mode = str(obj.get("mode", "") or "").strip().lower()
        if mode not in ("visible", "structural"):
            raw_lower = str(raw or "").lower()
            mode = "structural" if "structural" in raw_lower or "occluded" in raw_lower else "visible"
        occluded = parse_bool_value(obj.get("occluded_or_curled"))
        if occluded is None:
            raw_lower = str(raw or "").lower()
            occluded = any(token in raw_lower for token in ("occluded", "curled", "overlap", "hidden"))

        return {
            "answer_num": int(answer_num) if answer_num is not None else None,
            "confidence": confidence,
            "visible_total": int(visible_total) if visible_total is not None else None,
            "structural_total": int(structural_total) if structural_total is not None else None,
            "final_total": int(final_total) if final_total is not None else None,
            "mode": mode,
            "occluded_or_curled": bool(occluded),
            "panel_path": panel_path,
            "region_panel_path": region_panel,
            "overlap_panel_path": overlap_panel,
            "rationale": str(obj.get("rationale", "") or "").strip(),
        }

    def _run_finger_branch_recheck(
        self,
        *,
        image_path: str,
        focus_path: str,
        zoom_path: str,
        question_text: str,
        option_text: str,
    ) -> Dict[str, object]:
        """Recount distinct finger branches for small-count anomaly hands."""
        edge_path = self._temp_image_path(image_path, "count_branch_edge")
        generate_edge_image(image_path, edge_path)
        image_paths = [image_path, focus_path, zoom_path, edge_path]
        labels = ["Original", "Foreground Zoom", "Center Zoom", "Edge"]
        overlap_panel = None
        overlap_bbox = detect_primary_foreground_bbox(image_path, pad_frac=0.12)
        if overlap_bbox is not None:
            overlap_panel = self._build_overlap_window_panel(image_path, overlap_bbox)
            if overlap_panel:
                image_paths.append(overlap_panel)
                labels.append("Local Overlap Windows")
        panel_path = self._temp_image_path(image_path, "count_branch_panel")
        panel_ok = create_labeled_grid_panel(
            image_paths,
            labels,
            panel_path,
            cols=2,
            target_cell_w=300,
            target_cell_h=240,
        )
        if not panel_ok:
            return {}

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "The panel shows multiple views of the SAME hand.\n"
            "Task: count every distinct finger branch attached to the palm.\n"
            "Procedure:\n"
            "1. Inspect the thumb/radial side first; `thumb_count` means thumb-side digits and may be 0, 1, 2, or more.\n"
            "2. Identify each separate non-thumb finger branch attached to the palm.\n"
            "3. Count an extra finger when it has its own visible tip, its own shaft, or its own branch/root into the palm.\n"
            "Rules:\n"
            "- Do NOT assume a normal hand has five fingers.\n"
            "- Do NOT assume there is only one thumb.\n"
            "- A duplicated thumb-like or radial-side digit counts as a separate finger if it has a separate terminal tip or branch, even if it is small, curled, or close to the main thumb.\n"
            "- If one broad thumb/finger splits into two distal tips, count two digits when the edge view or zooms support two separate termini, even if they share part of the base.\n"
            "- Nearby tips may belong to different fingers if they are supported by separate branches.\n"
            "- If the thumb side shows two distinct terminal digits or two distinct branches, count both in `thumb_count`.\n"
            "- Use the edge view to verify split tips or tiny duplicated terminal branches.\n"
            "- The local overlap windows zoom into crowded palm-edge regions; use them to spot tiny duplicated branches.\n"
            "- If the panel does not support an extra finger, keep the total at the clearly visible branch count.\n"
            "- Prefer the best numeric option over Not Sure when the panel supports one.\n"
            "Return strict JSON only:\n"
            '{"thumb_count":<int|null>,"other_finger_count":<int|null>,"best_total":<int|null>,'
            '"confidence":<0-1>,"best_option":"A|B|C|D","rationale":"short"}'
        )
        obj, raw = self._chat_json(
            image_path=panel_path,
            prompt=prompt,
            system_prompt="You are a congenital-hand anomaly counter. Output JSON only.",
            max_tokens=220,
            temperature=0.0,
            tag="count_finger_branch_recheck",
        )
        letter = self._extract_option_from_obj_or_text(obj, raw)
        answer_num = OPTION_TO_NUMBER.get(letter) if letter in OPTION_TO_NUMBER else None
        thumb_count = extract_first_int(obj.get("thumb_count"))
        other_count = extract_first_int(obj.get("other_finger_count"))
        best_total = extract_first_int(obj.get("best_total"))
        if best_total is None and thumb_count is not None and other_count is not None:
            best_total = int(thumb_count) + int(other_count)
        confidence = parse_float_value(obj.get("confidence"))
        if confidence is None:
            confidence = 0.0
        confidence = max(0.0, min(1.0, float(confidence)))
        return {
            "answer_num": int(answer_num) if answer_num is not None else None,
            "confidence": confidence,
            "thumb_count": int(thumb_count) if thumb_count is not None else None,
            "other_finger_count": int(other_count) if other_count is not None else None,
            "best_total": int(best_total) if best_total is not None else None,
            "panel_path": panel_path,
            "overlap_panel_path": overlap_panel,
            "rationale": str(obj.get("rationale", "") or "").strip(),
        }

    def _select_tip_points_from_candidates(
        self,
        *,
        view_path: str,
        question_text: str,
        option_text: str,
        candidates: List[Dict],
        view_tag: str,
        target: str,
        ) -> Tuple[int, int, Dict]:
        """Select true digit-tip points from numbered candidate markers using VLM.

        Returns: (count_used, missing_count, debug)
        - count_used: confirmed tip count (selected markers + additional_points)
        - missing_count: additional tips believed present but unmarked/unprovided
        """
        candidates = deduplicate_points(candidates, view_path)
        if not candidates:
            return 0, 0, {"fallback_reason": "no_candidates"}

        marker_path = self._temp_image_path(view_path, f"count_cand_marked_{view_tag}")
        draw_count_markers(view_path, candidates, marker_path)

        select_mode = os.getenv("ILLUSION_BUSTER_COUNT_SELECT_MODE", "ids").strip().lower()
        if select_mode not in ("ids", "count"):
            select_mode = "ids"

        numeric_choices = extract_numeric_choices(option_text) or {}
        nums = [
            v
            for k, v in numeric_choices.items()
            if not _is_not_sure_option(k, option_text)
        ]
        min_opt = min(nums) if nums else None
        max_opt = max(nums) if nums else None

        def run_pass(pass_tag: str, extra_rule: str) -> Tuple[Dict, str]:
            target_kind = (target or "digits").strip().lower()
            target_line = (
                "Select fingertip endpoints ONLY."
                if "finger" in target_kind
                else "Select toe-tip endpoints ONLY."
                if "toe" in target_kind
                else "Select digit-tip endpoints ONLY."
            )
            target_hint = (
                "Toe-specific hint: small side toes may appear as short rounded terminals near the foot edge. "
                "If two adjacent toe tips are touching or weakly separated, still count both terminal endpoints when both are visibly present."
                if "toe" in target_kind
                else ""
            )
            if select_mode == "count":
                select_prompt = (
                    f"{question_text.strip()}\n\n"
                    f"This image contains candidate markers 1..{len(candidates)} placed near possible fingertip/toe-tip endpoints.\n"
                    f"Task: count how many candidate markers correspond to TRUE endpoints. {target_line}\n"
                    "You do NOT need to list marker ids.\n"
                    "IMPORTANT: This benchmark often contains anomalies (extra/missing digits). Do NOT assume a normal count.\n"
                    "Be balanced and physically grounded: count a marker only if it is near the terminal tip of a visible digit, not a side edge, crease, or joint.\n"
                    f"{target_hint}\n"
                    f"{extra_rule}\n"
                    "If you can clearly see a real target tip with NO marker near it, add it in additional_points.\n"
                    "IMPORTANT: additional_points coordinates MUST be normalized to this image (0-1). Do NOT output pixel coordinates.\n"
                    "Return ONLY strict JSON (no extra text):\n"
                    "{\"selected_count\": <int>, \"missing_count\": <int>, \"additional_points\": [{\"x\":...,\"y\":...}]}"
                )
            else:
                select_prompt = (
                    f"{question_text.strip()}\n\n"
                    f"This image contains numbered markers 1..{len(candidates)}. Each marker is a candidate fingertip/toe-tip endpoint.\n"
                    f"Task: {target_line}\n"
                    "IMPORTANT: This benchmark often contains anomalies (extra/missing digits). Do NOT assume a normal count.\n"
                    "Be balanced and physically grounded: include a marker only if it is near the terminal tip of a visible digit, not a side edge, crease, or joint.\n"
                    f"{target_hint}\n"
                    f"{extra_rule}\n"
                    "If you can clearly see a real target tip with NO marker near it, add it in additional_points.\n"
                    "IMPORTANT: additional_points coordinates MUST be normalized to this image (0-1). Do NOT output pixel coordinates.\n"
                    "Return ONLY strict JSON (no extra text):\n"
                    "{\"selected\": [1,2,...], \"missing_count\": <int>, \"additional_points\": [{\"x\":...,\"y\":...}]}"
                )
            return self._chat_json(
                image_path=marker_path,
                prompt=select_prompt,
                system_prompt=(
                    "You are a strict digit-tip selector. Output JSON only; no reasoning text."
                ),
                max_tokens=96,
                temperature=0.0,
                tag=pass_tag,
            )

        obj, raw = run_pass(f"count_select_{view_tag}", extra_rule="")
        selected = parse_selected_markers(obj, max_marker=len(candidates)) if select_mode == "ids" else []
        selected_count = extract_first_int(obj.get("selected_count")) if select_mode == "count" else None
        if selected_count is None:
            selected_count = len(selected)
        selected_count = max(0, int(selected_count))
        selected_count = min(int(selected_count), len(candidates))

        missing_count = extract_first_int(obj.get("missing_count")) or 0
        missing_count = max(0, int(missing_count))
        # Prevent runaway hallucinations; typical missing tips are small.
        missing_count = min(int(missing_count), 6)

        additional_points: List[Dict] = []
        ap = obj.get("additional_points")
        if isinstance(ap, list):
            for p in ap:
                if not isinstance(p, dict):
                    continue
                if "x" in p and "y" in p:
                    additional_points.append({"x": p.get("x"), "y": p.get("y")})
        # Enforce normalized coords only; drop pixel-coordinate hallucinations.
        additional_points = filter_normalized_points(additional_points)
        additional_points = deduplicate_points(additional_points, view_path)
        if len(additional_points) > 6:
            additional_points = additional_points[:6]

        if select_mode == "ids":
            # Important: counting should NOT be reduced by coordinate de-duplication.
            # Each selected marker id is already unique.
            count_used = int(len(selected)) + int(len(additional_points))
        else:
            count_used = int(selected_count) + len(additional_points)
        count_signal = int(count_used) + int(missing_count)
        needs_recall = (min_opt is not None) and (count_signal < int(min_opt) - 1)
        needs_precision = (max_opt is not None) and (count_signal > int(max_opt) + 1)
        if needs_recall or needs_precision:
            extra = (
                "Correction: your selection seems too small vs the provided numeric options. Be MORE inclusive."
                if needs_recall
                else "Correction: your selection seems too large vs the provided numeric options. Be MORE strict."
            )
            obj2, raw2 = run_pass(f"count_select_{view_tag}_fix", extra_rule=extra + "\n")
            selected2 = parse_selected_markers(obj2, max_marker=len(candidates)) if select_mode == "ids" else []
            selected_count2 = extract_first_int(obj2.get("selected_count")) if select_mode == "count" else None
            if selected_count2 is None:
                selected_count2 = len(selected2)
            selected_count2 = max(0, int(selected_count2))
            selected_count2 = min(int(selected_count2), len(candidates))
            missing2 = extract_first_int(obj2.get("missing_count")) or 0
            missing2 = max(0, int(missing2))
            missing2 = min(int(missing2), 6)
            additional2: List[Dict] = []
            ap2 = obj2.get("additional_points")
            if isinstance(ap2, list):
                for p in ap2:
                    if isinstance(p, dict) and "x" in p and "y" in p:
                        additional2.append({"x": p.get("x"), "y": p.get("y")})
            additional2 = filter_normalized_points(additional2)
            additional2 = deduplicate_points(additional2, view_path)
            if len(additional2) > 6:
                additional2 = additional2[:6]
            if select_mode == "ids":
                count_used2 = int(len(selected2)) + int(len(additional2))
            else:
                count_used2 = int(selected_count2) + len(additional2)
            count2 = int(count_used2) + int(missing2)
            if min_opt is not None and max_opt is not None:
                def dist_to_range(c: int) -> int:
                    if c < int(min_opt):
                        return int(min_opt) - c
                    if c > int(max_opt):
                        return c - int(max_opt)
                    return 0

                if dist_to_range(count2) <= dist_to_range(count_signal):
                    obj, raw, selected, selected_count, missing_count, additional_points, count_used = (
                        obj2,
                        raw2,
                        selected2,
                        selected_count2,
                        missing2,
                        additional2,
                        count_used2,
                    )
            else:
                if count_used2 > 0:
                    obj, raw, selected, selected_count, missing_count, additional_points, count_used = (
                        obj2,
                        raw2,
                        selected2,
                        selected_count2,
                        missing2,
                        additional2,
                        count_used2,
                    )

        debug = {
            "n_candidates": len(candidates),
            "selected": selected,
            "selected_count": int(selected_count),
            "missing_count": missing_count,
            "n_additional_points": len(additional_points),
            "count_used": int(count_used),
            "raw": (raw or "")[:1200],
        }
        return int(count_used), int(missing_count), debug

    def _collect_direct_count_estimates(
        self,
        image_path: str,
        focus_path: str,
        zoom_path: str,
        question_text: str,
        option_text: str,
        *,
        target: str,
        ) -> Dict[str, object]:
        """Collect direct counting votes from multiple derived views."""
        numeric_choices = extract_numeric_choices(option_text)
        if not numeric_choices:
            return {}
        direct_family = os.getenv("ILLUSION_BUSTER_COUNT_DIRECT_FAMILY", "default").strip().lower()
        if direct_family not in {"default", "region", "dual"}:
            direct_family = "default"

        edge_path = self._temp_image_path(image_path, "count_edge")
        near_path = self._temp_image_path(image_path, "count_myopia")
        generate_edge_comparison(image_path, edge_path)
        generate_myopia_view(image_path, near_path, scale=0.30, blur_radius=1.8)
        near_strong_path = None
        if "toe" in str(target or "").lower():
            near_strong_path = self._temp_image_path(image_path, "count_myopia_strong")
            generate_myopia_view(image_path, near_strong_path, scale=0.22, blur_radius=2.4)

        target_hint = (
            "Toe-specific hint:\n"
            "- Small side toes may be short, rounded, or partly fused with nearby toes.\n"
            "- Count each distinct terminal toe tip, including tiny edge toes near the foot boundary.\n"
            "- Use blur/global shape to recover crowded toe tips when local boundaries are weak.\n"
            if "toe" in str(target or "").lower()
            else ""
        )

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            f"Task: count the number of {target} in the image.\n"
            "Procedure:\n"
            "- First identify each visible hand/foot or partial limb separately.\n"
            f"- Estimate how many visible {target} each one contributes.\n"
            "- Sum them to a final total.\n"
            "Rules:\n"
            "- Count the actual visible digits/entities only.\n"
            "- If something is partially occluded but clearly present, include it.\n"
            "- Include limbs near image borders if any part is visible.\n"
            "- Do NOT assume normal anatomy.\n"
            "- Prefer the best numeric option over 'Not Sure'.\n"
            f"{target_hint}"
            "Return strict JSON only:\n"
            "{\"parts\": [{\"part\": \"...\", \"count\": <int>}], \"total\": <int>, \"confidence\": <0-1>, \"final_option\": \"A|B|C|D\"}"
        )

        view_specs = [("orig", image_path), ("focus", focus_path), ("zoom", zoom_path), ("edge", edge_path), ("near", near_path)]
        if near_strong_path:
            view_specs.append(("near_strong", near_strong_path))
        counts: List[Tuple[int, float]] = []
        votes: List[int] = []
        details: List[Dict[str, object]] = []

        rng = numeric_option_range(option_text, exclude_not_sure=True)
        min_opt, max_opt = rng if rng is not None else (None, None)

        for view_tag, view_path in view_specs:
            obj, raw = self._chat_json(
                image_path=view_path,
                prompt=prompt,
                system_prompt=COUNT_DIRECT_SYSTEM_PROMPT,
                max_tokens=96,
                temperature=0.0,
                tag=f"count_direct_{view_tag}",
            )
            count_value = extract_first_int(obj.get("total"))
            if count_value is None:
                count_value = extract_first_int(obj.get("count"))
            if count_value is None:
                count_value = extract_first_int(obj.get("count_estimate"))
            if count_value is None:
                count_value = extract_first_int(raw)

            conf = parse_float_value(obj.get("confidence"))
            if conf is None:
                conf = 0.55 if count_value is not None else 0.0
            conf = max(0.0, min(1.0, float(conf)))

            mapped = None
            if count_value is not None:
                if min_opt is not None and max_opt is not None:
                    count_value = max(int(min_opt), min(int(max_opt), int(count_value)))
                counts.append((int(count_value), conf))
                mapped = _nearest_numeric_option(int(count_value), option_text, prefer_high=True, exclude_not_sure=True)
                if mapped is not None:
                    votes.append(mapped)
            else:
                letter = self._extract_option_from_obj_or_text(obj, raw)
                if letter in OPTION_TO_NUMBER:
                    mapped = OPTION_TO_NUMBER[letter]
                    votes.append(mapped)

            details.append({
                "view_tag": view_tag,
                "count": int(count_value) if count_value is not None else None,
                "confidence": conf,
                "mapped_option": number_to_option(mapped) if mapped is not None else None,
            })

        crop_boxes = detect_foreground_bboxes(
            image_path,
            min_area_frac=0.008,
            max_contours=3,
            allow_projection_split=True,
        )
        region_panel_path = None
        if direct_family in {"region", "dual"}:
            region_panel_path = self._build_count_crop_panel(image_path, crop_boxes)
        if len(crop_boxes) >= 2 and Image is not None:
            original = Image.open(image_path).convert("RGB")
            crop_counts: List[Tuple[int, float]] = []
            for crop_idx, box in enumerate(crop_boxes[:3]):
                box = self._expand_normalized_box(box, pad_frac=0.18)
                w, h = original.size
                x0 = max(0, min(w - 1, int(round(float(box[0]) * max(1, w - 1)))))
                y0 = max(0, min(h - 1, int(round(float(box[1]) * max(1, h - 1)))))
                x1 = max(x0 + 1, min(w, int(round(float(box[2]) * max(1, w - 1)))))
                y1 = max(y0 + 1, min(h, int(round(float(box[3]) * max(1, h - 1)))))
                crop_path = self._temp_image_path(image_path, f"count_obj_{crop_idx}")
                original.crop((x0, y0, x1, y1)).save(crop_path)
                crop_prompt = (
                    f"{question_text.strip()}\n{option_text.strip()}\n\n"
                    f"This crop shows one local region of the original image.\n"
                    f"Task: count only the visible {target} inside THIS crop.\n"
                    "Rules:\n"
                    "- Count actual visible digits/entities only.\n"
                    "- Do NOT assume normal anatomy.\n"
                    "- Ignore any digits outside this crop.\n"
                    f"{target_hint}"
                    "Return strict JSON only:\n"
                    "{\"count\": <int>, \"confidence\": <0-1>}"
                )
                obj, raw = self._chat_json(
                    image_path=crop_path,
                    prompt=crop_prompt,
                    system_prompt="You are a local digit counter. Output JSON only.",
                    max_tokens=96,
                    temperature=0.0,
                    tag=f"count_direct_crop_{crop_idx}",
                )
                crop_count = extract_first_int(obj.get("count"))
                if crop_count is None:
                    crop_count = extract_first_int(raw)
                crop_conf = parse_float_value(obj.get("confidence"))
                if crop_conf is None:
                    crop_conf = 0.55 if crop_count is not None else 0.0
                crop_conf = max(0.0, min(1.0, float(crop_conf)))
                details.append(
                    {
                        "view_tag": f"crop_{crop_idx}",
                        "count": int(crop_count) if crop_count is not None else None,
                        "confidence": crop_conf,
                        "mapped_option": None,
                    }
                )
                if crop_count is not None and crop_conf >= 0.45:
                    crop_counts.append((int(crop_count), crop_conf))

            if len(crop_counts) >= 2:
                crop_sum = sum(int(c) for c, _ in crop_counts)
                crop_conf = sum(float(conf) for _, conf in crop_counts) / float(len(crop_counts))
                if min_opt is not None and max_opt is not None:
                    crop_sum = max(int(min_opt), min(int(max_opt), int(crop_sum)))
                counts.append((int(crop_sum), min(1.0, float(crop_conf) + 0.05)))
                mapped = _nearest_numeric_option(int(crop_sum), option_text, prefer_high=True, exclude_not_sure=True)
                if mapped is not None:
                    votes.append(mapped)
                details.append(
                    {
                        "view_tag": "crop_sum",
                        "count": int(crop_sum),
                        "confidence": min(1.0, float(crop_conf) + 0.05),
                        "mapped_option": number_to_option(mapped) if mapped is not None else None,
                    }
                )

        if region_panel_path:
            region_prompt = (
                f"{question_text.strip()}\n{option_text.strip()}\n\n"
                f"This image is a panel of labeled local regions from the original scene.\n"
                f"Task: count the visible {target} in each labeled region separately, then sum them.\n"
                "Rules:\n"
                "- Treat each labeled region independently first.\n"
                "- Do not assume normal anatomy.\n"
                "- Count only visible digits/entities.\n"
                "- Regions may correspond to different parts of the same scene; use them to reveal crowded or occluded digits.\n"
                f"{target_hint}"
                "Return strict JSON only:\n"
                "{\"regions\": [{\"label\": \"...\", \"count\": <int>}], \"total\": <int>, \"confidence\": <0-1>, \"final_option\": \"A|B|C|D\"}"
            )
            obj, raw = self._chat_json(
                image_path=region_panel_path,
                prompt=region_prompt,
                system_prompt="You are a local-region counter. Count each labeled region, then sum them. Output JSON only.",
                max_tokens=140,
                temperature=0.0,
                tag="count_direct_region_panel",
            )
            region_total = extract_first_int(obj.get("total"))
            if region_total is None:
                region_total = extract_first_int(obj.get("count"))
            if region_total is None:
                region_total = extract_first_int(raw)
            region_conf = parse_float_value(obj.get("confidence"))
            if region_conf is None:
                region_conf = 0.55 if region_total is not None else 0.0
            region_conf = max(0.0, min(1.0, float(region_conf)))
            region_mapped = None
            if region_total is not None:
                if min_opt is not None and max_opt is not None:
                    region_total = max(int(min_opt), min(int(max_opt), int(region_total)))
                counts.append((int(region_total), region_conf))
                region_mapped = _nearest_numeric_option(
                    int(region_total), option_text, prefer_high=True, exclude_not_sure=True
                )
                if region_mapped is not None:
                    votes.append(region_mapped)
            details.append(
                {
                    "view_tag": "region_panel",
                    "count": int(region_total) if region_total is not None else None,
                    "confidence": region_conf,
                    "mapped_option": number_to_option(region_mapped) if region_mapped is not None else None,
                }
            )

        if not counts and not votes:
            return {"views": details}

        count_consensus = None
        count_conf = None
        if counts:
            sorted_counts = sorted(counts, key=lambda item: (item[0], item[1]))
            total_weight = sum(max(0.10, float(conf)) for _, conf in sorted_counts)
            running = 0.0
            weighted_median = int(sorted_counts[-1][0])
            for count_value, conf in sorted_counts:
                running += max(0.10, float(conf))
                if running >= total_weight / 2.0:
                    weighted_median = int(count_value)
                    break
            weighted_bins: Dict[int, float] = {}
            for count_value, conf in counts:
                weighted_bins[int(count_value)] = weighted_bins.get(int(count_value), 0.0) + max(0.10, float(conf))
            if weighted_bins:
                best_weight = max(weighted_bins.values())
                best_counts = [count_value for count_value, score in weighted_bins.items() if score == best_weight]
                if int(weighted_median) in best_counts:
                    count_consensus = int(weighted_median)
                else:
                    count_consensus = sorted(best_counts)[0]
                count_conf = max(float(conf) for c, conf in counts if int(c) == int(count_consensus))
            else:
                count_consensus = int(weighted_median)
                count_conf = max(float(conf) for c, conf in counts if int(c) == int(count_consensus))

        vote_consensus = self._majority_vote(votes, fallback=votes[0]) if votes else None
        if vote_consensus is None and count_consensus is not None:
            vote_consensus = _nearest_numeric_option(int(count_consensus), option_text, prefer_high=True, exclude_not_sure=True)

        return {
            "views": details,
            "count": int(count_consensus) if count_consensus is not None else None,
            "confidence": count_conf,
            "max_count": max((int(c) for c, _ in counts), default=None),
            "counts": [{"count": int(c), "confidence": float(conf)} for c, conf in counts],
        }

    def _run_count_optionwise_recheck(
        self,
        *,
        image_path: str,
        focus_path: str,
        zoom_path: str,
        question_text: str,
        option_text: str,
        target: str,
        count_mode: str = "",
    ) -> Dict[str, object]:
        """Re-score numeric options on ambiguous count questions using multiple views."""
        options = parse_options_dict(option_text)
        numeric_choices = extract_numeric_choices(option_text)
        if not numeric_choices:
            return {}

        views: List[Tuple[str, str]] = [
            ("original", image_path),
            ("foreground_zoom", focus_path),
            ("center_zoom", zoom_path),
        ]
        crop_boxes = detect_foreground_bboxes(
            image_path,
            min_area_frac=0.008,
            max_contours=3,
            allow_projection_split=True,
        )
        panel_path = self._build_count_crop_panel(image_path, crop_boxes)
        if panel_path:
            views.append(("region_panel", panel_path))
        boxed_regions_path = None
        if count_mode == "finger_dense_high" and len(crop_boxes) >= 2:
            labeled_cells = []
            colors = [(255, 90, 90), (90, 180, 255), (255, 220, 60)]
            for crop_idx, box in enumerate(crop_boxes[:3], start=1):
                ex = self._expand_normalized_box(box, pad_frac=0.18)
                labeled_cells.append(
                    {
                        "label": f"R{crop_idx}",
                        "x0": ex[0],
                        "y0": ex[1],
                        "x1": ex[2],
                        "y1": ex[3],
                        "color": colors[(crop_idx - 1) % len(colors)],
                    }
                )
            if labeled_cells:
                boxed_regions_path = self._temp_image_path(image_path, "count_boxed_regions")
                draw_labeled_cells(image_path, labeled_cells, boxed_regions_path)
                views.append(("boxed_regions", boxed_regions_path))
        overlap_panel_path = None
        if count_mode == "finger_dense_high" and len(crop_boxes) <= 1:
            overlap_bbox = detect_primary_foreground_bbox(image_path, pad_frac=0.12)
            if overlap_bbox is not None:
                overlap_panel_path = self._build_overlap_window_panel(image_path, overlap_bbox)
                if overlap_panel_path:
                    views.append(("overlap_panel", overlap_panel_path))

        prompt_base = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            f"Task: decide which option gives the exact total number of visible {target}.\n"
            "Rules:\n"
            "- Count actual visible digits only.\n"
            "- Do NOT assume normal anatomy; extra or missing digits are possible.\n"
            "- Penalize options that require inventing hidden extra digits.\n"
            "- Penalize options that ignore clearly visible extra digits.\n"
            "- Prefer a precise numeric option over 'Not Sure' when the evidence supports one.\n"
            "- If this view is a region panel of separate objects, count each labeled region and sum them.\n"
            "- If this view contains boxed regions labeled R1/R2/R3..., count each boxed region separately and sum them; pay attention to small edge regions.\n"
            "- If this view is an overlap inspection panel (Left/Right/Top/Center), use it only to reveal hidden fingertips; do NOT sum windows directly because they overlap.\n"
            "Return strict JSON only:\n"
            '{"scores":{"A":0.0,"B":0.0,"C":0.0,"D":0.0},"best_option":"A|B|C|D","best_total":<int|null>,"confidence":<0-1>,"rationale":"short"}'
        )

        evidence_scores = [0.0, 0.0, 0.0, 0.0]
        best_votes = [0, 0, 0, 0]
        view_logs: List[Dict[str, object]] = []
        for view_idx, (view_name, view_path) in enumerate(views):
            obj, raw = self._chat_json(
                image_path=view_path,
                prompt=prompt_base,
                system_prompt="You are a strict digit-count option judge. Output JSON only.",
                max_tokens=180,
                temperature=0.0,
                tag=f"count_optionwise_{view_idx}",
            )
            scores = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
            payload = obj.get("scores")
            if isinstance(payload, dict):
                for letter in ("A", "B", "C", "D"):
                    value = parse_float_value(payload.get(letter))
                    if value is not None:
                        scores[letter] = max(0.0, min(1.0, float(value)))
            best_letter = self._extract_option_from_obj_or_text(obj, raw)
            if best_letter not in OPTION_TO_NUMBER:
                ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                if ranked and float(ranked[0][1]) > 0.0:
                    best_letter = ranked[0][0]
            confidence = parse_float_value(obj.get("confidence"))
            if confidence is None:
                confidence = 0.0
            confidence = max(0.0, min(1.0, float(confidence)))
            best_total = extract_first_int(obj.get("best_total"))
            rationale = str(obj.get("rationale", "") or "").strip()

            for letter, score in scores.items():
                evidence_scores[OPTION_TO_NUMBER[letter]] += float(score)
            if best_letter in OPTION_TO_NUMBER:
                best_votes[OPTION_TO_NUMBER[best_letter]] += 1
                evidence_scores[OPTION_TO_NUMBER[best_letter]] += max(0.0, float(confidence)) * 0.35

            view_logs.append(
                {
                    "view_name": view_name,
                    "best_option": best_letter,
                    "best_total": int(best_total) if best_total is not None else None,
                    "confidence": confidence,
                    "scores": scores,
                    "rationale": rationale,
                }
            )

        if not any(float(v) > 0.0 for v in evidence_scores):
            return {"view_logs": view_logs, "crop_boxes": crop_boxes}

        best_answer = self._argmax_score(evidence_scores)
        if best_answer is None:
            return {"view_logs": view_logs, "crop_boxes": crop_boxes}

        ranked_scores = sorted((float(v), idx) for idx, v in enumerate(evidence_scores))
        best_score = float(ranked_scores[-1][0]) if ranked_scores else 0.0
        second_score = float(ranked_scores[-2][0]) if len(ranked_scores) >= 2 else 0.0
        score_gap = best_score - second_score
        vote_count = int(best_votes[int(best_answer)])
        confidence = min(
            1.0,
            max(
                0.0,
                0.18
                + 0.16 * float(vote_count)
                + 0.22 * float(score_gap)
                + 0.08 * (1.0 if panel_path else 0.0),
                + 0.08 * (1.0 if boxed_regions_path else 0.0),
                + 0.08 * (1.0 if overlap_panel_path else 0.0),
            ),
        )

        mapped_total = None
        for letter, value in numeric_choices.items():
            if OPTION_TO_NUMBER.get(letter) == int(best_answer):
                mapped_total = int(value)
                break

        return {
            "answer_num": int(best_answer),
            "best_total": mapped_total,
            "confidence": confidence,
            "score_gap": float(score_gap),
            "vote_count": vote_count,
            "view_logs": view_logs,
            "crop_boxes": crop_boxes,
            "panel_path": panel_path,
            "boxed_regions_path": boxed_regions_path,
            "overlap_panel_path": overlap_panel_path,
            "evidence_scores": evidence_scores,
            "options": options,
        }
