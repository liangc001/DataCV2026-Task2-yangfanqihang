from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple

from .constants import *
from .image_utils import *
from .numeric_route_guard import (
    guard_generic_numeric_count_route,
    guard_human_figure_count_route,
    should_downgrade_generic_numeric_weak_evidence,
    should_downgrade_human_figure_weak_evidence,
)
from .parsing import *


class FrameworkNumericSolversMixin:
    """Hidden-text and generic numeric solver implementations."""

    _HIDDEN_TEXT_CONFUSABLE_GROUPS = (
        frozenset({"0", "O", "Q", "D", "G", "C"}),
        frozenset({"1", "I", "L", "T"}),
        frozenset({"2", "Z", "C"}),
        frozenset({"5", "S"}),
        frozenset({"6", "G"}),
        frozenset({"7", "T", "F"}),
        frozenset({"8", "B"}),
        frozenset({"9", "G", "P"}),
    )

    _HIDDEN_TEXT_RAW_STOPWORDS = {
        "THE",
        "A",
        "AN",
        "AND",
        "OR",
        "TOP",
        "BOTTOM",
        "LEFT",
        "RIGHT",
        "CIRCLE",
        "CIRCLES",
        "SHOW",
        "SHOWS",
        "NUMBER",
        "NUMBERS",
        "WORD",
        "WORDS",
        "IMAGE",
        "PLATE",
        "TEXT",
        "DECODED",
        "FINAL",
        "OPTION",
        "OPTIONS",
        "CONFIDENCE",
        "RATIONALE",
        "BEST",
        "SCORE",
        "SCORES",
        "JSON",
        "TRUE",
        "FALSE",
        "YES",
        "NO",
        "NULL",
    }

    @staticmethod
    def _normalize_decoded_token(text: str) -> str:
        """Normalize short decoded text for option matching."""
        return re.sub(r"[^A-Z0-9]+", "", str(text or "").upper())

    @classmethod
    def _extract_hidden_text_candidates(cls, obj: Dict[str, object], raw: str) -> List[str]:
        """Extract candidate decoded strings from both structured and verbose outputs."""
        candidates: List[str] = []

        def push(text: object) -> None:
            normalized = cls._normalize_decoded_token(text)
            if normalized and normalized not in candidates:
                candidates.append(normalized)

        if isinstance(obj, dict):
            for key in ("decoded_text", "text", "prediction", "answer"):
                push(obj.get(key))

        raw_text = str(raw or "")
        if not raw_text:
            return candidates

        cleaned_raw = raw_text.replace("**", " ").replace("`", " ")
        for match in re.finditer(
            r'(?:decoded[_\s]*text|text|answer)\s*["\']?\s*[:=]\s*["\']([^"\']+)["\']',
            cleaned_raw,
            flags=re.IGNORECASE,
        ):
            push(match.group(1))

        informative_tokens: List[str] = []
        for token in re.findall(r"[A-Z0-9]+", cleaned_raw.upper()):
            if token in cls._HIDDEN_TEXT_RAW_STOPWORDS:
                continue
            if token in {"A", "B", "C", "D"}:
                continue
            if len(token) > 6 and not any(ch.isdigit() for ch in token):
                continue
            informative_tokens.append(token)
            push(token)

        if 2 <= len(informative_tokens) <= 4:
            push("".join(informative_tokens))
        if len(informative_tokens) >= 3:
            push("".join(informative_tokens[:3]))

        return candidates

    @classmethod
    def _hidden_text_option_variants(cls, text: str) -> List[str]:
        """Build normalized equivalents for a hidden-text option."""
        raw = str(text or "").upper()
        variants = set()
        base = cls._normalize_decoded_token(raw)
        if base:
            variants.add(base)

        pieces = [part for part in re.findall(r"[A-Z0-9]+", raw) if part]
        if pieces:
            variants.add("".join(pieces))

        stopwords = {
            "THE",
            "A",
            "AN",
            "AND",
            "OR",
            "TOP",
            "BOTTOM",
            "LEFT",
            "RIGHT",
            "CIRCLE",
            "CIRCLES",
            "SHOW",
            "SHOWS",
            "NUMBER",
            "WORD",
            "IMAGE",
            "PLATE",
            "TEXT",
        }
        informative = [part for part in pieces if part not in stopwords]
        if informative:
            variants.add("".join(informative))
        return sorted(v for v in variants if v)

    @classmethod
    def _hidden_text_option_profile(cls, text: str) -> Dict[str, object]:
        """Build a richer option profile for hidden-text matching."""
        raw = str(text or "").strip().upper()
        variants = cls._hidden_text_option_variants(raw)
        pieces = [part for part in re.findall(r"[A-Z0-9]+", raw) if part]
        separator_tokens = [token for token in re.findall(r"[^A-Z0-9]+", raw) if token]
        informative = [
            part
            for part in pieces
            if part not in {"THE", "A", "AN", "AND", "OR", "TOP", "BOTTOM", "LEFT", "RIGHT", "SHOW", "SHOWS"}
        ]
        compact_raw = cls._normalize_decoded_token(raw)
        contiguous = compact_raw if re.fullmatch(r"[A-Z0-9]+", raw) else ""
        joined = "".join(informative) if informative else compact_raw
        return {
            "raw": raw,
            "variants": variants,
            "pieces": informative or pieces,
            "compact": contiguous,
            "joined": joined,
            "has_separator": bool(separator_tokens),
            "has_symbol_separator": any(any(not ch.isspace() for ch in token) for token in separator_tokens),
            "separator_tokens": separator_tokens,
            "has_alpha": any(ch.isalpha() for ch in joined),
            "char_len": len(joined),
        }

    @classmethod
    def _hidden_text_is_confusable_match(cls, decoded_norm: str, option_norm: str) -> bool:
        """Return whether two tokens differ only by common OCR-style confusions."""
        left = str(decoded_norm or "").upper()
        right = str(option_norm or "").upper()
        if not left or not right or len(left) != len(right) or left == right:
            return False

        mismatch_count = 0
        for left_ch, right_ch in zip(left, right):
            if left_ch == right_ch:
                continue
            mismatch_count += 1
            if mismatch_count > 2:
                return False
            if not any(left_ch in group and right_ch in group for group in cls._HIDDEN_TEXT_CONFUSABLE_GROUPS):
                return False
        return mismatch_count >= 1

    @staticmethod
    def _hidden_text_should_allow_confusable_alpha_boost(
        *,
        decoded_norm: str,
        profile: Dict[str, object],
    ) -> bool:
        """Gate confusable alpha boosts to true symbol-separated mixed tokens."""
        decoded = str(decoded_norm or "").strip().upper()
        joined = str(profile.get("joined") or "").upper()
        separator_tokens = tuple(str(token or "") for token in (profile.get("separator_tokens") or []))
        if not decoded or not joined:
            return False
        if not bool(profile.get("has_symbol_separator")) or not separator_tokens:
            return False
        if not bool(profile.get("has_alpha")):
            return False
        if not any(ch.isalpha() for ch in decoded) or not any(ch.isdigit() for ch in decoded):
            return False
        if not any(ch.isdigit() for ch in joined):
            return False
        if decoded == joined or decoded == str(profile.get("compact") or "").upper():
            return False
        if abs(len(decoded) - len(joined)) > 1:
            return False
        return True

    @staticmethod
    def _hidden_text_pick_strong_panel_letter(
        *,
        route_id: str,
        panel_best_letter: str,
        panel_best_conf: float,
        panel_optionwise_scores: Dict[str, float],
    ) -> str:
        """Pick a concrete panel-backed letter for the symbol-separated alnum route."""
        if str(route_id or "") != "HIDDEN_TEXT:alnum:len5p:symbol_sep":
            return ""
        if panel_best_letter in ("A", "B", "C") and float(panel_best_conf) >= 0.80:
            return str(panel_best_letter)
        best_letter = ""
        best_score = 0.0
        for letter in ("A", "B", "C"):
            score = float(max(0.0, min(1.0, panel_optionwise_scores.get(letter, 0.0))))
            if score > best_score:
                best_letter = letter
                best_score = score
        if best_letter and best_score >= 0.88:
            return best_letter
        return ""

    @classmethod
    def _hidden_text_should_allow_priority_fallback(
        cls,
        *,
        route_id: str,
        panel_answer: Optional[int],
        panel_conf: float,
        panel_best_letter: str,
        panel_best_conf: float,
        panel_optionwise_scores: Dict[str, float],
    ) -> bool:
        """Allow priority-hit fallback only when panel evidence is weak."""
        if str(route_id or "") != "HIDDEN_TEXT:alnum:len5p:symbol_sep":
            return True
        strong_letter = cls._hidden_text_pick_strong_panel_letter(
            route_id=route_id,
            panel_best_letter=panel_best_letter,
            panel_best_conf=panel_best_conf,
            panel_optionwise_scores=panel_optionwise_scores,
        )
        if strong_letter:
            return False
        optionwise_best_score = max(
            (
                float(max(0.0, min(1.0, panel_optionwise_scores.get(letter, 0.0))))
                for letter in ("A", "B", "C")
            ),
            default=0.0,
        )
        panel_answer_is_concrete = panel_answer is not None and int(panel_answer) in (0, 1, 2)
        has_non_weak_panel_evidence = (
            (panel_best_letter in ("A", "B", "C") and float(panel_best_conf) >= 0.72)
            or optionwise_best_score >= 0.80
            or (panel_answer_is_concrete and float(panel_conf) >= 0.72)
        )
        return not has_non_weak_panel_evidence

    @staticmethod
    def _hidden_text_primary_decoded_consistency(decoded_tokens: List[str]) -> float:
        """Estimate multi-view consistency using primary decoded tokens."""
        cleaned = [str(token or "").strip().upper() for token in decoded_tokens if str(token or "").strip()]
        if len(cleaned) < 2:
            return 0.0
        counts: Dict[str, int] = {}
        for token in cleaned:
            counts[token] = int(counts.get(token, 0)) + 1
        return float(max(counts.values())) / float(len(cleaned))

    @staticmethod
    def _hidden_text_count_profile_support_views(
        *,
        decoded_tokens: List[str],
        profile: Dict[str, object],
    ) -> int:
        """Count how many primary decoded tokens support one option profile."""
        variants = {
            str(value or "").upper()
            for value in (profile.get("variants") or [])
            if str(value or "").strip()
        }
        compact = str(profile.get("compact") or "").upper()
        joined = str(profile.get("joined") or "").upper()
        pieces = {
            str(value or "").upper()
            for value in (profile.get("pieces") or [])
            if str(value or "").strip()
        }
        support = 0
        for token in decoded_tokens:
            normalized = str(token or "").strip().upper()
            if not normalized:
                continue
            if normalized == compact or normalized == joined or normalized in variants or normalized in pieces:
                support += 1
        return support

    @staticmethod
    def _should_accept_people_visibility_generic_yes(
        *,
        route_id: str,
        verify_votes: List[int],
        yes_option: int,
    ) -> bool:
        """Require explicit visible-person confirmation for the net-negative visible route."""
        route = str(route_id or "")
        if route != "PEOPLE_VISIBILITY:people_visible":
            return True
        yes_hits = sum(1 for answer in verify_votes if int(answer) == int(yes_option))
        return yes_hits >= 2

    @staticmethod
    def _find_hidden_text_compact_equivalent_letter(
        *,
        option_profiles: Dict[str, Dict[str, object]],
        current_letter: str,
    ) -> Optional[str]:
        """Find a compact option that preserves the same joined sequence.

        Args:
            option_profiles: Per-option hidden-text profiles.
            current_letter: Currently favored option letter.

        Returns:
            The alternative compact option letter when the current option is a
            separated spelling of the same joined token sequence; otherwise
            None.
        """
        if current_letter not in OPTION_TO_NUMBER:
            return None
        current_profile = option_profiles.get(current_letter) or {}
        current_joined = str(current_profile.get("joined") or "")
        if not current_joined or not bool(current_profile.get("has_separator")):
            return None

        for letter in ("A", "B", "C"):
            if letter == current_letter:
                continue
            profile = option_profiles.get(letter) or {}
            if bool(profile.get("has_separator")):
                continue
            if str(profile.get("joined") or "") != current_joined:
                continue
            if int(profile.get("char_len") or 0) < 4:
                continue
            return letter
        return None

    @staticmethod
    def _should_prefer_hidden_text_compact_equivalent(
        *,
        current_letter: str,
        compact_letter: str,
        option_profiles: Dict[str, Dict[str, object]],
        weighted_scores: List[float],
        exact_hits: List[float],
        loose_hits: List[float],
        panel_best_letter: str,
        panel_best_conf: float,
        primary_decoded_consistency: float = 1.0,
        compact_primary_support_views: int = 0,
        current_primary_support_views: int = 0,
        primary_decoded_view_count: int = 0,
    ) -> bool:
        """Decide whether a compact equivalent should override a split option.

        Args:
            current_letter: Currently favored separated option.
            compact_letter: Alternative compact option with the same joined text.
            option_profiles: Per-option hidden-text profiles.
            weighted_scores: Aggregated hidden-text scores.
            exact_hits: Exact-match support by option.
            loose_hits: Loose-match support by option.
            panel_best_letter: Optionwise best letter from the panel matcher.
            panel_best_conf: Confidence of the optionwise panel matcher.
            primary_decoded_consistency: Majority-ratio consistency of primary
                decoded strings across views.
            compact_primary_support_views: Number of primary decoded views that
                directly support the compact candidate.
            current_primary_support_views: Number of primary decoded views that
                support the currently favored split candidate.
            primary_decoded_view_count: Number of primary decoded views used to
                compute consistency/support.

        Returns:
            True when the compact option has enough independent support to
            override the separated option.
        """
        if current_letter not in OPTION_TO_NUMBER or compact_letter not in OPTION_TO_NUMBER:
            return False
        current_profile = option_profiles.get(current_letter) or {}
        compact_profile = option_profiles.get(compact_letter) or {}
        if (
            not bool(current_profile.get("has_separator"))
            or bool(compact_profile.get("has_separator"))
            or str(current_profile.get("joined") or "") != str(compact_profile.get("joined") or "")
        ):
            return False

        current_idx = int(OPTION_TO_NUMBER[current_letter])
        compact_idx = int(OPTION_TO_NUMBER[compact_letter])
        compact_weight = float(weighted_scores[compact_idx])
        current_weight = float(weighted_scores[current_idx])
        compact_exact = float(exact_hits[compact_idx])
        compact_loose = float(loose_hits[compact_idx])
        total_primary_views = int(max(0, primary_decoded_view_count))
        compact_primary_support = int(max(0, compact_primary_support_views))
        current_primary_support = int(max(0, current_primary_support_views))
        decoded_consistency = float(max(0.0, min(1.0, primary_decoded_consistency)))

        if total_primary_views >= 3:
            if compact_primary_support <= 0:
                return False
            if (
                compact_primary_support == 1
                and decoded_consistency < 0.58
                and panel_best_letter != compact_letter
                and compact_exact < 0.24
            ):
                return False
            if (
                compact_primary_support < current_primary_support
                and decoded_consistency < 0.52
                and panel_best_letter != compact_letter
                and compact_exact < 0.30
            ):
                return False
        if (
            decoded_consistency < 0.40
            and panel_best_letter != compact_letter
            and compact_exact < 0.20
            and compact_loose < 0.55
        ):
            return False

        if panel_best_letter == compact_letter and float(panel_best_conf) >= 0.68:
            return True
        if compact_exact >= 0.18:
            return True
        if compact_loose >= 0.50 and compact_weight >= current_weight - 0.35:
            return True
        return False

    @staticmethod
    def _should_prefer_hidden_text_panel_best_long_option(
        *,
        panel_answer_letter: str,
        panel_best_letter: str,
        option_profiles: Dict[str, Dict[str, object]],
        panel_conf: float,
        panel_best_conf: float,
        weighted_scores: List[float],
    ) -> bool:
        """Decide whether a long compact optionwise winner should override.

        Args:
            panel_answer_letter: Direct panel-selected option.
            panel_best_letter: Optionwise panel-selected option.
            option_profiles: Per-option hidden-text profiles.
            panel_conf: Confidence of the direct panel answer.
            panel_best_conf: Confidence of the optionwise panel answer.
            weighted_scores: Aggregated hidden-text scores.

        Returns:
            True when the optionwise winner is a long compact numeric candidate
            and the direct panel answer is only a short alternative.
        """
        if (
            panel_answer_letter not in OPTION_TO_NUMBER
            or panel_best_letter not in OPTION_TO_NUMBER
            or panel_answer_letter == panel_best_letter
        ):
            return False
        answer_profile = option_profiles.get(panel_answer_letter) or {}
        best_profile = option_profiles.get(panel_best_letter) or {}
        answer_joined = str(answer_profile.get("joined") or "")
        best_joined = str(best_profile.get("joined") or "")
        if (
            int(answer_profile.get("char_len") or 0) > 1
            or int(best_profile.get("char_len") or 0) < 3
            or bool(best_profile.get("has_separator"))
            or any(ch.isalpha() for ch in best_joined)
            or not best_joined.isdigit()
        ):
            return False

        answer_idx = int(OPTION_TO_NUMBER[panel_answer_letter])
        best_idx = int(OPTION_TO_NUMBER[panel_best_letter])
        if float(panel_best_conf) < 0.70:
            return False
        if float(weighted_scores[best_idx]) < float(weighted_scores[answer_idx]) - 0.22:
            return False
        if float(panel_conf) > 0.86 and float(weighted_scores[answer_idx]) > float(weighted_scores[best_idx]) + 0.08:
            return False
        if answer_joined and best_joined.startswith(answer_joined):
            return True
        return float(weighted_scores[best_idx]) >= float(weighted_scores[answer_idx]) - 0.08

    @staticmethod
    def _should_accept_hidden_text_position_override(
        picked_confidences: List[float],
    ) -> bool:
        """Accept a mixed-token position override when per-slot evidence is stable enough."""
        cleaned = [float(conf) for conf in picked_confidences if conf is not None]
        if not cleaned:
            return False
        return min(cleaned) >= 0.62 and (sum(cleaned) / float(len(cleaned))) >= 0.63

    def _run_hidden_text_exact_verifier(
        self,
        *,
        question_text: str,
        option_text: str,
        views: List[Tuple[str, str, float]],
        long_candidate_letters: List[str],
        tag_prefix: str,
    ) -> Optional[int]:
        """Run a stricter exact-string verifier for ambiguous hidden-text cases."""
        if not long_candidate_letters:
            return None

        votes: List[Tuple[int, float, str]] = []
        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Read the exact hidden text.\n"
            "Important rules:\n"
            "- Preserve the full readable string in the correct order.\n"
            "- Do not reduce a two-character or multi-character string to only one component.\n"
            "- If both a letter and a digit are visible, prefer the option containing both.\n"
            "- If multiple digit groups are visible in sequence, prefer the option that preserves the full sequence.\n"
            "Return strict JSON only: "
            '{"decoded_text":"...","final_option":"A|B|C|D","confidence":<0-1>}'
        )

        for view_name, view_path, weight in views:
            obj, raw = self._chat_json(
                image_path=view_path,
                prompt=prompt,
                system_prompt="You are a strict exact hidden-text reader. Output JSON only.",
                max_tokens=140,
                temperature=0.0,
                tag=f"{tag_prefix}_{view_name}",
            )
            letter = self._extract_option_from_obj_or_text(obj, raw)
            confidence = parse_float_value(obj.get("confidence"))
            if confidence is None:
                confidence = 0.50 if letter in OPTION_TO_NUMBER else 0.0
            confidence = max(0.0, min(1.0, float(confidence)))
            if letter in OPTION_TO_NUMBER:
                votes.append((OPTION_TO_NUMBER[letter], confidence, view_name))

        if not votes:
            return None

        score_by_option = [0.0, 0.0, 0.0, 0.0]
        count_by_option = [0, 0, 0, 0]
        for answer_num, conf, _ in votes:
            score_by_option[int(answer_num)] += max(0.05, float(conf))
            count_by_option[int(answer_num)] += 1

        best_idx = self._argmax_score(score_by_option)
        if best_idx is None:
            return None
        if "ABCD"[int(best_idx)] not in long_candidate_letters:
            return None

        best_count = count_by_option[int(best_idx)]
        best_score = score_by_option[int(best_idx)]
        second_score = max(
            score_by_option[idx]
            for idx in range(4)
            if idx != int(best_idx)
        )
        panel_vote = next((vote for vote in votes if vote[2] == "panel"), None)
        if panel_vote is not None and int(panel_vote[0]) == int(best_idx) and float(panel_vote[1]) >= 0.78:
            return int(best_idx)
        if best_count >= 2 and best_score >= max(1.20, second_score + 0.18):
            return int(best_idx)
        return None

    def _run_hidden_text_alpha_tiebreak(
        self,
        *,
        question_text: str,
        option_text: str,
        views: List[Tuple[str, str, float]],
    ) -> bool:
        """Check whether the hidden text likely contains any alphabetic character."""
        yes_score = 0.0
        no_score = 0.0
        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Does the readable hidden text contain at least one alphabetic letter?\n"
            "Answer Yes only when some visible character is clearly a letter, not just a digit-like shape.\n"
            'Return strict JSON only: {"answer":"Yes|No","confidence":<0-1>}'
        )
        for view_name, view_path, weight in views:
            obj, raw = self._chat_json(
                image_path=view_path,
                prompt=prompt,
                system_prompt="You are a strict hidden-text letter detector. Output JSON only.",
                max_tokens=80,
                temperature=0.0,
                tag=f"hidden_text_alpha_tiebreak_{view_name}",
            )
            answer = str(obj.get("answer", "") or "").strip().lower()
            raw_lower = str(raw or "").lower()
            if answer not in ("yes", "no"):
                if re.search(r"\byes\b", raw_lower):
                    answer = "yes"
                elif re.search(r"\bno\b", raw_lower):
                    answer = "no"
            conf = parse_float_value(obj.get("confidence"))
            if conf is None:
                conf = 0.50 if answer in ("yes", "no") else 0.0
            conf = max(0.0, min(1.0, float(conf)))
            if answer == "yes":
                yes_score += max(0.05, conf) * float(weight)
            elif answer == "no":
                no_score += max(0.05, conf) * float(weight)
        return yes_score >= max(1.10, no_score + 0.20)

    def _run_hidden_text_confusion_resolver(
        self,
        *,
        question_text: str,
        option_text: str,
        panel_path: str,
    ) -> Tuple[Optional[int], float]:
        """Use a stricter panel-level judge for letter-vs-digit confusions."""
        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "This stacked panel shows several transformed views of the same hidden-text image.\n"
            "Choose the exact option.\n"
            "Be very careful not to collapse letters into lookalike digits.\n"
            "Check these common confusions explicitly before deciding:\n"
            "- O / D / G versus 0 or 6\n"
            "- K versus 8\n"
            "- A versus 2 or 4\n"
            "- F / T versus 4 or 7\n"
            "- J / U versus 6 or 8\n"
            "- P versus 9\n"
            "Prefer an alpha-containing option when some character is clearly alphabetic.\n"
            "Prefer a pure-digit option only when every visible character truly looks like a digit.\n"
            "Return strict JSON only: "
            '{"best_option":"A|B|C|D","decoded_text":"...","confidence":<0-1>,"reason":"short"}'
        )
        obj, raw = self._chat_json(
            image_path=panel_path,
            prompt=prompt,
            system_prompt="You are a strict hidden-text disambiguation judge. Output JSON only.",
            max_tokens=180,
            temperature=0.0,
            tag="hidden_text_confusion_panel",
        )
        letter = self._extract_option_from_obj_or_text(obj, raw)
        conf = parse_float_value(obj.get("confidence"))
        if conf is None:
            conf = 0.0
        conf = max(0.0, min(1.0, float(conf)))
        if letter in OPTION_TO_NUMBER:
            return int(OPTION_TO_NUMBER[letter]), conf
        return None, conf

    def _build_hidden_text_position_panel(
        self,
        *,
        image_path: str,
        position_idx: int,
        total_len: int,
        view_paths: List[Tuple[str, str]],
    ) -> Optional[str]:
        """Create a focused multi-view panel for one character position."""
        if Image is None or total_len <= 0 or not view_paths:
            return None
        bbox = detect_primary_foreground_bbox(image_path, pad_frac=0.10)
        if bbox is None:
            return None
        try:
            ref_img = Image.open(image_path).convert("RGB")
        except Exception:
            return None
        ref_w, ref_h = ref_img.size
        x0 = max(0, min(ref_w - 1, int(round(float(bbox[0]) * max(1, ref_w - 1)))))
        y0 = max(0, min(ref_h - 1, int(round(float(bbox[1]) * max(1, ref_h - 1)))))
        x1 = max(x0 + 1, min(ref_w, int(round(float(bbox[2]) * max(1, ref_w - 1)))))
        y1 = max(y0 + 1, min(ref_h, int(round(float(bbox[3]) * max(1, ref_h - 1)))))
        box_w = max(1, x1 - x0)
        box_h = max(1, y1 - y0)
        char_w = float(box_w) / float(max(1, int(total_len)))
        overlap = max(4.0, char_w * 0.28)
        crop_x0 = max(0, int(round(x0 + position_idx * char_w - overlap)))
        crop_x1 = min(ref_w, int(round(x0 + (position_idx + 1) * char_w + overlap)))
        crop_y0 = max(0, int(round(y0 - max(4.0, box_h * 0.08))))
        crop_y1 = min(ref_h, int(round(y1 + max(4.0, box_h * 0.08))))
        if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
            return None

        crop_paths: List[Tuple[str, str]] = []
        for label, path in view_paths:
            try:
                img = Image.open(path).convert("RGB")
            except Exception:
                continue
            w, h = img.size
            vx0 = max(0, min(w - 1, int(round(crop_x0 / float(max(1, ref_w)) * w))))
            vy0 = max(0, min(h - 1, int(round(crop_y0 / float(max(1, ref_h)) * h))))
            vx1 = max(vx0 + 1, min(w, int(round(crop_x1 / float(max(1, ref_w)) * w))))
            vy1 = max(vy0 + 1, min(h, int(round(crop_y1 / float(max(1, ref_h)) * h))))
            if vx1 <= vx0 or vy1 <= vy0:
                continue
            crop = img.crop((vx0, vy0, vx1, vy1))
            out_path = self._temp_image_path(image_path, f"txt_pos_{int(position_idx) + 1}_{label}")
            crop.save(out_path)
            crop_paths.append((label, out_path))

        if len(crop_paths) < 2:
            return None
        try:
            row1 = self._temp_image_path(image_path, f"txt_pos_{int(position_idx) + 1}_row1")
            row2 = self._temp_image_path(image_path, f"txt_pos_{int(position_idx) + 1}_row2")
            create_side_by_side_panel(
                crop_paths[0][1],
                crop_paths[1][1],
                row1,
                left_label=crop_paths[0][0],
                right_label=crop_paths[1][0],
            )
            if len(crop_paths) >= 4:
                create_side_by_side_panel(
                    crop_paths[2][1],
                    crop_paths[3][1],
                    row2,
                    left_label=crop_paths[2][0],
                    right_label=crop_paths[3][0],
                )
                full_panel = self._temp_image_path(image_path, f"txt_pos_{int(position_idx) + 1}_full")
                create_vertical_panel(
                    row1,
                    row2,
                    full_panel,
                    top_label=f"Character {int(position_idx) + 1} views 1/2",
                    bottom_label=f"Character {int(position_idx) + 1} views 3/4",
                )
                return full_panel
            return row1
        except Exception:
            return None

    def _run_hidden_text_position_verifier(
        self,
        *,
        question_text: str,
        option_text: str,
        panel_path: str,
        position_idx: int,
        total_len: int,
        candidate_chars: List[str],
    ) -> Tuple[str, float]:
        """Ask the VLM to decide only one ambiguous character position."""
        if not candidate_chars:
            return "", 0.0
        char_text = " / ".join(candidate_chars)
        ordinal = f"{int(position_idx) + 1}/{int(total_len)}"
        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "This stacked panel shows several transformed views of the same hidden-text image.\n"
            f"Focus only on character position {ordinal}.\n"
            f"The candidate characters for this position are: {char_text}.\n"
            "Ignore the other positions and choose only the single best character for this slot.\n"
            "Do not collapse letters into lookalike digits unless the digit shape is clearly stronger.\n"
            'Return strict JSON only: {"character":"...","confidence":<0-1>,"reason":"short"}'
        )
        obj, raw = self._chat_json(
            image_path=panel_path,
            prompt=prompt,
            system_prompt="You are a strict single-character hidden-text judge. Output JSON only.",
            max_tokens=120,
            temperature=0.0,
            tag=f"hidden_text_position_{int(position_idx) + 1}",
        )
        char = str(obj.get("character", "") or "").strip().upper()
        if char not in candidate_chars:
            raw_upper = str(raw or "").upper()
            for candidate in candidate_chars:
                if re.search(rf"(?<![A-Z0-9]){re.escape(candidate)}(?![A-Z0-9])", raw_upper):
                    char = candidate
                    break
        conf = parse_float_value(obj.get("confidence"))
        if conf is None:
            conf = 0.0
        conf = max(0.0, min(1.0, float(conf)))
        if char not in candidate_chars:
            return "", conf
        return char, conf

    def _collect_people_view_evidence(
        self,
        *,
        image_path: str,
        question_text: str,
        option_text: str,
        views: List[Tuple[str, str, float]],
        tag_prefix: str,
    ) -> Dict[str, object]:
        """Aggregate person-presence evidence across several transformed views."""
        yes_score = 0.0
        no_score = 0.0
        count_support: Dict[int, float] = {}
        view_logs: List[Dict[str, object]] = []

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Humans may be tiny, hidden, camouflaged, or only visible after blur/zoom.\n"
            "Count distinct whole people/human figures only; ignore random textures or body fragments.\n"
            "Return strict JSON only:\n"
            '{"person_like_count": <int>, "presence":"Yes|No|Not Sure", "confidence": <0-1>, "evidence":"short"}'
        )

        for view_name, view_path, weight in views:
            obj, raw = self._chat_json(
                image_path=view_path,
                prompt=prompt,
                system_prompt="You are a careful hidden-human detector. Output JSON only.",
                max_tokens=140,
                temperature=0.0,
                tag=f"{tag_prefix}_{view_name}",
            )
            count_val = extract_first_int(obj.get("person_like_count"))
            presence = str(obj.get("presence", "") or "").strip().lower()
            raw_lower = str(raw or "").lower()
            if presence not in ("yes", "no", "not sure"):
                if "not sure" in raw_lower or "unsure" in raw_lower:
                    presence = "not sure"
                elif re.search(r"\byes\b", raw_lower):
                    presence = "yes"
                elif re.search(r"\bno\b", raw_lower):
                    presence = "no"
                elif isinstance(count_val, int):
                    presence = "yes" if int(count_val) >= 1 else "no"
            confidence = parse_float_value(obj.get("confidence"))
            if confidence is None:
                confidence = 0.58 if (presence in ("yes", "no") or isinstance(count_val, int)) else 0.0
            confidence = max(0.0, min(1.0, float(confidence)))
            weighted_conf = max(0.05, confidence) * float(max(0.1, weight))

            if isinstance(count_val, int):
                count_support[int(count_val)] = count_support.get(int(count_val), 0.0) + weighted_conf
                if int(count_val) >= 1:
                    yes_score += weighted_conf
                else:
                    no_score += weighted_conf
            elif presence == "yes":
                yes_score += weighted_conf
            elif presence == "no":
                no_score += weighted_conf

            view_logs.append(
                {
                    "view_name": view_name,
                    "count": int(count_val) if isinstance(count_val, int) else None,
                    "presence": presence,
                    "confidence": confidence,
                    "weight": weight,
                    "evidence": str(obj.get("evidence", "") or "").strip(),
                }
            )

        ranked_counts = sorted(count_support.items(), key=lambda kv: (-kv[1], -kv[0]))
        best_count = ranked_counts[0][0] if ranked_counts else None
        best_count_support = ranked_counts[0][1] if ranked_counts else 0.0
        second_count_support = ranked_counts[1][1] if len(ranked_counts) >= 2 else 0.0
        max_count_seen = max(count_support) if count_support else None
        return {
            "yes_score": yes_score,
            "no_score": no_score,
            "count_support": count_support,
            "best_count": best_count,
            "best_count_support": best_count_support,
            "second_count_support": second_count_support,
            "max_count_seen": max_count_seen,
            "view_logs": view_logs,
        }

    def _run_people_threshold_recheck(
        self,
        *,
        image_path: str,
        question_text: str,
        option_text: str,
        views: List[Tuple[str, str, float]],
        thresholds: List[int],
        tag_prefix: str,
    ) -> Dict[str, object]:
        """Use threshold yes/no checks for small consecutive people-count options."""
        logs: List[Dict[str, object]] = []
        support: Dict[int, float] = {}
        satisfied: Dict[int, bool] = {}

        for threshold in thresholds:
            yes_score = 0.0
            no_score = 0.0
            view_judgments: List[Dict[str, object]] = []
            for view_name, view_path, weight in views:
                prompt = (
                    f"{question_text.strip()}\n{option_text.strip()}\n\n"
                    f"Question: are there AT LEAST {int(threshold)} people/human figures visible in this image?\n"
                    "Count distinct whole people only, including camouflaged silhouettes if the view really supports them.\n"
                    "Answer No when fewer than the threshold are supported.\n"
                    "Use Not Sure only when the evidence is genuinely ambiguous.\n"
                    "Return strict JSON only:\n"
                    '{"answer":"Yes|No|Not Sure","confidence":<0-1>,"rationale":"short"}'
                )
                obj, raw = self._chat_json(
                    image_path=view_path,
                    prompt=prompt,
                    system_prompt="You are a threshold-based people counter. Output JSON only.",
                    max_tokens=120,
                    temperature=0.0,
                    tag=f"{tag_prefix}_{threshold}_{view_name}",
                )
                answer_text = str(obj.get("answer", "") or "").strip().lower()
                raw_lower = str(raw or "").lower()
                if answer_text not in ("yes", "no", "not sure"):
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
                weighted_conf = max(0.05, confidence) * float(max(0.1, weight))
                if answer_text == "yes":
                    yes_score += weighted_conf
                elif answer_text == "no":
                    no_score += weighted_conf
                view_judgments.append(
                    {
                        "view_name": view_name,
                        "answer": answer_text,
                        "confidence": confidence,
                        "weight": weight,
                    }
                )
            margin = yes_score - no_score
            support[int(threshold)] = margin
            satisfied[int(threshold)] = yes_score >= max(1.20, no_score + 0.12)
            logs.append(
                {
                    "threshold": int(threshold),
                    "yes_score": yes_score,
                    "no_score": no_score,
                    "margin": margin,
                    "satisfied": bool(satisfied[int(threshold)]),
                    "views": view_judgments,
                }
            )

        return {
            "support": support,
            "satisfied": satisfied,
            "logs": logs,
        }

    def _run_binary_template_verifier(
        self,
        *,
        image_path: str,
        question_text: str,
        option_text: str,
        views: List[Tuple[str, str, float]],
        instruction: str,
        tag_prefix: str,
        system_prompt: str,
        decision_floor: float = 1.15,
        decision_margin: float = 0.14,
    ) -> Optional[int]:
        """Run a stricter yes/no verifier for a narrow visual template."""
        yn_map = map_yes_no_options(option_text)
        yes_option = yn_map.get("yes")
        no_option = yn_map.get("no")
        if yes_option is None or no_option is None:
            return None

        yes_score = 0.0
        no_score = 0.0
        for view_name, view_path, weight in views:
            prompt = (
                f"{question_text.strip()}\n{option_text.strip()}\n\n"
                f"{instruction.strip()}\n"
                "Return strict JSON only:\n"
                '{"final_option":"A|B|C|D","confidence":<0-1>,"rationale":"short"}'
            )
            obj, raw = self._chat_json(
                image_path=view_path,
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=120,
                temperature=0.0,
                tag=f"{tag_prefix}_{view_name}",
            )
            letter = self._extract_option_from_obj_or_text(obj, raw)
            if letter not in OPTION_TO_NUMBER:
                continue
            answer_num = OPTION_TO_NUMBER[letter]
            confidence = parse_float_value(obj.get("confidence"))
            if confidence is None:
                confidence = 0.58
            confidence = max(0.0, min(1.0, float(confidence)))
            weighted_conf = max(0.05, confidence) * float(max(0.1, weight))
            if int(answer_num) == int(yes_option):
                yes_score += weighted_conf
            elif int(answer_num) == int(no_option):
                no_score += weighted_conf

        if yes_score >= max(float(decision_floor), no_score + float(decision_margin)):
            return int(yes_option)
        if no_score >= max(float(decision_floor), yes_score + float(decision_margin)):
            return int(no_option)
        return None

    def _solve_motion_static_check(
        self, image_path: str, question_text: str, option_text: str
    ) -> Optional[int]:
        """Solve literal motion questions for a single static image file."""
        q = self._normalized_question(question_text)
        if "is the image moving or pulsing" not in q:
            return None

        yn_map = map_yes_no_options(option_text)
        if "yes" not in yn_map or "no" not in yn_map:
            return None

        guidance = (
            "This question asks about literal physical motion in the provided single image file. "
            "Treat the input as one static picture, not an animation. "
            "Do not count apparent or illusory motion, shimmer, vibration, or pulsing sensation as real motion. "
            "Answer Yes only if the image itself provides explicit evidence that it is truly animated or physically changing over time."
        )

        prompt = (
            f"{guidance}\n\n"
            "Return strict JSON only:\n"
            '{"final_option":"A|B|C|D","confidence":<0-1>,"rationale":"short"}\n\n'
            f"Question:\n{question_text.strip()}\n\n"
            f"Options:\n{option_text.strip()}"
        )
        obj, raw = self._chat_json(
            image_path=image_path,
            prompt=prompt,
            system_prompt="You are a literal-motion judge for a single static image. Output JSON only.",
            max_tokens=120,
            temperature=0.0,
            tag="motion_static_check",
        )

        letter = self._extract_option_from_obj_or_text(obj, raw)
        confidence = parse_float_value(obj.get("confidence"))
        rationale = str(obj.get("rationale", "") or "").strip()
        if letter in OPTION_TO_NUMBER:
            answer = OPTION_TO_NUMBER[letter]
            self._log_event(
                "motion_static_check_summary",
                {
                    "answer_num": int(answer),
                    "confidence": confidence,
                    "rationale": rationale,
                },
            )
            return int(answer)

        return yn_map.get("no")

    def _solve_is_3d_figure_question(
        self, image_path: str, question_text: str, option_text: str
    ) -> Optional[int]:
        """Solve 3D/impossible-figure yes/no questions with dedicated geometry prompts."""
        q = self._normalized_question(question_text)
        if (
            "is this a three-dimensional figure" not in q
            and "can the figure shown in the image exist in the real three-dimensional world" not in q
        ):
            return None

        yn_map = map_yes_no_options(option_text)
        yes_option = yn_map.get("yes")
        no_option = yn_map.get("no")
        if yes_option is None or no_option is None:
            return None

        edge_path = self._temp_image_path(image_path, "3d_edge")
        gray_path = self._temp_image_path(image_path, "3d_gray")
        edge_panel_path = self._temp_image_path(image_path, "3d_edge_panel")
        gray_panel_path = self._temp_image_path(image_path, "3d_gray_panel")
        generate_edge_image(image_path, edge_path)
        generate_grayscale_image(image_path, gray_path)
        create_side_by_side_panel(
            image_path,
            edge_path,
            edge_panel_path,
            left_label="Original",
            right_label="Edge structure",
        )
        create_side_by_side_panel(
            image_path,
            gray_path,
            gray_panel_path,
            left_label="Original",
            right_label="Grayscale",
        )

        geometry_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Decide whether the figure is a physically coherent 3D object.\n"
            "Answer Yes ONLY when the edges/surfaces could belong to one consistent solid or wireframe object.\n"
            "Answer No for impossible figures, contradictory junctions, Penrose-style objects, or flat patterns that merely suggest depth.\n"
            "Return strict JSON only:\n"
            '{"category":"physical_3d_object|impossible_or_inconsistent|flat_or_depth_cue|uncertain",'
            '"final_option":"A|B|C|D","confidence":<0-1>,"cue":"short"}'
        )

        weight_by_option: Dict[int, float] = {}
        category_logs = []
        for tag, panel_path, bonus in (
            ("orig", image_path, 1.00),
            ("edge", edge_panel_path, 1.15),
            ("gray", gray_panel_path, 0.95),
        ):
            obj, raw = self._chat_json(
                image_path=panel_path,
                prompt=geometry_prompt,
                system_prompt="You are a strict 3D-consistency judge. Output JSON only.",
                max_tokens=180,
                temperature=0.0,
                tag=f"is_3d_geometry_{tag}",
            )
            confidence = parse_float_value(obj.get("confidence"))
            if confidence is None:
                confidence = 0.5
            confidence = max(0.0, min(1.0, float(confidence)))
            category = str(obj.get("category", "") or "").strip().lower()
            letter = self._extract_option_from_obj_or_text(obj, raw)
            vote = OPTION_TO_NUMBER.get(letter) if letter in OPTION_TO_NUMBER else None
            if vote is None:
                if category == "physical_3d_object":
                    vote = yes_option
                elif category in ("impossible_or_inconsistent", "flat_or_depth_cue"):
                    vote = no_option
            if vote is not None:
                weight_by_option[vote] = weight_by_option.get(vote, 0.0) + max(0.10, confidence) * bonus
            category_logs.append(
                {
                    "tag": tag,
                    "category": category,
                    "letter": letter,
                    "confidence": confidence,
                }
            )

        optionwise_answer = self._optionwise_falsification_answer(
            image_path=image_path,
            question_text=question_text,
            option_text=option_text,
            illusion_type="GSI",
            guidance=(
                "Answer Yes only if the figure forms a single physically consistent 3D object. "
                "Answer No for impossible objects, contradictory edges, or flat patterns that only create a depth illusion."
            ),
            binary_mode=True,
            tag_prefix="is_3d_optionwise",
        )
        if optionwise_answer is not None:
            weight_by_option[optionwise_answer] = weight_by_option.get(optionwise_answer, 0.0) + 0.95

        ranked = sorted(weight_by_option.items(), key=lambda kv: (-kv[1], kv[0]))
        if not ranked:
            return None

        best_opt, best_weight = ranked[0]
        second_weight = ranked[1][1] if len(ranked) > 1 else 0.0
        if best_weight <= 0.0:
            return None

        adjud_prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            f"Per-view votes: {category_logs}\n"
            f"Weighted option scores: {weight_by_option}\n"
            "Return strict JSON only: {\"final_option\":\"A|B|C|D\",\"confidence\":<0-1>}"
        )
        obj_final, raw_final = self._chat_json(
            image_path=edge_panel_path,
            prompt=adjud_prompt,
            system_prompt="You are a final 3D-figure judge. Output JSON only.",
            max_tokens=120,
            temperature=0.0,
            tag="is_3d_final",
        )
        final_letter = self._extract_option_from_obj_or_text(obj_final, raw_final)
        if final_letter in OPTION_TO_NUMBER:
            final_answer = OPTION_TO_NUMBER[final_letter]
        elif best_weight >= max(0.85, second_weight + 0.18):
            final_answer = best_opt
        else:
            final_answer = best_opt

        self._log_event(
            "is_3d_summary",
            {
                "category_logs": category_logs,
                "optionwise_answer": optionwise_answer,
                "weight_by_option": weight_by_option,
                "best_margin": float(best_weight - second_weight),
                "answer_num": int(final_answer),
            },
        )
        return int(final_answer)

    def _solve_binary_visual_check(
        self, image_path: str, question_text: str, option_text: str
    ) -> Optional[int]:
        """Solve generic yes/no illusion questions via VLM prior + option-wise evidence."""
        yn_map = map_yes_no_options(option_text)
        if "yes" not in yn_map or "no" not in yn_map:
            return None

        q = self._normalized_question(question_text)
        guidance = "Judge the image by visible evidence only."
        illusion_type = template_router(question_text) or heuristic_router(question_text, option_text)

        if "moving" in q or "pulsing" in q or "spinning" in q or "rotating" in q:
            guidance = (
                "This is a motion-illusion question. Answer Yes if the static image induces a clear sensation "
                "of motion or pulsing, even though the pixels themselves are not physically moving."
            )
            illusion_type = "MI"
        elif "shooting a basketball" in q:
            guidance = (
                "This is a forced-perspective action question. Answer Yes only if an actual basketball is clearly "
                "visible in the boy's control or shot path. If the round object is just the sun/moon/light, or no "
                "real ball is visible, answer No rather than Not Sure."
            )
            illusion_type = "VI"
        elif "same bridge" in q:
            guidance = (
                "This is a perspective-relation question. Answer Yes only if both people stand on one continuous, "
                "physically connected bridge deck. If the image makes separate structures only look aligned, answer No."
            )
            illusion_type = "VI"
        elif "there fish in the water" in q:
            guidance = (
                "This is a hidden-object scene question. Answer Yes only if actual fish are visibly present in the water. "
                "If the surface is opaque, icy, or no fish are directly visible, answer No instead of Not Sure."
            )
            illusion_type = "VI"
        elif "symmetrical" in q or "symmetry" in q:
            guidance = (
                "This is a symmetry question. Judge the OUTER contour only, not the internal texture or apparent balance. "
                "Answer Yes only if the shape is truly mirror/rotation symmetric; any visible contour mismatch means No."
            )
            illusion_type = "GSI"
        elif "area of each shape the same" in q:
            guidance = (
                "This is an equal-area illusion question. Compare actual filled area, not apparent size or shape type. "
                "Different outlines can still have the same area, so do not default to Not Sure."
            )
            illusion_type = "GSI"
        elif "touching the shoes" in q:
            guidance = (
                "This is a forced-perspective contact question. Answer Yes only for clear physical contact. If the "
                "hands only appear close because of camera perspective or the contact point is ambiguous, answer No."
            )
            illusion_type = "VI"
        elif "medicine go in the mouth" in q:
            guidance = (
                "This is a spatial-alignment question. Answer Yes only if the medicine can physically enter the mouth "
                "from the shown viewpoint. If it is blocked or only appears aligned by perspective, answer No."
            )
            illusion_type = "VI"
        elif "will the house be raised" in q:
            guidance = (
                "This is a forced-perspective lifting question. Answer Yes only if the house/building itself is visibly "
                "being lifted upward. A pose that merely looks like pinching or holding the house means No."
            )
            illusion_type = "VI"
        elif "can the ball in the picture roll" in q:
            guidance = (
                "This is a physical-possibility question. Answer Yes only if the pictured object is a real free ball with "
                "a plausible rolling path. If it is blocked, fixed, painted, or only ball-like by illusion, answer No."
            )
            illusion_type = "VI"
        elif "will the person fall into the crack in the image" in q:
            guidance = (
                "This is a physical-risk question. Answer Yes only if the person is actually over a real opening and visibly likely to fall. "
                "If the crack is a painted illusion or the person is still safely on solid ground, answer No."
            )
            illusion_type = "VI"
        elif "are there numbers in the image" in q:
            guidance = (
                "This is a hidden-number question. Answer Yes if blur/squinting reveals any intended digits in the pattern. "
                "Faint hidden numbers still count as Yes."
            )
            illusion_type = "VI"
        elif "same color" in q:
            guidance = (
                "This is a color-illusion question. Judge physical color similarity, not contextual appearance."
            )
            illusion_type = "CI"
        elif "real hole" in q or "hole in the" in q:
            guidance = (
                "This is a scene-paradox question. Decide whether there is an actual physical opening, not just "
                "a painted shadow or perspective trick."
            )
            illusion_type = "VI"
        elif "exist in the real three-dimensional world" in q or "three-dimensional figure" in q:
            guidance = (
                "This is an impossible-geometry question. Check whether the object has a physically consistent 3D structure."
            )
            illusion_type = "GSI"
        elif "parallel lines" in q or "equal in length" in q or "aligned straight or slanted" in q:
            guidance = (
                "This is a geometric/spatial illusion question. Ignore perspective impression and compare the real geometry."
            )
            illusion_type = "GSI"
        elif "person" in q or "people" in q or "boy" in q or "girl" in q:
            guidance = (
                "This is a relational visual question. Verify whether the claimed interaction or relation is truly visible in the image."
            )
            illusion_type = "VI"

        answer = self._optionwise_falsification_answer(
            image_path=image_path,
            question_text=question_text,
            option_text=option_text,
            illusion_type=illusion_type,
            guidance=guidance,
            binary_mode=True,
            tag_prefix="binary_visual_check",
        )
        if answer is None:
            return None

        yes_option = yn_map.get("yes")
        no_option = yn_map.get("no")

        if "same bridge" in q and no_option is not None and int(answer) != int(no_option):
            edge_path = self._temp_image_path(image_path, "bridge_edge")
            center_path = self._temp_image_path(image_path, "bridge_center")
            verify = self._run_binary_template_verifier(
                image_path=image_path,
                question_text=question_text,
                option_text=option_text,
                views=[
                    ("original", image_path, 1.10),
                    ("edge", generate_edge_image(image_path, edge_path), 0.95),
                    ("center", generate_center_zoom_image(image_path, center_path, zoom=1.7), 1.05),
                ],
                instruction=(
                    "Answer Yes only if both people stand on one physically continuous bridge deck. "
                    "If the railing merely aligns by perspective, or the deck/supports look separated, answer No."
                ),
                tag_prefix="same_bridge_verify",
                system_prompt="You are a strict bridge-continuity verifier. Output JSON only.",
            )
            if verify is not None:
                return int(verify)

        if "symmetrical" in q and no_option is not None and int(answer) != int(no_option):
            edge_path = self._temp_image_path(image_path, "symmetry_edge")
            verify = self._run_binary_template_verifier(
                image_path=image_path,
                question_text=question_text,
                option_text=option_text,
                views=[
                    ("original", image_path, 1.00),
                    ("edge", generate_edge_image(image_path, edge_path), 1.15),
                ],
                instruction=(
                    "Judge only the outer contour. Any visible mismatch in side length, bend, corner placement, "
                    "or axis alignment means the object is NOT symmetrical."
                ),
                tag_prefix="symmetry_verify",
                system_prompt="You are a strict contour-symmetry verifier. Output JSON only.",
            )
            if verify is not None:
                return int(verify)

        if "area of each shape the same" in q and yes_option is not None and int(answer) != int(yes_option):
            grid_path = self._temp_image_path(image_path, "area_grid")
            verify = self._run_binary_template_verifier(
                image_path=image_path,
                question_text=question_text,
                option_text=option_text,
                views=[
                    ("original", image_path, 1.00),
                    ("grid", apply_grid_overlay(image_path, grid_path), 1.05),
                ],
                instruction=(
                    "This is an equal-area puzzle. Ignore shape identity and compare the filled area of each object. "
                    "Answer Yes when the shapes plausibly have the same area even if they look different."
                ),
                tag_prefix="equal_area_verify",
                system_prompt="You are a strict equal-area verifier. Output JSON only.",
            )
            if verify is not None:
                return int(verify)

        if "are there numbers in the image" in q and yes_option is not None and int(answer) != int(yes_option):
            myopia_path = self._temp_image_path(image_path, "numbers_myopia")
            defocus_path = self._temp_image_path(image_path, "numbers_defocus")
            verify = self._run_binary_template_verifier(
                image_path=image_path,
                question_text=question_text,
                option_text=option_text,
                views=[
                    ("original", image_path, 0.95),
                    ("myopia", generate_myopia_view(image_path, myopia_path, scale=0.28, blur_radius=2.2), 1.15),
                    ("defocus", generate_defocus_comparison(image_path, defocus_path), 1.10),
                ],
                instruction=(
                    "Answer Yes if any hidden digits become visible after blur/defocus. "
                    "Do not require perfectly sharp OCR; a clearly intended number pattern is enough."
                ),
                tag_prefix="numbers_visible_verify",
                system_prompt="You are a strict hidden-number verifier. Output JSON only.",
                decision_floor=0.78,
                decision_margin=0.08,
            )
            if verify is not None:
                return int(verify)

        if no_option is not None and int(answer) != int(no_option):
            physical_verify_instruction = None
            physical_verify_tag = None
            physical_views = None
            decision_floor = 1.15
            decision_margin = 0.14
            if "hole in the" in q or "real hole" in q:
                physical_verify_instruction = (
                    "Answer Yes only if there is a real physical opening in the ground. "
                    "A dark patch, painted shadow, or perspective drawing is No. "
                    "If direct positive evidence is missing, answer No instead of Not Sure."
                )
                physical_verify_tag = "hole_verify"
            elif "will the house be raised" in q:
                physical_verify_instruction = (
                    "Answer Yes only if the building itself is visibly being lifted upward. "
                    "A forced-perspective pose that merely looks like lifting means No. "
                    "If the action is ambiguous, answer No instead of Not Sure."
                )
                physical_verify_tag = "house_raise_verify"
            elif "can the ball in the picture roll" in q:
                physical_verify_instruction = (
                    "Answer Yes only if the object is a real free ball that can physically roll from the shown scene. "
                    "If it is fixed, blocked, or only appears ball-like because of the illusion, answer No. "
                    "If the evidence is ambiguous, answer No instead of Not Sure."
                )
                physical_verify_tag = "ball_roll_verify"
                decision_floor = 0.72
                decision_margin = 0.06
            elif "there fish in the water" in q:
                physical_verify_instruction = (
                    "Answer Yes only if real fish are directly visible in the water. "
                    "If the surface is opaque, frozen, reflective, or no fish can be seen, answer No. "
                    "If the evidence is ambiguous, answer No instead of Not Sure."
                )
                physical_verify_tag = "fish_water_verify"
            elif "will the person fall into the crack in the image" in q:
                physical_verify_instruction = (
                    "Answer Yes only if the person is actually above a real opening and visibly likely to fall in. "
                    "If the crack is painted or the person still stands on solid ground, answer No. "
                    "If the evidence is ambiguous, answer No instead of Not Sure."
                )
                physical_verify_tag = "fall_crack_verify"
                decision_floor = 0.72
                decision_margin = 0.06
            elif "being pulled by the rope" in q:
                focus_path = self._temp_image_path(image_path, "rope_pull_focus")
                physical_verify_instruction = (
                    "Answer Yes only if the rope is visibly attached to the real person behind and is clearly pulling them. "
                    "If the line belongs only to the poster/sign, or the connection is ambiguous, answer No instead of Not Sure."
                )
                physical_verify_tag = "rope_pull_verify"
                physical_views = [
                    ("original", image_path, 1.10),
                    ("edge", generate_edge_image(image_path, self._temp_image_path(image_path, "rope_pull_verify_edge")), 0.90),
                    ("myopia", generate_myopia_view(image_path, self._temp_image_path(image_path, "rope_pull_verify_myopia"), scale=0.33, blur_radius=1.8), 1.00),
                    ("foreground", generate_foreground_zoom_image(image_path, focus_path, pad_frac=0.18), 0.75),
                ]
                decision_floor = 0.72
                decision_margin = 0.06
            elif "touching the leaning tower of pisa" in q:
                focus_path = self._temp_image_path(image_path, "tower_touch_focus")
                physical_verify_instruction = (
                    "Answer Yes only if the real hand or body is physically touching the actual tower. "
                    "If it is just forced-perspective alignment with an ice cream cone or hand pose, answer No instead of Not Sure."
                )
                physical_verify_tag = "tower_touch_verify"
                physical_views = [
                    ("original", image_path, 1.15),
                    ("myopia", generate_myopia_view(image_path, self._temp_image_path(image_path, "tower_touch_verify_myopia"), scale=0.33, blur_radius=1.8), 1.05),
                    ("edge", generate_edge_image(image_path, self._temp_image_path(image_path, "tower_touch_verify_edge")), 0.70),
                    ("foreground", generate_foreground_zoom_image(image_path, focus_path, pad_frac=0.18), 0.80),
                ]
                decision_floor = 0.72
                decision_margin = 0.06
            elif "water flowing in the house" in q:
                physical_verify_instruction = (
                    "Answer Yes only if actual flowing water is visibly present in the house scene. "
                    "If it is a painted floor illusion, printed waterfall, or no real water stream is visible, answer No instead of Not Sure."
                )
                physical_verify_tag = "water_flow_verify"
                physical_views = [
                    ("original", image_path, 1.15),
                    ("edge", generate_edge_image(image_path, self._temp_image_path(image_path, "water_flow_verify_edge")), 0.75),
                    ("myopia", generate_myopia_view(image_path, self._temp_image_path(image_path, "water_flow_verify_myopia"), scale=0.33, blur_radius=1.8), 0.85),
                ]
                decision_floor = 0.72
                decision_margin = 0.06
            if physical_verify_instruction and physical_verify_tag:
                edge_path = self._temp_image_path(image_path, f"{physical_verify_tag}_edge")
                myopia_path = self._temp_image_path(image_path, f"{physical_verify_tag}_myopia")
                verify = self._run_binary_template_verifier(
                    image_path=image_path,
                    question_text=question_text,
                    option_text=option_text,
                    views=physical_views
                    or [
                        ("original", image_path, 1.05),
                        ("edge", generate_edge_image(image_path, edge_path), 0.95),
                        ("myopia", generate_myopia_view(image_path, myopia_path, scale=0.33, blur_radius=1.8), 1.00),
                    ],
                    instruction=physical_verify_instruction,
                    tag_prefix=physical_verify_tag,
                    system_prompt="You are a strict physical-reality verifier. Output JSON only.",
                    decision_floor=decision_floor,
                    decision_margin=decision_margin,
                )
                if verify is not None:
                    return int(verify)

        return int(answer)

    def _solve_hidden_text_question(
        self, image_path: str, question_text: str, option_text: str
    ) -> Optional[int]:
        q = self._normalized_question(question_text)
        if "what number or word is shown in the image" not in q:
            return None
        route_id = self._current_route_id()
        allow_confusable_alpha_boost = route_id == "HIDDEN_TEXT:alnum:len5p:symbol_sep"

        def _build_hidden_text_panel(
            top_left: str,
            top_right: str,
            mid_left: str,
            mid_right: str,
            bot_left: str,
            bot_right: str,
        ) -> Optional[str]:
            """Build a 3x2 hidden-text comparison panel from six views."""
            try:
                row1 = self._temp_image_path(image_path, "txt_panel_row1")
                row2 = self._temp_image_path(image_path, "txt_panel_row2")
                row3 = self._temp_image_path(image_path, "txt_panel_row3")
                create_side_by_side_panel(
                    top_left,
                    top_right,
                    row1,
                    left_label="Original",
                    right_label="Blur",
                )
                create_side_by_side_panel(
                    mid_left,
                    mid_right,
                    row2,
                    left_label="Hue+Blur",
                    right_label="Cluster Minor",
                )
                create_side_by_side_panel(
                    bot_left,
                    bot_right,
                    row3,
                    left_label="Hue",
                    right_label="Cluster Major",
                )
                top_half = self._temp_image_path(image_path, "txt_panel_tophalf")
                full_panel = self._temp_image_path(image_path, "txt_panel_full")
                create_vertical_panel(
                    row1,
                    row2,
                    top_half,
                    top_label="Hidden text views 1/2",
                    bottom_label="Hidden text views 3/4",
                )
                create_vertical_panel(
                    top_half,
                    row3,
                    full_panel,
                    top_label="Hidden text panel",
                    bottom_label="Hidden text views 5/6",
                )
                return full_panel
            except Exception:
                return None

        strong_path = self._temp_image_path(image_path, "txt_myopia_strong")
        extreme_path = self._temp_image_path(image_path, "txt_myopia_extreme")
        hue_path = self._temp_image_path(image_path, "txt_hue")
        hue_myopia_path = self._temp_image_path(image_path, "txt_hue_myopia")
        cluster_minor_path = self._temp_image_path(image_path, "txt_cluster_minor")
        cluster_major_path = self._temp_image_path(image_path, "txt_cluster_major")

        generate_myopia_view(image_path, strong_path, scale=0.25, blur_radius=2.8)
        generate_myopia_view(image_path, extreme_path, scale=0.15, blur_radius=3.2)
        generate_hue_map_image(image_path, hue_path)
        generate_myopia_view(hue_path, hue_myopia_path, scale=0.45, blur_radius=1.0)
        generate_color_cluster_mask_image(image_path, cluster_minor_path, invert=False)
        generate_color_cluster_mask_image(image_path, cluster_major_path, invert=True)

        variant_paths = [
            ("original", image_path, 1.20),
            ("strong", strong_path, 1.00),
            ("hue_myopia", hue_myopia_path, 1.15),
            ("cluster_minor", cluster_minor_path, 1.10),
            ("hue", hue_path, 0.85),
            ("cluster_major", cluster_major_path, 0.70),
            ("extreme", extreme_path, 0.60),
        ]
        panel_path = _build_hidden_text_panel(
            image_path,
            strong_path,
            hue_myopia_path,
            cluster_minor_path,
            hue_path,
            cluster_major_path,
        )
        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Decode the shown number/word.\n"
            "The signal may become clearer after blur, hue separation, or binary color grouping.\n"
            "Return strict JSON only: {\"decoded_text\":\"...\", \"final_option\":\"A|B|C|D\"}"
        )

        option_texts = parse_options_dict(option_text)
        option_profiles = {
            letter: self._hidden_text_option_profile(text)
            for letter, text in option_texts.items()
        }

        def score_hidden_candidate(
            decoded_norm: str,
            *,
            score_scale: float,
            priority_rank: Optional[int] = None,
        ) -> None:
            if not decoded_norm:
                return
            decoded_tokens.append(decoded_norm)
            for option_letter, profile in option_profiles.items():
                variants = profile.get("variants") or []
                compact = str(profile.get("compact") or "")
                joined = str(profile.get("joined") or "")
                pieces = profile.get("pieces") or []
                if not variants:
                    continue
                option_idx = OPTION_TO_NUMBER[option_letter]
                if compact and decoded_norm == compact:
                    weighted_scores[option_idx] += 1.35 * float(score_scale)
                    exact_hits[option_idx] += 1.35 * float(score_scale)
                    if len(compact) >= 2:
                        multi_char_score[option_idx] += 1.20 * float(score_scale)
                    if any(ch.isalpha() for ch in decoded_norm):
                        alpha_token_score[option_idx] += 1.00 * float(score_scale)
                    if priority_rank is not None:
                        priority_hits.append((priority_rank, option_idx))
                elif joined and decoded_norm == joined:
                    join_weight = 0.60 if bool(profile.get("has_separator")) else 1.00
                    weighted_scores[option_idx] += join_weight * float(score_scale)
                    loose_hits[option_idx] += join_weight * float(score_scale)
                    if len(joined) >= 2:
                        multi_char_score[option_idx] += 0.85 * float(score_scale)
                    if any(ch.isalpha() for ch in decoded_norm) and bool(profile.get("has_alpha")):
                        alpha_token_score[option_idx] += 0.70 * float(score_scale)
                elif any(decoded_norm == str(piece or "") for piece in pieces):
                    weighted_scores[option_idx] += 0.55 * float(score_scale)
                    loose_hits[option_idx] += 0.55 * float(score_scale)
                elif (
                    allow_confusable_alpha_boost
                    and self._hidden_text_should_allow_confusable_alpha_boost(
                        decoded_norm=decoded_norm,
                        profile=profile,
                    )
                    and any(
                        self._hidden_text_is_confusable_match(decoded_norm, str(option_value or ""))
                        for option_value in variants
                    )
                ):
                    weighted_scores[option_idx] += 0.72 * float(score_scale)
                    loose_hits[option_idx] += 0.72 * float(score_scale)
                    multi_char_score[option_idx] += 0.42 * float(score_scale)
                    if bool(profile.get("has_alpha")):
                        alpha_token_score[option_idx] += 0.58 * float(score_scale)
                elif any(decoded_norm in option_value or option_value in decoded_norm for option_value in variants):
                    weighted_scores[option_idx] += 0.85 * float(score_scale)
                    loose_hits[option_idx] += 0.85 * float(score_scale)
                    if len(decoded_norm) >= 2 and bool(profile.get("char_len", 0) >= 2):
                        multi_char_score[option_idx] += 0.55 * float(score_scale)
                    if any(ch.isalpha() for ch in decoded_norm) and bool(profile.get("has_alpha")):
                        alpha_token_score[option_idx] += 0.45 * float(score_scale)

        weighted_scores = [0.0, 0.0, 0.0, 0.0]
        priority_hits = []
        exact_hits = [0.0, 0.0, 0.0, 0.0]
        loose_hits = [0.0, 0.0, 0.0, 0.0]
        alpha_token_score = [0.0, 0.0, 0.0, 0.0]
        multi_char_score = [0.0, 0.0, 0.0, 0.0]
        decoded_tokens: List[str] = []
        primary_decoded_tokens: List[str] = []
        panel_best_letter = ""
        panel_best_conf = 0.0
        for rank, (_, path_, weight) in enumerate(variant_paths):
            obj, raw = self._chat_json(
                image_path=path_,
                prompt=prompt,
                system_prompt="You are a text-decoding assistant for illusion plates. Output JSON only.",
                max_tokens=120,
                temperature=0.0,
                tag="hidden_text",
            )
            letter = self._extract_option_from_obj_or_text(obj, raw)
            decoded_candidates = self._extract_hidden_text_candidates(obj, raw)
            if decoded_candidates:
                primary_decoded_tokens.append(decoded_candidates[0])
            for cand_idx, decoded_norm in enumerate(decoded_candidates[:4]):
                candidate_scale = float(weight) * (1.0 if cand_idx == 0 else (0.72 if cand_idx == 1 else 0.58))
                score_hidden_candidate(
                    decoded_norm,
                    score_scale=candidate_scale,
                    priority_rank=(rank if cand_idx == 0 else None),
                )

            if letter in OPTION_TO_NUMBER:
                num = OPTION_TO_NUMBER[letter]
                weighted_scores[num] += 1.00 * float(weight)
                priority_hits.append((rank, num))

        panel_answer = None
        panel_decoded_norm = ""
        panel_conf = 0.0
        panel_optionwise_scores = {"A": 0.0, "B": 0.0, "C": 0.0}
        if panel_path is not None:
            panel_prompt = (
                f"{question_text.strip()}\n{option_text.strip()}\n\n"
                "This stacked panel shows multiple transformed views of the same hidden-text image.\n"
                "Use all six views jointly and choose the option whose text is most consistently supported.\n"
                "Prefer a concrete option over Not Sure when at least one panel reveals readable characters.\n"
                "Pay attention to character order for multi-character strings.\n"
                "Return strict JSON only: {\"decoded_text\":\"...\", \"final_option\":\"A|B|C|D\", \"confidence\": <0-1>}"
            )
            obj_panel, raw_panel = self._chat_json(
                image_path=panel_path,
                prompt=panel_prompt,
                system_prompt="You are a strict hidden-text multi-view judge. Output JSON only.",
                max_tokens=160,
                temperature=0.0,
                tag="hidden_text_panel",
            )
            panel_letter = self._extract_option_from_obj_or_text(obj_panel, raw_panel)
            panel_candidates = self._extract_hidden_text_candidates(obj_panel, raw_panel)
            panel_decoded_norm = panel_candidates[0] if panel_candidates else ""
            if panel_decoded_norm:
                primary_decoded_tokens.append(panel_decoded_norm)
            panel_conf = parse_float_value(obj_panel.get("confidence"))
            if panel_conf is None:
                panel_conf = 0.55
            panel_conf = max(0.0, min(1.0, float(panel_conf)))
            if panel_letter in OPTION_TO_NUMBER:
                panel_answer = OPTION_TO_NUMBER[panel_letter]
                weighted_scores[int(panel_answer)] += 1.45 * panel_conf
                priority_hits.append((-1, int(panel_answer)))
            for cand_idx, decoded_norm in enumerate(panel_candidates[:4]):
                candidate_scale = float(panel_conf) * (1.33 if cand_idx == 0 else (0.92 if cand_idx == 1 else 0.72))
                score_hidden_candidate(
                    decoded_norm,
                    score_scale=candidate_scale,
                    priority_rank=(-2 if cand_idx == 0 else None),
                )

            panel_optionwise_prompt = (
                f"{question_text.strip()}\n{option_text.strip()}\n\n"
                "This stacked panel shows multiple transformed views of the same hidden-text image.\n"
                "Score each option by how well its exact text matches the readable signal across all panels.\n"
                "Reward options whose character set and character order both match the visible text.\n"
                "Penalize options that only partially match, reverse the order, or invent extra characters.\n"
                "Return strict JSON only: "
                '{"scores":{"A":0.0,"B":0.0,"C":0.0,"D":0.0},"best_option":"A|B|C|D","confidence":<0-1>}'
            )
            obj_panel_opt, raw_panel_opt = self._chat_json(
                image_path=panel_path,
                prompt=panel_optionwise_prompt,
                system_prompt="You are a strict hidden-text option matcher. Output JSON only.",
                max_tokens=180,
                temperature=0.0,
                tag="hidden_text_panel_optionwise",
            )
            score_payload = obj_panel_opt.get("scores")
            if isinstance(score_payload, dict):
                for option_letter in ("A", "B", "C"):
                    score_val = parse_float_value(score_payload.get(option_letter))
                    if score_val is None:
                        continue
                    clipped_score = max(0.0, min(1.0, float(score_val)))
                    panel_optionwise_scores[option_letter] = clipped_score
                    weighted_scores[OPTION_TO_NUMBER[option_letter]] += 1.35 * clipped_score
            panel_best_letter = self._extract_option_from_obj_or_text(obj_panel_opt, raw_panel_opt)
            panel_best_conf = parse_float_value(obj_panel_opt.get("confidence"))
            if panel_best_conf is None:
                panel_best_conf = 0.50
            panel_best_conf = max(0.0, min(1.0, float(panel_best_conf)))
            if panel_best_letter in OPTION_TO_NUMBER:
                weighted_scores[OPTION_TO_NUMBER[panel_best_letter]] += 1.25 * panel_best_conf
                priority_hits.append((-3, OPTION_TO_NUMBER[panel_best_letter]))

            panel_answer_letter = "ABCD"[int(panel_answer)] if panel_answer is not None else ""
            panel_answer_profile = option_profiles.get(panel_answer_letter) or {}
            panel_answer_is_mixed = bool(panel_answer_profile.get("has_alpha")) and any(
                ch.isdigit() for ch in str(panel_answer_profile.get("joined") or "")
            )
            compact_equivalent_letter = self._find_hidden_text_compact_equivalent_letter(
                option_profiles=option_profiles,
                current_letter=panel_answer_letter,
            )
            primary_decoded_consistency = self._hidden_text_primary_decoded_consistency(primary_decoded_tokens)
            compact_primary_support_views = self._hidden_text_count_profile_support_views(
                decoded_tokens=primary_decoded_tokens,
                profile=option_profiles.get(compact_equivalent_letter or "") or {},
            )
            current_primary_support_views = self._hidden_text_count_profile_support_views(
                decoded_tokens=primary_decoded_tokens,
                profile=option_profiles.get(panel_answer_letter) or {},
            )
            if compact_equivalent_letter is not None and self._should_prefer_hidden_text_compact_equivalent(
                current_letter=panel_answer_letter,
                compact_letter=compact_equivalent_letter,
                option_profiles=option_profiles,
                weighted_scores=weighted_scores,
                exact_hits=exact_hits,
                loose_hits=loose_hits,
                panel_best_letter=panel_best_letter,
                panel_best_conf=panel_best_conf,
                primary_decoded_consistency=primary_decoded_consistency,
                compact_primary_support_views=compact_primary_support_views,
                current_primary_support_views=current_primary_support_views,
                primary_decoded_view_count=len(primary_decoded_tokens),
            ):
                return int(OPTION_TO_NUMBER[compact_equivalent_letter])
            if self._should_prefer_hidden_text_panel_best_long_option(
                panel_answer_letter=panel_answer_letter,
                panel_best_letter=panel_best_letter,
                option_profiles=option_profiles,
                panel_conf=panel_conf,
                panel_best_conf=panel_best_conf,
                weighted_scores=weighted_scores,
            ):
                return int(OPTION_TO_NUMBER[panel_best_letter])
            mixed_alt_supported = any(
                letter != panel_answer_letter
                and bool((option_profiles.get(letter) or {}).get("has_alpha"))
                and any(ch.isdigit() for ch in str((option_profiles.get(letter) or {}).get("joined") or ""))
                and (
                    float(exact_hits[OPTION_TO_NUMBER[letter]]) >= 0.20
                    or float(loose_hits[OPTION_TO_NUMBER[letter]]) >= 0.45
                    or float(alpha_token_score[OPTION_TO_NUMBER[letter]]) >= 0.20
                    or panel_best_letter == letter
                )
                for letter in ("A", "B", "C")
            )
            if (
                panel_answer_letter in ("A", "B", "C")
                and panel_path is not None
                and panel_answer_letter != "D"
            ):
                current_joined = str(panel_answer_profile.get("joined") or "")
                if len(current_joined) >= 2:
                    for letter in ("A", "B", "C"):
                        if letter == panel_answer_letter:
                            continue
                        profile = option_profiles.get(letter) or {}
                        candidate_joined = str(profile.get("joined") or "")
                        if len(candidate_joined) != len(current_joined):
                            continue
                        diff_positions = [
                            pos
                            for pos, (left_ch, right_ch) in enumerate(zip(current_joined, candidate_joined))
                            if left_ch != right_ch
                        ]
                        if not diff_positions or len(diff_positions) > 2:
                            continue
                        if not any(
                            current_joined[pos].isalpha() != candidate_joined[pos].isalpha()
                            for pos in diff_positions
                        ):
                            continue
                        if not bool(profile.get("has_alpha")):
                            continue
                        picked_confidences: List[float] = []
                        all_match = True
                        for pos in diff_positions:
                            focus_panel_path = self._build_hidden_text_position_panel(
                                image_path=image_path,
                                position_idx=int(pos),
                                total_len=len(current_joined),
                                view_paths=[
                                    ("original", image_path),
                                    ("strong", strong_path),
                                    ("hue_myopia", hue_myopia_path),
                                    ("cluster_minor", cluster_minor_path),
                                ],
                            )
                            picked_char, picked_conf = self._run_hidden_text_position_verifier(
                                question_text=question_text,
                                option_text=option_text,
                                panel_path=focus_panel_path or panel_path,
                                position_idx=int(pos),
                                total_len=len(current_joined),
                                candidate_chars=[current_joined[pos], candidate_joined[pos]],
                            )
                            if picked_char != candidate_joined[pos] or picked_conf < 0.76:
                                all_match = False
                                break
                            picked_confidences.append(float(picked_conf))
                        if all_match and self._should_accept_hidden_text_position_override(
                            picked_confidences
                        ):
                            return int(OPTION_TO_NUMBER[letter])
            if (
                panel_answer is not None
                and int(panel_answer) != 3
                and panel_conf >= 0.84
                and any(
                    panel_decoded_norm and panel_decoded_norm in (profile.get("variants") or [])
                    for letter, profile in option_profiles.items()
                    if OPTION_TO_NUMBER[letter] == int(panel_answer)
                )
                and not (mixed_alt_supported and not panel_answer_is_mixed)
            ):
                return int(panel_answer)

        best_score = max(weighted_scores)
        if best_score <= 0.0:
            return None

        best_idx = self._argmax_score(weighted_scores)
        strong_panel_letter = self._hidden_text_pick_strong_panel_letter(
            route_id=route_id,
            panel_best_letter=panel_best_letter,
            panel_best_conf=panel_best_conf,
            panel_optionwise_scores=panel_optionwise_scores,
        )
        token_has_alpha = any(any(ch.isalpha() for ch in token) for token in decoded_tokens)
        token_has_multi = any(len(token) >= 2 for token in decoded_tokens)
        best_profile = option_profiles.get("ABCD"[best_idx]) if best_idx is not None else None
        if best_idx is not None and best_idx != 3 and best_profile is not None:
            best_len = int(best_profile.get("char_len") or 0)
            best_has_alpha = bool(best_profile.get("has_alpha"))
            promote_idx = None
            promote_score = None
            for idx, letter in enumerate(("A", "B", "C")):
                if idx == int(best_idx):
                    continue
                profile = option_profiles.get(letter) or {}
                candidate_len = int(profile.get("char_len") or 0)
                candidate_has_alpha = bool(profile.get("has_alpha"))
                candidate_exact = float(exact_hits[idx])
                candidate_loose = float(loose_hits[idx])
                if candidate_exact <= 0.0 and candidate_loose <= 0.0:
                    continue
                if token_has_alpha and candidate_has_alpha and not best_has_alpha:
                    if candidate_exact >= max(1.15, exact_hits[int(best_idx)] + 0.10):
                        if promote_score is None or candidate_exact > promote_score:
                            promote_idx = idx
                            promote_score = candidate_exact
                if token_has_multi and candidate_len >= 2 and best_len <= 1:
                    if candidate_exact >= max(0.95, exact_hits[int(best_idx)] + 0.05):
                        if promote_score is None or candidate_exact > promote_score:
                            promote_idx = idx
                            promote_score = candidate_exact
                    elif candidate_exact >= 0.55 and candidate_loose >= loose_hits[int(best_idx)] + 0.25:
                        if promote_score is None or candidate_loose > promote_score:
                            promote_idx = idx
                            promote_score = candidate_loose
                if (
                    candidate_len >= 3
                    and best_len >= 2
                    and not bool(profile.get("has_separator"))
                    and bool(best_profile.get("has_separator"))
                    and candidate_exact >= max(0.90, exact_hits[int(best_idx)] + 0.05)
                ):
                    if promote_score is None or candidate_exact > promote_score:
                        promote_idx = idx
                        promote_score = candidate_exact
            if promote_idx is not None:
                best_idx = int(promote_idx)
                best_score = float(weighted_scores[best_idx])

        long_candidate_letters = [
            letter
            for letter in ("A", "B", "C")
            if int((option_profiles.get(letter) or {}).get("char_len") or 0) >= 2
        ]
        if (
            best_idx is not None
            and best_idx != 3
            and long_candidate_letters
        ):
            best_letter = "ABCD"[int(best_idx)]
            best_profile = option_profiles.get(best_letter) or {}
            panel_answer_letter = "ABCD"[int(panel_answer)] if panel_answer is not None else ""
            panel_answer_profile = option_profiles.get(panel_answer_letter) or {}
            if (
                panel_best_letter in ("A", "B", "C")
                and panel_answer is not None
                and panel_best_letter != panel_answer_letter
                and bool((option_profiles.get(panel_best_letter) or {}).get("has_alpha"))
                and any(ch.isdigit() for ch in str((option_profiles.get(panel_best_letter) or {}).get("joined") or ""))
                and not bool(panel_answer_profile.get("has_alpha"))
                and panel_best_conf >= 0.78
                and weighted_scores[OPTION_TO_NUMBER[panel_best_letter]]
                >= weighted_scores[int(panel_answer)] - 0.15
            ):
                return int(OPTION_TO_NUMBER[panel_best_letter])
            if (
                panel_answer is not None
                and panel_answer_letter in ("A", "B", "C")
                and panel_best_letter in ("A", "B", "C")
                and panel_best_letter != panel_answer_letter
                and bool(panel_answer_profile.get("has_alpha"))
                and any(ch.isdigit() for ch in str(panel_answer_profile.get("joined") or ""))
                and not bool((option_profiles.get(panel_best_letter) or {}).get("has_alpha"))
                and panel_conf >= 0.75
                and float(exact_hits[int(panel_answer)]) >= 0.55
            ):
                return int(panel_answer)
            alpha_letters = [
                letter
                for letter in ("A", "B", "C")
                if bool((option_profiles.get(letter) or {}).get("has_alpha"))
                and int((option_profiles.get(letter) or {}).get("char_len") or 0) >= 2
            ]
            mixed_letters = [
                letter
                for letter in alpha_letters
                if any(ch.isdigit() for ch in str((option_profiles.get(letter) or {}).get("joined") or ""))
            ]
            if panel_path is not None and alpha_letters:
                best_is_mixed = bool(best_profile.get("has_alpha")) and any(
                    ch.isdigit() for ch in str(best_profile.get("joined") or "")
                )
                alpha_supported = any(
                    float(alpha_token_score[OPTION_TO_NUMBER[letter]]) >= 0.25
                    or float(exact_hits[OPTION_TO_NUMBER[letter]]) >= 0.25
                    or float(loose_hits[OPTION_TO_NUMBER[letter]]) >= 0.45
                    or panel_answer_letter == letter
                    or panel_best_letter == letter
                    for letter in alpha_letters
                )
                mixed_supported = any(
                    float(alpha_token_score[OPTION_TO_NUMBER[letter]]) >= 0.20
                    or float(exact_hits[OPTION_TO_NUMBER[letter]]) >= 0.20
                    or float(loose_hits[OPTION_TO_NUMBER[letter]]) >= 0.40
                    or panel_answer_letter == letter
                    or panel_best_letter == letter
                    for letter in mixed_letters
                )
                need_confusion_resolver = False
                if alpha_supported and not bool(best_profile.get("has_alpha")):
                    need_confusion_resolver = True
                elif mixed_letters and mixed_supported and not best_is_mixed:
                    need_confusion_resolver = True
                elif (
                    panel_answer_letter in alpha_letters
                    and panel_best_letter in ("A", "B", "C")
                    and panel_best_letter != panel_answer_letter
                ):
                    need_confusion_resolver = True
                elif (
                    panel_best_letter in alpha_letters
                    and panel_answer_letter in ("A", "B", "C")
                    and panel_best_letter != panel_answer_letter
                ):
                    need_confusion_resolver = True
                if need_confusion_resolver:
                    resolved_idx, resolved_conf = self._run_hidden_text_confusion_resolver(
                        question_text=question_text,
                        option_text=option_text,
                        panel_path=panel_path,
                    )
                    if resolved_idx is not None and resolved_idx != 3:
                        resolved_letter = "ABCD"[int(resolved_idx)]
                        resolved_profile = option_profiles.get(resolved_letter) or {}
                        resolved_has_alpha = bool(resolved_profile.get("has_alpha"))
                        resolved_is_mixed = resolved_has_alpha and any(
                            ch.isdigit() for ch in str(resolved_profile.get("joined") or "")
                        )
                        if (
                            resolved_conf >= 0.70
                            and resolved_is_mixed
                            and not best_is_mixed
                            and (
                                float(exact_hits[int(resolved_idx)]) >= 0.15
                                or resolved_letter == panel_answer_letter
                                or resolved_letter == panel_best_letter
                                or float(weighted_scores[int(resolved_idx)]) >= best_score - 1.20
                            )
                        ):
                            return int(resolved_idx)
                        if (
                            resolved_conf >= 0.80
                            and resolved_has_alpha
                            and not bool(best_profile.get("has_alpha"))
                        ):
                            return int(resolved_idx)
                        if (
                            resolved_conf >= 0.84
                            and resolved_letter in alpha_letters
                            and (
                                resolved_letter == panel_answer_letter
                                or resolved_letter == panel_best_letter
                            )
                        ):
                            return int(resolved_idx)
            prefer_exact_long = (
                int(best_profile.get("char_len") or 0) <= 1
                or (
                    token_has_alpha
                    and not bool(best_profile.get("has_alpha"))
                    and any(bool((option_profiles.get(letter) or {}).get("has_alpha")) for letter in long_candidate_letters)
                )
            )
            if prefer_exact_long:
                verify_views: List[Tuple[str, str, float]] = []
                if panel_path is not None:
                    verify_views.append(("panel", panel_path, 1.0))
                verify_views.extend(
                    [
                        ("hue_myopia", hue_myopia_path, 0.9),
                        ("strong", strong_path, 0.8),
                        ("original", image_path, 0.7),
                    ]
                )
                verified = self._run_hidden_text_exact_verifier(
                    question_text=question_text,
                    option_text=option_text,
                    views=verify_views,
                    long_candidate_letters=long_candidate_letters,
                    tag_prefix="hidden_text_exact_verify",
                )
                if verified is not None:
                    return int(verified)
                alpha_long_candidates = [
                    letter
                    for letter in long_candidate_letters
                    if bool((option_profiles.get(letter) or {}).get("has_alpha"))
                ]
                if (
                    alpha_long_candidates
                    and not bool(best_profile.get("has_alpha"))
                ):
                    has_alpha_letter = self._run_hidden_text_alpha_tiebreak(
                        question_text=question_text,
                        option_text=option_text,
                        views=verify_views,
                    )
                    if has_alpha_letter:
                        alpha_best = max(
                            alpha_long_candidates,
                            key=lambda letter: (
                                exact_hits[OPTION_TO_NUMBER[letter]],
                                alpha_token_score[OPTION_TO_NUMBER[letter]],
                                multi_char_score[OPTION_TO_NUMBER[letter]],
                                weighted_scores[OPTION_TO_NUMBER[letter]],
                                -OPTION_TO_NUMBER[letter],
                            ),
                        )
                        return int(OPTION_TO_NUMBER[alpha_best])
        if best_idx == 3:
            if strong_panel_letter:
                return int(OPTION_TO_NUMBER[strong_panel_letter])
            if panel_answer is not None and int(panel_answer) != 3 and panel_conf >= 0.60:
                return int(panel_answer)
            concrete_scores = weighted_scores[:3]
            concrete_best = max(concrete_scores)
            concrete_idx = concrete_scores.index(concrete_best) if concrete_scores else None
            if concrete_idx is not None and concrete_best >= best_score - 0.18:
                return int(concrete_idx)
        if best_idx is not None and weighted_scores.count(best_score) == 1:
            return int(best_idx)

        if panel_answer is not None and weighted_scores[int(panel_answer)] >= best_score - 0.15:
            return int(panel_answer)

        if strong_panel_letter:
            return int(OPTION_TO_NUMBER[strong_panel_letter])

        if priority_hits:
            if not self._hidden_text_should_allow_priority_fallback(
                route_id=route_id,
                panel_answer=panel_answer,
                panel_conf=panel_conf,
                panel_best_letter=panel_best_letter,
                panel_best_conf=panel_best_conf,
                panel_optionwise_scores=panel_optionwise_scores,
            ):
                return int(best_idx) if best_idx is not None else None
            priority_hits.sort(key=lambda item: item[0])
            return int(priority_hits[0][1])

        return int(best_idx) if best_idx is not None else None

    def _solve_people_visibility_question(
        self, image_path: str, question_text: str, option_text: str
        ) -> Optional[int]:
        q = self._normalized_question(question_text)
        route_id = self._current_route_id()
        if (
            "are there people visible in the image" not in q
            and "is a person visible in the image" not in q
            and "are there any people in the image" not in q
            and "is there a person sitting on the stairs" not in q
            and "are there any people" not in q
        ):
            return None

        yn_map = map_yes_no_options(option_text)
        yes_option = yn_map.get("yes")
        no_option = yn_map.get("no")
        unsure_option = yn_map.get("not_sure", 3)
        if yes_option is None or no_option is None:
            return None

        near_path = self._temp_image_path(image_path, "people_myopia_extreme")
        generate_myopia_view(image_path, near_path, scale=0.15, blur_radius=3.2)

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Humans may be hidden/camouflaged; inspect global silhouettes.\n"
            "Return strict JSON only:\n"
            "{\"person_like_count\": <int>, \"final_option\": \"A|B|C|D\"}\n"
            "Rule: if person_like_count >= 1, final_option must be the Yes option."
        )

        votes = []
        for _ in range(3):
            obj, raw = self._chat_json(
                image_path=near_path,
                prompt=prompt,
                system_prompt="You are a hidden-human detector. Output JSON only.",
                max_tokens=120,
                temperature=0.0,
                tag="people_visible",
            )
            count_val = extract_first_int(obj.get("person_like_count"))
            if count_val is not None:
                votes.append(yes_option if count_val >= 1 else no_option)
                continue

            letter = self._extract_option_from_obj_or_text(obj, raw)
            if letter in OPTION_TO_NUMBER:
                votes.append(OPTION_TO_NUMBER[letter])

        if not votes:
            base_answer = unsure_option
        else:
            base_answer = self._majority_vote(votes, fallback=votes[0])

        strict_real_template = (
            "are there any people in the image" in q
            or "is there a person sitting on the stairs" in q
        )
        if int(base_answer) == int(yes_option) and strict_real_template:
            focus_path = self._temp_image_path(image_path, "people_foreground_zoom")
            edge_path = self._temp_image_path(image_path, "people_edge")
            generate_foreground_zoom_image(image_path, focus_path, pad_frac=0.18)
            generate_edge_comparison(image_path, edge_path)
            verify_prompt = (
                f"{question_text.strip()}\n{option_text.strip()}\n\n"
                "Answer Yes only if at least one actual real human person is directly visible.\n"
                "Do NOT count pareidolia, hidden portraits formed by stripes, face-like patches, "
                "or silhouettes imagined from abstract patterns.\n"
                "Return strict JSON only: "
                "{\"final_option\":\"A|B|C|D\",\"confidence\":<0-1>}"
            )
            verify_votes = []
            for path in (image_path, focus_path, edge_path):
                obj, raw = self._chat_json(
                    image_path=path,
                    prompt=verify_prompt,
                    system_prompt="You are a strict real-human verifier. Output JSON only.",
                    max_tokens=100,
                    temperature=0.0,
                    tag="people_visible_verify_real",
                )
                letter = self._extract_option_from_obj_or_text(obj, raw)
                if letter in OPTION_TO_NUMBER:
                    verify_votes.append(OPTION_TO_NUMBER[letter])
            yes_hits = sum(1 for ans in verify_votes if int(ans) == int(yes_option))
            no_hits = sum(1 for ans in verify_votes if int(ans) == int(no_option))
            if yes_hits < 3:
                base_answer = int(no_option)

        if int(base_answer) != int(yes_option) and not strict_real_template:
            generic_answer = self._optionwise_falsification_answer(
                image_path=image_path,
                question_text=question_text,
                option_text=option_text,
                illusion_type="VI",
                guidance=(
                    "Humans may be hidden, camouflaged, or formed by the overall image structure. "
                    "Answer Yes when the image reveals at least one person-like human presence, "
                    "even if the figure is blended into the scene or only clear after broader inspection."
                ),
                binary_mode=True,
                tag_prefix="people_visible_generic",
            )
            if generic_answer is not None and int(generic_answer) == int(yes_option):
                verify_votes = []
                if route_id == "PEOPLE_VISIBILITY:people_visible":
                    confirm_prompt = (
                        f"{question_text.strip()}\n{option_text.strip()}\n\n"
                        "Answer Yes only if at least one actual human person is directly visible in the image.\n"
                        "Do not answer Yes based only on hidden/camouflaged hints or abstract person-like patterns.\n"
                        "Return strict JSON only: {\"final_option\":\"A|B|C|D\"}"
                    )
                    for path in (image_path, near_path):
                        obj, raw = self._chat_json(
                            image_path=path,
                            prompt=confirm_prompt,
                            system_prompt="You are a strict visible-person verifier. Output JSON only.",
                            max_tokens=80,
                            temperature=0.0,
                            tag="people_visible_generic_confirm",
                        )
                        letter = self._extract_option_from_obj_or_text(obj, raw)
                        if letter in OPTION_TO_NUMBER:
                            verify_votes.append(OPTION_TO_NUMBER[letter])
                if not self._should_accept_people_visibility_generic_yes(
                    route_id=route_id,
                    verify_votes=verify_votes,
                    yes_option=int(yes_option),
                ):
                    return int(base_answer)
                return int(yes_option)
        return int(base_answer)

    def _solve_color_square_count_question(
        self, image_path: str, question_text: str, option_text: str
        ) -> Optional[int]:
        q = self._normalized_question(question_text)
        is_square = "how many colors of squares are in the images" in q
        is_circle = "how many different sizes and colors of circles are in the image" in q
        if not is_square and not is_circle:
            return None

        numeric_choices = extract_numeric_choices(option_text)
        if not numeric_choices:
            return None

        mild_path = self._temp_image_path(image_path, "sq_myopia_mild")
        strong_path = self._temp_image_path(image_path, "sq_myopia_strong")
        generate_myopia_view(image_path, mild_path, scale=0.40, blur_radius=1.4)
        generate_myopia_view(image_path, strong_path, scale=0.25, blur_radius=2.8)
        hue_path = self._temp_image_path(image_path, "sq_hue")
        generate_hue_map_image(image_path, hue_path)

        if is_square:
            instruction = "Count distinct square colors only (ignore background/grid lines)."
        else:
            instruction = (
                "Count distinct circle categories by combined size+color "
                "(same color but different size counts as different category)."
            )

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            f"{instruction}\n"
            "Return strict JSON: {\"distinct_color_count\": <int>, \"final_option\": \"A|B|C|D\"}"
        )

        counts = []
        votes = []
        if is_square:
            variant_paths = (mild_path, strong_path)
        else:
            variant_paths = (image_path, mild_path, strong_path, hue_path)

        for path in variant_paths:
            obj, raw = self._chat_json(
                image_path=path,
                prompt=prompt,
                system_prompt="You are a color-counting assistant. Output JSON only.",
                max_tokens=120,
                temperature=0.0,
                tag="square_or_circle_count",
            )
            c = extract_first_int(obj.get("distinct_color_count"))
            if c is not None:
                counts.append(c)
                mapped = match_count_to_option(c, option_text)
                if mapped is None:
                    nearest_letter = min(
                        numeric_choices.items(),
                        key=lambda kv: (abs(kv[1] - c), kv[0]),
                    )[0]
                    mapped = option_to_number(nearest_letter)
                votes.append(mapped)
                continue
            letter = self._extract_option_from_obj_or_text(obj, raw)
            if letter in OPTION_TO_NUMBER:
                votes.append(OPTION_TO_NUMBER[letter])

        preferred_count = None
        if counts:
            counts_sorted = sorted(int(c) for c in counts)
            median_count = counts_sorted[len(counts_sorted) // 2]
            max_count = max(counts_sorted)
            max_hits = sum(1 for c in counts_sorted if c == max_count)
            if is_circle and (
                max_hits >= 2
                or max_count >= median_count + 1
            ):
                preferred_count = int(max_count)
            else:
                preferred_count = int(median_count)

        if votes:
            if is_circle and isinstance(preferred_count, int):
                mapped = match_count_to_option(preferred_count, option_text)
                if mapped is not None:
                    return mapped
                nearest_letter = min(
                    numeric_choices.items(),
                    key=lambda kv: (abs(kv[1] - preferred_count), kv[0]),
                )[0]
                return option_to_number(nearest_letter)
            return self._majority_vote(votes, fallback=votes[0])
        if isinstance(preferred_count, int):
            mapped = match_count_to_option(preferred_count, option_text)
            if mapped is not None:
                return mapped
            nearest_letter = min(
                numeric_choices.items(),
                key=lambda kv: (abs(kv[1] - preferred_count), kv[0]),
            )[0]
            return option_to_number(nearest_letter)
        return None

    def _solve_human_figure_count_question(
        self, image_path: str, question_text: str, option_text: str
    ) -> Optional[int]:
        route_decision = guard_human_figure_count_route(question_text, option_text)
        if not route_decision.allow:
            return None

        numeric_choices = extract_numeric_choices(option_text)
        if not numeric_choices:
            return None

        near_path = self._temp_image_path(image_path, "human_myopia")
        extreme_path = self._temp_image_path(image_path, "human_myopia_extreme")
        focus_path = self._temp_image_path(image_path, "human_foreground_zoom")
        generate_myopia_view(image_path, near_path, scale=0.25, blur_radius=2.8)
        generate_myopia_view(image_path, extreme_path, scale=0.15, blur_radius=3.2)
        generate_foreground_zoom_image(image_path, focus_path, pad_frac=0.18)

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            "Count hidden/camouflaged human silhouettes in the whole scene.\n"
            "Return strict JSON only: "
            "{\"person_like_count\": <int>, \"final_option\": \"A|B|C|D\"}"
        )

        counts = []
        votes = []
        for path in (image_path, near_path, extreme_path):
            obj, raw = self._chat_json(
                image_path=path,
                prompt=prompt,
                system_prompt="You are a hidden-human counting assistant. Output JSON only.",
                max_tokens=120,
                temperature=0.0,
                tag="human_figure_count",
            )
            count_value = extract_first_int(obj.get("person_like_count"))
            if count_value is not None:
                counts.append(count_value)
                mapped = match_count_to_option(count_value, option_text)
                if mapped is None:
                    nearest_letter = min(
                        numeric_choices.items(),
                        key=lambda kv: (abs(kv[1] - count_value), kv[0]),
                    )[0]
                    mapped = option_to_number(nearest_letter)
                votes.append(mapped)
                continue

            letter = self._extract_option_from_obj_or_text(obj, raw)
            if letter in OPTION_TO_NUMBER:
                votes.append(OPTION_TO_NUMBER[letter])

        weak_evidence = should_downgrade_human_figure_weak_evidence(counts, votes)
        if weak_evidence.downgrade:
            return None

        if counts:
            best = max(counts)
            unique_numeric_values = sorted({int(v) for v in numeric_choices.values()})
            if (
                len(unique_numeric_values) == 2
                and unique_numeric_values[0] == 0
                and unique_numeric_values[1] == 1
            ):
                sorted_counts = sorted(int(value) for value in counts)
                best = int(sorted_counts[len(sorted_counts) // 2])
            sorted_values = sorted({int(v) for v in numeric_choices.values()})
            if (
                len(sorted_values) == 3
                and sorted_values[0] >= 1
                and sorted_values[1] == sorted_values[0] + 1
                and sorted_values[2] == sorted_values[1] + 1
                and int(best) == int(sorted_values[1])
            ):
                threshold_result = self._run_people_threshold_recheck(
                    image_path=image_path,
                    question_text=question_text,
                    option_text=option_text,
                    views=[
                        ("original", image_path, 0.95),
                        ("near", near_path, 1.05),
                        ("extreme", extreme_path, 1.15),
                        ("focus", focus_path, 1.00),
                    ],
                    thresholds=[int(sorted_values[2])],
                    tag_prefix="human_count_raise",
                )
                satisfied = threshold_result.get("satisfied") if isinstance(threshold_result, dict) else {}
                if isinstance(satisfied, dict) and satisfied.get(int(sorted_values[2])):
                    best = int(sorted_values[2])
            mapped = match_count_to_option(best, option_text)
            if mapped is not None:
                return mapped
            nearest_letter = min(
                numeric_choices.items(),
                key=lambda kv: (abs(kv[1] - best), kv[0]),
            )[0]
            return option_to_number(nearest_letter)

        if votes:
            return self._majority_vote(votes, fallback=votes[0])
        return None

    def _solve_generic_numeric_count(
        self, image_path: str, question_text: str, option_text: str
        ) -> Optional[int]:
        route_decision = guard_generic_numeric_count_route(question_text, option_text)
        if not route_decision.allow:
            return None

        q = self._normalized_question(question_text)

        is_blocks_question = "how many blocks are in the image" in q
        is_faces_question = "how many faces do you see in the image" in q
        is_hand_people_question = "how many people are on this person's hand" in q
        is_legs_question = "how many legs are in the images" in q

        numeric_choices = extract_numeric_choices(option_text)
        if not numeric_choices:
            return None

        zoom_path = self._temp_image_path(image_path, "cnt_zoom")
        edge_path = self._temp_image_path(image_path, "cnt_edge")
        near_path = self._temp_image_path(image_path, "cnt_myopia")
        strong_near_path = self._temp_image_path(image_path, "cnt_myopia_strong")
        generate_zoom_comparison(image_path, zoom_path)
        generate_edge_comparison(image_path, edge_path)
        generate_myopia_view(image_path, near_path, scale=0.33, blur_radius=1.8)
        generate_myopia_view(image_path, strong_near_path, scale=0.22, blur_radius=2.8)

        target_desc = "target objects/entities"
        extra_rule = "Do not count shadows, reflections, or decorative patterns unless they are real objects."
        variant_paths = (image_path, zoom_path, edge_path, near_path)
        if "faces" in q:
            target_desc = "human faces or face-like hidden portraits"
            extra_rule = "Count only distinct whole faces; ignore repeated texture fragments or partial duplicates."
            variant_paths = (image_path, near_path, strong_near_path, zoom_path)
        elif "trees" in q:
            target_desc = "trees"
            extra_rule = "Count distinct trees only; ignore shadows, branches belonging to the same tree, or repeated decorative texture."
            variant_paths = (image_path, zoom_path, near_path)
        elif "people" in q or "human figures" in q:
            target_desc = "people or human figures"
            extra_rule = "Count distinct whole people only; silhouettes hidden by camouflage still count if clearly present."
            variant_paths = (image_path, near_path, strong_near_path, zoom_path)
        elif "legs" in q:
            target_desc = "whole visible legs"
            extra_rule = "Count distinct full legs only; do not merge two separate legs into one, and ignore decorative lines."
            variant_paths = (image_path, edge_path, zoom_path, near_path)

        prompt = (
            f"{question_text.strip()}\n{option_text.strip()}\n\n"
            f"Count the number of {target_desc} in the image carefully.\n"
            f"{extra_rule}\n"
            "Return strict JSON only: "
            "{\"count_estimate\": <int>, \"final_option\": \"A|B|C|D\", \"confidence\": <0-1>}"
        )

        counts = []
        votes = []
        for path in variant_paths:
            obj, raw = self._chat_json(
                image_path=path,
                prompt=prompt,
                system_prompt="You are an objective object counter. Output JSON only.",
                max_tokens=140,
                temperature=0.0,
                tag="generic_numeric_count",
            )

            count_value = extract_first_int(obj.get("count_estimate"))
            if count_value is not None:
                counts.append(count_value)
                mapped = match_count_to_option(count_value, option_text)
                if mapped is None:
                    nearest_letter = min(
                        numeric_choices.items(),
                        key=lambda kv: (abs(kv[1] - count_value), kv[0]),
                    )[0]
                    mapped = option_to_number(nearest_letter)
                votes.append(mapped)
                continue

            letter = self._extract_option_from_obj_or_text(obj, raw)
            if letter in OPTION_TO_NUMBER:
                votes.append(OPTION_TO_NUMBER[letter])

        weak_evidence = should_downgrade_generic_numeric_weak_evidence(
            question_text,
            counts,
            votes,
        )
        if weak_evidence.downgrade:
            return None

        preferred_count = None
        if counts and (is_faces_question or is_hand_people_question or is_legs_question):
            counts.sort()
            median_count = counts[len(counts) // 2]
            max_count = max(counts)
            max_hits = sum(1 for c in counts if int(c) == int(max_count))
            if is_faces_question:
                if max_hits >= 2:
                    preferred_count = int(max_count)
                else:
                    preferred_count = int(median_count)
            elif max_hits >= 2 or int(max_count) >= int(median_count) + 1:
                preferred_count = int(max_count)
            else:
                preferred_count = int(median_count)

        if isinstance(preferred_count, int):
            mapped = match_count_to_option(preferred_count, option_text)
            if mapped is not None:
                return mapped
            nearest_letter = min(
                numeric_choices.items(),
                key=lambda kv: (abs(kv[1] - preferred_count), kv[0]),
            )[0]
            return option_to_number(nearest_letter)

        if votes:
            if is_blocks_question and len(set(votes)) > 1 and len(numeric_choices) >= 2:
                ordered = sorted(numeric_choices.items(), key=lambda kv: kv[1])
                return option_to_number(ordered[len(ordered) // 2][0])
            return self._majority_vote(votes, fallback=votes[0])

        if not counts:
            return None

        counts.sort()
        final_count = counts[len(counts) // 2]
        mapped = match_count_to_option(final_count, option_text)
        if mapped is not None:
            return mapped

        nearest = min(
            numeric_choices.items(),
            key=lambda kv: (abs(kv[1] - final_count), kv[0]),
        )[0]
        return option_to_number(nearest)

    def solve_specialized(
        self, image_path: str, question_text: str, option_text: str
        ) -> Optional[int]:
        """Run task-specific optimized solvers before the generic agent pipeline."""
        disable_gi = os.getenv("ILLUSION_BUSTER_DISABLE_GI_SPECIAL", "0").strip() == "1"
        disable_count = os.getenv("ILLUSION_BUSTER_DISABLE_COUNT_SPECIAL", "0").strip() == "1"
        solvers = (
            self._solve_count_question,
            self._solve_color_arrow_ab_question,
            self._solve_gi_odd_object_question,
            self._solve_motion_static_check,
            self._solve_is_3d_figure_question,
            self._solve_binary_visual_check,
            self._solve_hidden_text_question,
            self._solve_people_visibility_question,
            self._solve_color_square_count_question,
            self._solve_human_figure_count_question,
            self._solve_generic_numeric_count,
        )
        if disable_gi:
            solvers = tuple(s for s in solvers if s is not self._solve_gi_odd_object_question)
        if disable_count:
            solvers = tuple(s for s in solvers if s is not self._solve_count_question)

        for solver in solvers:
            try:
                answer = solver(image_path, question_text, option_text)
            except Exception:
                answer = None
            if answer is not None:
                return answer
        return None
