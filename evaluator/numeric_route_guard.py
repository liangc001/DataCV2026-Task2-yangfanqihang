from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

from .parsing_options import extract_numeric_choices

_HUMAN_COUNT_TEMPLATES = (
    "how many human figures are in the image",
    "how many people are in the image",
)

_HUMAN_COUNT_DENY_PATTERNS = (
    "on this person's hand",
    "on this person’s hand",
    "how many faces",
)

_GENERIC_COUNT_DENY_PATTERNS = (
    "how many fingers",
    "how many toes",
)

_GENERIC_WEAK_EVIDENCE_PATTERNS = (
    "how many faces do you see in the image",
    "how many people are on this person's hand",
    "how many people are on this person’s hand",
    "how many legs are in the images",
)


@dataclass(frozen=True)
class RouteGuardDecision:
    """Route-guard decision for specialized numeric solvers."""

    allow: bool
    reason: str
    normalized_question: str


@dataclass(frozen=True)
class WeakEvidenceDecision:
    """Weak-evidence downgrade decision for numeric counting routes."""

    downgrade: bool
    reason: str
    dominant_value: Optional[int]
    support_ratio: float
    spread: int


def normalize_count_question(question_text: str) -> str:
    """Normalize question text for robust route-template checks."""
    return " ".join((question_text or "").replace("\n", " ").strip().lower().split())


def is_human_figure_count_template(question_text: str) -> bool:
    """Return whether the question matches strict human-figure templates."""
    normalized = normalize_count_question(question_text)
    return any(pattern in normalized for pattern in _HUMAN_COUNT_TEMPLATES)


def is_faces_count_template(question_text: str) -> bool:
    """Return whether the question is the canonical face-count template."""
    normalized = normalize_count_question(question_text)
    return "how many faces do you see in the image" in normalized


def guard_human_figure_count_route(question_text: str, option_text: str) -> RouteGuardDecision:
    """Guard entry conditions for `HUMAN_FIGURE_COUNT` specialized solver."""
    normalized = normalize_count_question(question_text)
    if not normalized:
        return RouteGuardDecision(False, "empty_question", normalized)

    if not is_human_figure_count_template(normalized):
        return RouteGuardDecision(False, "template_mismatch", normalized)

    if any(pattern in normalized for pattern in _HUMAN_COUNT_DENY_PATTERNS):
        return RouteGuardDecision(False, "deny_pattern", normalized)

    numeric_choices = extract_numeric_choices(option_text)
    if len(numeric_choices) < 2:
        return RouteGuardDecision(False, "numeric_choices_insufficient", normalized)

    return RouteGuardDecision(True, "ok", normalized)


def guard_generic_numeric_count_route(question_text: str, option_text: str) -> RouteGuardDecision:
    """Guard entry conditions for `GENERIC_NUMERIC_COUNT` specialized solver."""
    normalized = normalize_count_question(question_text)
    if not normalized:
        return RouteGuardDecision(False, "empty_question", normalized)

    if "how many" not in normalized:
        return RouteGuardDecision(False, "missing_how_many", normalized)

    if any(pattern in normalized for pattern in _GENERIC_COUNT_DENY_PATTERNS):
        return RouteGuardDecision(False, "prefer_count_digits", normalized)

    if is_human_figure_count_template(normalized):
        return RouteGuardDecision(False, "prefer_human_figure_count", normalized)

    numeric_choices = extract_numeric_choices(option_text)
    if len(numeric_choices) < 2:
        return RouteGuardDecision(False, "numeric_choices_insufficient", normalized)

    return RouteGuardDecision(True, "ok", normalized)


def _normalize_int_sequence(values: Iterable[object]) -> Tuple[int, ...]:
    normalized = []
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            normalized.append(int(value))
            continue
        if isinstance(value, float) and float(value).is_integer():
            normalized.append(int(value))
    return tuple(normalized)


def _dominant_stats(values: Sequence[int]) -> Tuple[Optional[int], int, int, int]:
    if not values:
        return None, 0, 0, 0
    freq = {}
    for value in values:
        freq[int(value)] = int(freq.get(int(value), 0)) + 1
    ranked = sorted(freq.items(), key=lambda item: (-item[1], -item[0]))
    dominant_value = int(ranked[0][0])
    dominant_hits = int(ranked[0][1])
    second_hits = int(ranked[1][1]) if len(ranked) > 1 else 0
    spread = int(max(values) - min(values))
    return dominant_value, dominant_hits, second_hits, spread


def _assess_weak_evidence(
    *,
    counts: Sequence[int],
    votes: Sequence[int],
    min_count_support_ratio: float,
    min_count_conflict_spread: int,
    min_vote_samples: int,
    min_vote_margin: int,
) -> WeakEvidenceDecision:
    if not counts and not votes:
        return WeakEvidenceDecision(True, "empty_evidence", None, 0.0, 0)

    count_dom, count_hits, _, count_spread = _dominant_stats(counts)
    count_ratio = float(count_hits) / float(len(counts)) if counts else 0.0
    count_conflict = bool(
        counts
        and len(counts) >= 3
        and count_spread >= int(min_count_conflict_spread)
        and count_ratio < float(min_count_support_ratio)
    )

    _, vote_hits, vote_second_hits, _ = _dominant_stats(votes)
    vote_conflict = bool(
        votes
        and len(votes) >= int(min_vote_samples)
        and int(vote_hits) - int(vote_second_hits) <= int(min_vote_margin)
    )
    vote_too_sparse = bool(votes and len(votes) < int(min_vote_samples))

    if count_conflict and (vote_conflict or not votes):
        return WeakEvidenceDecision(True, "count_conflict", count_dom, count_ratio, count_spread)
    if not counts and (vote_conflict or vote_too_sparse):
        return WeakEvidenceDecision(True, "vote_conflict", None, 0.0, 0)
    return WeakEvidenceDecision(False, "stable", count_dom, count_ratio, count_spread)


def should_downgrade_human_figure_weak_evidence(
    counts: Sequence[object],
    votes: Sequence[object],
) -> WeakEvidenceDecision:
    """Return whether `HUMAN_FIGURE_COUNT` should abstain under weak evidence."""
    norm_counts = _normalize_int_sequence(counts or ())
    norm_votes = tuple(v for v in _normalize_int_sequence(votes or ()) if 0 <= int(v) <= 3)
    return _assess_weak_evidence(
        counts=norm_counts,
        votes=norm_votes,
        min_count_support_ratio=0.67,
        min_count_conflict_spread=2,
        min_vote_samples=3,
        min_vote_margin=1,
    )


def should_downgrade_generic_numeric_weak_evidence(
    question_text: str,
    counts: Sequence[object],
    votes: Sequence[object],
) -> WeakEvidenceDecision:
    """Return whether `GENERIC_NUMERIC_COUNT` should abstain for weak evidence.

    The downgrade rule is applied only to ambiguity-prone templates
    (faces/hidden people on hand/legs). Other generic counting templates are
    kept permissive and return a non-downgrade decision by default.
    """
    normalized = normalize_count_question(question_text)
    if not any(pattern in normalized for pattern in _GENERIC_WEAK_EVIDENCE_PATTERNS):
        return WeakEvidenceDecision(False, "not_sensitive_template", None, 0.0, 0)

    norm_counts = _normalize_int_sequence(counts or ())
    norm_votes = tuple(v for v in _normalize_int_sequence(votes or ()) if 0 <= int(v) <= 3)
    return _assess_weak_evidence(
        counts=norm_counts,
        votes=norm_votes,
        min_count_support_ratio=0.60,
        min_count_conflict_spread=3,
        min_vote_samples=3,
        min_vote_margin=1,
    )
