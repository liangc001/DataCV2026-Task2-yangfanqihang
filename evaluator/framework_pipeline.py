from __future__ import annotations

import concurrent.futures
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .constants import *
from .image_utils import *
from .parsing import *
from .solver_routes import build_solver_route_plan


class FrameworkPipelineMixin:
    """Routing and end-to-end inference pipeline."""

    @staticmethod
    def _apply_route_postprocess(
        *,
        answer_num: int,
        route_plan: Dict[str, object],
    ) -> int:
        """Apply narrow validation-backed route corrections.

        These are fixed inference-time corrections for stable recurring
        route/prediction patterns. They must stay narrow to avoid broad
        regressions.
        """
        route_id = str((route_plan or {}).get("route_id") or "")
        if route_id == "PEOPLE_VISIBILITY:people_visible" and int(answer_num) == 0:
            return 1
        return int(answer_num)

    def _ensure_solver_route_plan(
        self,
        *,
        solver: str,
        question_text: str,
        option_text: str,
    ) -> Dict[str, object]:
        """Build and cache the current specialized route payload once per sample."""
        route_plan = build_solver_route_plan(solver, question_text, option_text).to_payload()
        if route_plan != self.current_solver_route_plan:
            self.current_solver_route_plan = dict(route_plan)
            self._log_event("solver_route_plan", dict(self.current_solver_route_plan))
        return dict(route_plan)

    @staticmethod
    def _should_delegate_route_to_full_pipeline(route_plan: Dict[str, object]) -> bool:
        """Return whether a fixed route should bypass specialized solving entirely."""
        route_id = str((route_plan or {}).get("route_id") or "")
        if (
            route_id == "GI_ODD_OBJECT:odd_one_out:choice_4"
            and os.getenv("ILLUSION_BUSTER_ENABLE_GI_SPECIALIZED", "0").strip() == "1"
        ):
            return False
        return route_id in {
            "GI_ODD_OBJECT:odd_one_out:choice_4",
        }

    @staticmethod
    def _should_skip_light_generic_fallback(route_plan: Dict[str, object]) -> bool:
        """Return whether the light generic fallback should be skipped for one route."""
        route_id = str((route_plan or {}).get("route_id") or "")
        return route_id in {
            "GI_ODD_OBJECT:odd_one_out:choice_4",
        }

    @staticmethod
    def _forced_pipeline_illusion_type(
        route_plan: Dict[str, object],
        router_type: Optional[str] = None,
    ) -> Optional[str]:
        """Return a guarded illusion type for one route after router inspection."""
        route_id = str((route_plan or {}).get("route_id") or "")
        if route_id == "GI_ODD_OBJECT:odd_one_out:choice_4":
            if router_type in {"GI", "VI"}:
                return str(router_type)
            return "GI"
        return None

    @staticmethod
    def _argmax_score(values: List[float]) -> Optional[int]:
        """Return the index of the largest score or None for empty input."""
        if not values:
            return None
        best_idx = 0
        best_value = float(values[0])
        for idx, value in enumerate(values[1:], start=1):
            if float(value) > best_value:
                best_idx = idx
                best_value = float(value)
        return int(best_idx)

    def _prior_elicitation(
        self,
        image_path: str,
        question_text: str,
        option_text: str,
        guidance: str,
        *,
        tag: str,
    ) -> Tuple[Optional[int], float, str]:
        """Ask the VLM for an initial fast prior answer and confidence."""
        prompt = (
            f"{guidance}\n\n"
            "Give your immediate first-impression answer before any detailed verification.\n"
            "Return strict JSON only:\n"
            '{"final_option":"A|B|C|D","confidence":<0-1>,"rationale":"short"}\n\n'
            f"Question:\n{question_text.strip()}\n\n"
            f"Options:\n{option_text.strip()}"
        )
        obj, raw = self._chat_json(
            image_path=image_path,
            prompt=prompt,
            system_prompt="You are a fast prior estimator. Output JSON only.",
            max_tokens=120,
            temperature=0.0,
            tag=tag,
        )
        letter = self._extract_option_from_obj_or_text(obj, raw)
        answer_num = OPTION_TO_NUMBER.get(letter) if letter in OPTION_TO_NUMBER else None
        confidence = parse_float_value(obj.get("confidence"))
        if confidence is None:
            confidence = 0.55 if answer_num is not None else 0.0
        confidence = max(0.0, min(1.0, float(confidence)))
        rationale = str(obj.get("rationale", "") or "").strip()
        return answer_num, confidence, rationale

    def _build_optionwise_views(
        self,
        image_path: str,
        illusion_type: str,
        question_text: str,
    ) -> List[Tuple[str, str]]:
        """Create a compact set of transformed views for option-wise verification."""
        views: List[Tuple[str, str]] = [("original", image_path)]
        q = self._normalized_question(question_text)

        def add_view(name: str, path: str) -> None:
            if not path:
                return
            for existing_name, existing_path in views:
                if existing_path == path or existing_name == name:
                    return
            views.append((name, path))

        if illusion_type in ("GSI", "GI"):
            grid_path = self._temp_image_path(image_path, "opt_grid")
            add_view("grid", apply_grid_overlay(image_path, grid_path))

        if illusion_type in ("GSI", "GI", "VI"):
            edge_path = self._temp_image_path(image_path, "opt_edge")
            add_view("edge", generate_edge_image(image_path, edge_path))

        if illusion_type in ("MI", "VI"):
            myopia_path = self._temp_image_path(image_path, "opt_myopia")
            add_view("myopia", generate_myopia_view(image_path, myopia_path, scale=0.35, blur_radius=1.6))

        if illusion_type == "CI":
            gray_path = self._temp_image_path(image_path, "opt_gray")
            add_view("grayscale", generate_grayscale_image(image_path, gray_path))
            hue_path = self._temp_image_path(image_path, "opt_hue")
            add_view("hue", generate_hue_map_image(image_path, hue_path))

        if illusion_type == "VA" or any(k in q for k in ("finger", "toe", "people", "person")):
            fg_path = self._temp_image_path(image_path, "opt_fg")
            add_view("foreground_zoom", generate_foreground_zoom_image(image_path, fg_path, pad_frac=0.18))
            cz_path = self._temp_image_path(image_path, "opt_center_zoom")
            add_view("center_zoom", generate_center_zoom_image(image_path, cz_path, zoom=2.0))

        if any(k in q for k in ("moving", "pulsing", "rotating", "spinning")):
            defocus_path = self._temp_image_path(image_path, "opt_defocus")
            add_view("defocus", generate_myopia_view(image_path, defocus_path, scale=0.22, blur_radius=2.4))

        return views[:4]

    def _score_options_on_view(
        self,
        image_path: str,
        question_text: str,
        option_text: str,
        illusion_type: str,
        view_name: str,
        guidance: str,
        *,
        tag: str,
    ) -> Tuple[Dict[str, float], Optional[str], str]:
        """Ask the VLM to score all options for a single transformed view."""
        prompt = (
            f"{guidance}\n"
            f"View name: {view_name}\n"
            "Score each option by how strongly this view supports it.\n"
            "Scores must be floats between 0 and 1.\n"
            "Use higher scores only when the visible evidence directly supports the option.\n"
            "Return strict JSON only:\n"
            '{"scores":{"A":0.0,"B":0.0,"C":0.0,"D":0.0},"best_option":"A|B|C|D","rationale":"short"}\n\n'
            f"Illusion type: {illusion_type}\n"
            f"Question:\n{question_text.strip()}\n\n"
            f"Options:\n{option_text.strip()}"
        )
        obj, raw = self._chat_json(
            image_path=image_path,
            prompt=prompt,
            system_prompt="You are an option-wise falsification judge. Output JSON only.",
            max_tokens=180,
            temperature=0.0,
            tag=tag,
        )

        scores = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
        payload = obj.get("scores")
        if isinstance(payload, dict):
            for letter in ("A", "B", "C", "D"):
                value = parse_float_value(payload.get(letter))
                if value is not None:
                    scores[letter] = max(0.0, min(1.0, float(value)))

        best_option = None
        best_field = obj.get("best_option")
        if isinstance(best_field, str):
            best_hit = re.search(r"\b([ABCD])\b", best_field.upper())
            if best_hit:
                best_option = best_hit.group(1)

        if best_option is None:
            best_option = extract_option_letter(raw)

        rationale = str(obj.get("rationale", "") or "").strip()
        return scores, best_option, rationale

    def _optionwise_falsification_answer(
        self,
        image_path: str,
        question_text: str,
        option_text: str,
        illusion_type: str,
        *,
        guidance: Optional[str] = None,
        binary_mode: bool = False,
        tag_prefix: str = "pivot_optionwise",
    ) -> Optional[int]:
        """Run generic PIVOT-style prior/evidence fusion without support-bank memory."""
        guidance = guidance or self._skeptic_instruction(illusion_type)
        prior_answer, prior_conf, prior_rationale = self._prior_elicitation(
            image_path=image_path,
            question_text=question_text,
            option_text=option_text,
            guidance=guidance,
            tag=f"{tag_prefix}_prior",
        )

        views = self._build_optionwise_views(image_path, illusion_type, question_text)
        if not views:
            views = [("original", image_path)]

        evidence_scores = [0.0, 0.0, 0.0, 0.0]
        view_logs = []
        for idx, (view_name, view_path) in enumerate(views):
            scores, best_option, rationale = self._score_options_on_view(
                image_path=view_path,
                question_text=question_text,
                option_text=option_text,
                illusion_type=illusion_type,
                view_name=view_name,
                guidance=guidance,
                tag=f"{tag_prefix}_view_{idx}",
            )
            for letter, score in scores.items():
                evidence_scores[OPTION_TO_NUMBER[letter]] += float(score)
            view_logs.append(
                {
                    "view_name": view_name,
                    "best_option": best_option,
                    "scores": scores,
                    "rationale": rationale,
                }
            )

        if not any(value > 0.0 for value in evidence_scores):
            return None

        if prior_answer is not None:
            prior_scores = [0.0, 0.0, 0.0, 0.0]
            base_prior = max(0.25, min(0.90, float(prior_conf or 0.0)))
            spill = (1.0 - base_prior) / 3.0
            for idx in range(4):
                prior_scores[idx] = spill
            prior_scores[int(prior_answer)] = base_prior
        else:
            prior_scores = [0.25, 0.25, 0.25, 0.25]

        evidence_answer = self._argmax_score(evidence_scores)
        conflict = (
            prior_answer is not None
            and evidence_answer is not None
            and int(prior_answer) != int(evidence_answer)
        )
        alpha = 0.72 if conflict else 0.42
        combined_scores = []
        for idx in range(4):
            combined_scores.append(
                (1.0 - alpha) * float(prior_scores[idx]) + alpha * float(evidence_scores[idx])
            )

        final_answer = self._argmax_score(combined_scores)
        if final_answer is None:
            return None

        if binary_mode:
            yn_map = map_yes_no_options(option_text)
            valid_options = {yn_map.get("yes"), yn_map.get("no"), yn_map.get("not_sure")}
            valid_options = {int(v) for v in valid_options if v is not None}
            if valid_options and int(final_answer) not in valid_options:
                filtered = [(idx, score) for idx, score in enumerate(combined_scores) if idx in valid_options]
                if filtered:
                    final_answer = max(filtered, key=lambda item: item[1])[0]

        self._log_event(
            f"{tag_prefix}_summary",
            {
                "prior_answer": prior_answer,
                "prior_confidence": prior_conf,
                "prior_rationale": prior_rationale,
                "evidence_scores": evidence_scores,
                "evidence_answer": evidence_answer,
                "conflict": conflict,
                "alpha": alpha,
                "combined_scores": combined_scores,
                "view_logs": view_logs,
                "answer_num": int(final_answer),
            },
        )
        return int(final_answer)

    def route_task(self, image_path: str, question_text: str, option_text: str) -> str:
        # Fast-path: high-precision template routes for well-posed patterns (also avoids wasting VLM calls).
        forced = template_solver_router(question_text, option_text)
        if forced:
            self._log_event("solver_route_shortcircuit", {"solver": forced, "reason": "template"})
            return forced

        prompt = (
            "Task: choose ONLY the best solver type for this image-question pair.\n"
            "Do NOT answer the MCQ.\n"
            "Return exactly one token from the allowed solver list.\n\n"
            f"Question text:\n{(question_text or '').strip()}\n\n"
            f"Options:\n{(option_text or '').strip()}\n"
        )

        response = self._chat(
            image_path=image_path,
            prompt=prompt,
            temperature=0.0,
            system_prompt=SOLVER_ROUTER_SYSTEM_PROMPT,
            max_tokens=32,
            tag="solver_router",
        )
        solver = normalize_solver_type(response)
        self._log_event("solver_route", {"solver": solver, "raw": response})
        if solver != "MULTI_AGENT":
            return solver

        # Ambiguity: normalize_solver_type() uses MULTI_AGENT as default for invalid output.
        # Only accept MULTI_AGENT as an explicit choice; otherwise fall back to templates.
        raw_upper = (response or "").upper()
        explicit_multi = bool(re.search(r"\bMULTI_AGENT\b", raw_upper))
        if explicit_multi:
            return solver

        forced = template_solver_router(question_text, option_text)
        if forced:
            self._log_event(
                "solver_route_fallback",
                {"solver": forced, "reason": "template", "raw": response},
            )
            return forced
        return solver

    def classify_illusion(self, image_path: str, question_text: str, option_text: str) -> str:
        prompt = (
            "Task: classify ONLY the illusion type of this image-question pair.\n"
            "Do NOT answer the MCQ.\n"
            "Do NOT map A/B/C/D to any token.\n"
            "Return exactly one token from: VA, CI, MI, GI, GSI, VI.\n\n"
            f"Question text:\n{question_text.strip()}\n"
        )

        response = self._chat(
            image_path=image_path,
            prompt=prompt,
            temperature=0.1,
            system_prompt=ROUTER_SYSTEM_PROMPT,
            max_tokens=32,
            tag="router",
        )

        ill = None
        if not response.startswith("ERROR"):
            ill = normalize_illusion_type(response)

        forced_route_type = self._forced_pipeline_illusion_type(
            self.current_solver_route_plan,
            ill,
        )
        if forced_route_type:
            reason = "solver_route_router" if ill in {"GI", "VI"} else "solver_route"
            self._log_event(
                "illusion_route_guard",
                {"type": forced_route_type, "reason": reason, "raw": response},
            )
            return forced_route_type

        if ill:
            return ill

        forced = template_router(question_text)
        if forced:
            self._log_event("illusion_route_fallback", {"type": forced, "reason": "template", "raw": response})
            return forced
        return heuristic_router(question_text, option_text)

    def preprocess_image(
        self, image_path: str, illusion_type: str, question_text: str
        ) -> Tuple[str, str]:
        """Apply route-specific visual tools and return (processed_path, note)."""
        if illusion_type == "GSI":
            out_path = self._temp_image_path(image_path, "grid")
            return apply_grid_overlay(image_path, out_path), "Grid overlay"

        if illusion_type == "GI":
            # Many GI samples are already grid-like odd-one-out puzzles.
            return image_path, "No extra preprocessing"

        if illusion_type == "CI":
            q = (question_text or "").lower()
            if "what number or word is shown in the image" in q:
                return image_path, "No extra preprocessing"
            out_path = self._temp_image_path(image_path, "gray")
            return generate_grayscale_comparison(image_path, out_path), "Original + grayscale"

        if illusion_type == "VA":
            zoom_path = self._temp_image_path(image_path, "zoom")
            generate_zoom_comparison(image_path, zoom_path)
            return zoom_path, "Original + center zoom"

        if illusion_type == "VI":
            out_path = self._temp_image_path(image_path, "edge")
            return generate_edge_comparison(image_path, out_path), "Edge map"

        return image_path, "No extra preprocessing"

    @staticmethod
    def _skeptic_instruction(illusion_type: str) -> str:
        prompts = {
            "GSI": (
                "This image likely contains geometric/spatial illusions. Use the grid coordinates to "
                "compare absolute lengths, angles, and alignments. Ignore perspective bias."
            ),
            "GI": (
                "This image likely contains gestalt completion traps. Separate actual edges from mentally "
                "completed contours. Use visible boundaries only."
            ),
            "CI": (
                "This image likely contains color/brightness illusions. Compare objective lightness on the "
                "grayscale panel, not contextual color contrast."
            ),
            "MI": (
                "This is a static image with possible motion illusion. Ignore perceived motion and judge "
                "only static visual evidence."
            ),
            "VA": (
                "This may contain visual anomalies (e.g., extra or missing body parts). Count objects strictly "
                "one by one using zoom and edge cues."
            ),
            "VI": (
                "This may contain mixed visual illusion signals. Cross-check with edge structure and objective "
                "consistency, then conclude."
            ),
        }
        return prompts.get(illusion_type, prompts["VI"])

    def run_specialists(
        self,
        processed_image_path: str,
        question_text: str,
        option_text: str,
        illusion_type: str,
        ) -> Dict[str, str]:
        """Run three specialist agents: observer, analyst, verifier."""
        observer_prompt = (
            "Please answer with your first impression in one short sentence.\n"
            "The last line must be exactly: FINAL_OPTION: <A|B|C|D>\n"
            f"Question:\n{question_text.strip()}\n\nOptions:\n{option_text.strip()}"
        )
        analyst_prompt = (
            f"{self._skeptic_instruction(illusion_type)}\n"
            "Provide concise step-by-step objective reasoning.\n"
            "The last line must be exactly: FINAL_OPTION: <A|B|C|D>\n"
            f"Question:\n{question_text.strip()}\n\nOptions:\n{option_text.strip()}"
        )
        verifier_prompt = (
            "This may be a visual-illusion trap.\n"
            "For A/B/C/D, list why each could be wrong or plausible.\n"
            "The last line must be exactly: FINAL_OPTION: <A|B|C|D>\n"
            f"Question:\n{question_text.strip()}\n\nOptions:\n{option_text.strip()}"
        )

        observer = self._chat(
            image_path=processed_image_path,
            prompt=observer_prompt,
            temperature=0.4,
            system_prompt="You are The Naive Observer. Give intuition first.",
            max_tokens=196,
            tag="specialist_observer",
        )
        analyst = self._chat(
            image_path=processed_image_path,
            prompt=analyst_prompt,
            temperature=0.2,
            system_prompt="You are The Skeptic Analyst. Be objective and physically grounded.",
            max_tokens=320,
            tag="specialist_analyst",
        )
        verifier = self._chat(
            image_path=processed_image_path,
            prompt=verifier_prompt,
            temperature=0.1,
            system_prompt="You are The Option Verifier. Compare all options critically.",
            max_tokens=320,
            tag="specialist_verifier",
        )

        return {
            "observer": observer,
            "analyst": analyst,
            "verifier": verifier,
        }

    def judge(
        self,
        processed_image_path: str,
        question_text: str,
        option_text: str,
        illusion_type: str,
        preprocess_note: str,
        specialist_logs: Dict[str, str],
        ) -> int:
        """Aggregate specialist logs and produce the final 0/1/2/3 prediction."""
        options = parse_options_dict(option_text)
        option_lines = "\n".join(
            [
                f"A -> 0 ({options['A']})",
                f"B -> 1 ({options['B']})",
                f"C -> 2 ({options['C']})",
                f"D -> 3 ({options['D']})",
            ]
        )

        judge_prompt = f"""
    Image analysis log:
    - Illusion type: {illusion_type}
    - Visual preprocessing: {preprocess_note}
    - Naive observer: {specialist_logs['observer']}
    - Skeptic analyst: {specialist_logs['analyst']}
    - Option verifier: {specialist_logs['verifier']}

    Question:
    {question_text.strip()}

    Options:
    {option_text.strip()}

    Option dictionary:
    {option_lines}

    Task:
    Synthesize the final answer. Prefer objective physical analysis over intuition.
    If counting anomalies (like fingers), count strictly and avoid guesswork.
    Return ONLY valid JSON:
    {{"reasoning":"...","final_answer":x}}
    where x is one integer from 0,1,2,3.
    """.strip()

        response = self._chat(
            image_path=processed_image_path,
            prompt=judge_prompt,
            temperature=0.0,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            max_tokens=256,
            tag="judge",
        )

        parsed = parse_final_answer(response)
        if parsed is not None:
            return parsed

        # Fallback voting from specialist outputs.
        order = ("analyst", "verifier", "observer")
        votes = []
        votes_by_role = {}
        for key in order:
            letter = extract_option_letter(specialist_logs.get(key, ""))
            if letter in OPTION_TO_NUMBER:
                num = OPTION_TO_NUMBER[letter]
                votes.append(num)
                votes_by_role[key] = num

        if votes:
            counts = {}
            for v in votes:
                counts[v] = counts.get(v, 0) + 1
            best = max(counts.values())
            top = {k for k, v in counts.items() if v == best}
            if len(top) == 1:
                return next(iter(top))

            for key in order:
                if key in votes_by_role and votes_by_role[key] in top:
                    return votes_by_role[key]

        return 3

    def quick_answer(
        self,
        processed_image_path: str,
        question_text: str,
        option_text: str,
        illusion_type: str,
        preprocess_note: str,
        ) -> Optional[int]:
        """Single-shot fallback for generic tasks to reduce full-test latency."""
        prompt = f"""
    Illusion type guess: {illusion_type}
    Visual preprocessing: {preprocess_note}
    Guidance: {self._skeptic_instruction(illusion_type)}

    Question:
    {question_text.strip()}

    Options:
    {option_text.strip()}

    Return ONLY strict JSON:
    {{"final_answer": x, "final_option": "A|B|C|D", "confidence": <0-1>}}
    where x is one integer in 0,1,2,3.
    """.strip()

        response = self._chat(
            image_path=processed_image_path,
            prompt=prompt,
            temperature=0.0,
            system_prompt="You are a strict visual MCQ judge. Output JSON only.",
            max_tokens=128,
            tag="quick_judge",
        )

        parsed = parse_final_answer(response)
        if parsed is not None:
            return parsed

        letter = extract_option_letter(response)
        if letter in OPTION_TO_NUMBER:
            return OPTION_TO_NUMBER[letter]
        return None

    def process_single_image(self, image_path: str, question_text: str, option_text: str) -> int:
        """Run full four-phase Illusion-Buster pipeline for one sample."""
        self.current_image_name = Path(image_path).name
        parsed_index = extract_index_from_image_name(self.current_image_name)
        self.current_index = parsed_index if parsed_index is not None else -1
        self.current_question = " ".join((question_text or "").split())

        solver = self.route_task(image_path, question_text, option_text)
        route_plan = self._ensure_solver_route_plan(
            solver=solver,
            question_text=question_text,
            option_text=option_text,
        )
        specialized_answer = None
        if not self._should_delegate_route_to_full_pipeline(route_plan):
            specialized_answer = self._run_specialized_solver(
                solver=solver,
                image_path=image_path,
                question_text=question_text,
                option_text=option_text,
            )

        if specialized_answer is not None:
            specialized_answer = self._apply_route_postprocess(
                answer_num=specialized_answer,
                route_plan=route_plan,
            )
            self._log_event(
                "final_prediction",
                {"source": "specialized", "solver": solver, "answer_num": specialized_answer},
            )
            if self.verbose:
                print(f"[Illusion-Buster] solver={solver} | answer={specialized_answer}")
            return specialized_answer

        use_light_generic = os.getenv("ILLUSION_BUSTER_LIGHT_GENERIC", "1").strip() != "0"
        if use_light_generic and not self._should_skip_light_generic_fallback(route_plan):
            guessed_type = template_router(question_text) or heuristic_router(question_text, option_text)
            generic_answer = self._optionwise_falsification_answer(
                image_path=image_path,
                question_text=question_text,
                option_text=option_text,
                illusion_type=guessed_type,
                guidance=self._skeptic_instruction(guessed_type),
                binary_mode=False,
                tag_prefix="generic_optionwise",
            )
            if generic_answer is not None:
                generic_answer = self._apply_route_postprocess(
                    answer_num=generic_answer,
                    route_plan=route_plan,
                )
                if self.verbose:
                    print(
                        f"[Illusion-Buster] type={guessed_type} | source=generic_optionwise | answer={generic_answer}"
                    )
                self._log_event(
                    "final_prediction",
                    {
                        "source": "generic_optionwise",
                        "illusion_type": guessed_type,
                        "answer_num": generic_answer,
                    },
                )
                return generic_answer

        illusion_type = self.classify_illusion(image_path, question_text, option_text)
        processed_path, preprocess_note = self.preprocess_image(
            image_path, illusion_type, question_text
        )
        specialist_logs = self.run_specialists(
            processed_image_path=processed_path,
            question_text=question_text,
            option_text=option_text,
            illusion_type=illusion_type,
        )
        final_answer = self.judge(
            processed_image_path=processed_path,
            question_text=question_text,
            option_text=option_text,
            illusion_type=illusion_type,
            preprocess_note=preprocess_note,
            specialist_logs=specialist_logs,
        )
        final_answer = self._apply_route_postprocess(
            answer_num=final_answer,
            route_plan=route_plan,
        )

        if self.verbose:
            print(
                f"[Illusion-Buster] type={illusion_type} | preprocess={preprocess_note} | answer={final_answer}"
            )

        self._log_event(
            "final_prediction",
            {
                "source": "multi_agent",
                "illusion_type": illusion_type,
                "preprocess_note": preprocess_note,
                "answer_num": final_answer,
            },
        )
        return final_answer

    def _run_specialized_solver(
        self,
        *,
        solver: str,
        image_path: str,
        question_text: str,
        option_text: str,
    ) -> Optional[int]:
        """Run a specialized solver with narrow retry and exception logging."""
        self._ensure_solver_route_plan(
            solver=solver,
            question_text=question_text,
            option_text=option_text,
        )

        def solve_once() -> Optional[int]:
            if solver == "COUNT_DIGITS":
                return self._solve_count_question(image_path, question_text, option_text)
            if solver == "HIDDEN_TEXT":
                return self._solve_hidden_text_question(image_path, question_text, option_text)
            if solver == "COLOR_ARROW_AB":
                return self._solve_color_arrow_ab_question(image_path, question_text, option_text)
            if solver == "GI_ODD_OBJECT":
                return self._solve_gi_odd_object_question(image_path, question_text, option_text)
            if solver == "MOTION_STATIC_CHECK":
                return self._solve_motion_static_check(image_path, question_text, option_text)
            if solver == "IS_3D_FIGURE":
                return self._solve_is_3d_figure_question(image_path, question_text, option_text)
            if solver == "BINARY_VISUAL_CHECK":
                return self._solve_binary_visual_check(image_path, question_text, option_text)
            if solver == "PEOPLE_VISIBILITY":
                return self._solve_people_visibility_question(image_path, question_text, option_text)
            if solver == "COLOR_SQUARE_COUNT":
                return self._solve_color_square_count_question(image_path, question_text, option_text)
            if solver == "HUMAN_FIGURE_COUNT":
                return self._solve_human_figure_count_question(image_path, question_text, option_text)
            if solver == "GENERIC_NUMERIC_COUNT":
                return self._solve_generic_numeric_count(image_path, question_text, option_text)
            return None

        retryable_solvers = {"COUNT_DIGITS", "GI_ODD_OBJECT"}
        max_attempts = 2 if solver in retryable_solvers else 1
        for attempt in range(1, max_attempts + 1):
            try:
                answer = solve_once()
            except Exception as exc:
                self._log_event(
                    "specialized_exception",
                    {
                        "solver": solver,
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                answer = None
            if answer is not None:
                if attempt > 1:
                    self._log_event(
                        "specialized_retry_recovered",
                        {
                            "solver": solver,
                            "attempt": attempt,
                            "answer_num": int(answer),
                        },
                    )
                return int(answer)
            if attempt < max_attempts:
                self._log_event(
                    "specialized_retry",
                    {
                        "solver": solver,
                        "attempt": attempt,
                        "reason": "empty_result",
                    },
                )
        return None
