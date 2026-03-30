from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import VLM_LOG_LOCK, _get_vlm_semaphore, _safe_int
from .constants import *
from .parsing import *
from .vision_client import OpenAIVisionClient


class FrameworkBase:
    """Shared Illusion-Buster base behavior."""

    def __init__(
        self,
        client: Optional[OpenAIVisionClient],
        temp_dir: str,
        verbose: bool = False,
        vlm_log_path: Optional[str] = None,
        *,
        count_missing_alpha: int = 0,
        count_bias_beta: int = 0,
        ):
        self.client = client
        self.temp_dir = Path(temp_dir)
        self.verbose = verbose
        self.vlm_log_path = vlm_log_path
        self.counter = 0
        self.current_image_name = ""
        self.current_index = -1
        self.current_question = ""
        self.current_solver_route_plan: Dict[str, object] = {}
        self._chat_cache: Dict[Tuple, str] = {}
        self._vlm_sem = _get_vlm_semaphore()
        # COUNT_DIGITS bias correction:
        # final_count_est = base_count + alpha * missing_max + beta
        self.count_missing_alpha = int(count_missing_alpha)
        self.count_bias_beta = int(count_bias_beta)

    def _temp_image_path(self, image_path: str, tag: str) -> str:
        stem = Path(image_path).stem
        path = self.temp_dir / f"{stem}_{self.counter:05d}_{tag}.png"
        self.counter += 1
        return str(path)

    @staticmethod
    def _normalized_question(question_text: str) -> str:
        return (question_text or "").replace("\n", " ").strip().lower()

    def _current_route_field(self, key: str) -> str:
        """Return one field from the current solver route payload as text."""
        payload = self.current_solver_route_plan or {}
        value = payload.get(key, "")
        return str(value or "")

    def _current_route_id(self) -> str:
        """Return the active specialized route id, if any."""
        return self._current_route_field("route_id")

    def _current_route_subroute(self) -> str:
        """Return the active specialized subroute, if any."""
        return self._current_route_field("subroute")

    @staticmethod
    def _majority_vote(values: List[int], fallback: int = 3) -> int:
        if not values:
            return fallback
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        best = max(counts.values())
        winners = [k for k, v in counts.items() if v == best]
        return min(winners)

    def _log_event(self, event: str, payload: Dict) -> None:
        if not self.vlm_log_path:
            return
        record = {
            "ts": round(time.time(), 3),
            "event": event,
            "image_name": self.current_image_name,
            "index": self.current_index,
            "question": self.current_question,
            "payload": payload,
        }
        line = json.dumps(record, ensure_ascii=False)
        with VLM_LOG_LOCK:
            with open(self.vlm_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    @staticmethod
    def _resolve_image_preset(tag: str, image_path: str) -> Tuple[int, int, str, bool]:
        """Resolve image encode policy for a VLM call (payload vs. detail tradeoff)."""
        max_side_default = _safe_int(os.getenv("VLM_IMAGE_MAX_SIDE", "1024"), 1024)
        max_side_router = _safe_int(os.getenv("VLM_IMAGE_MAX_SIDE_ROUTER", "768"), 768)
        max_side_detail = _safe_int(os.getenv("VLM_IMAGE_MAX_SIDE_DETAIL", "1600"), 1600)
        max_side_marker = _safe_int(os.getenv("VLM_IMAGE_MAX_SIDE_MARKER", "1280"), 1280)

        quality_default = _safe_int(os.getenv("VLM_IMAGE_QUALITY", "85"), 85)
        quality_detail = _safe_int(os.getenv("VLM_IMAGE_QUALITY_DETAIL", "92"), 92)

        fmt = (os.getenv("VLM_IMAGE_FORMAT", "jpeg") or "jpeg").strip().lower()
        reencode = os.getenv("VLM_IMAGE_REENCODE", "1").strip() != "0"

        t = (tag or "").lower()
        ms = int(max_side_default)
        q = int(quality_default)

        if t in ("router", "solver_router") or t.endswith("_router"):
            ms = int(max_side_router)
        elif "hidden" in t or t == "judge" or t.startswith("judge_"):
            ms = int(max_side_detail)
            q = int(quality_detail)
        elif t.startswith("count_") or "count_select" in t:
            ms = int(max_side_marker)
            q = max(int(quality_default), 88)

        # If the source is already tiny, avoid re-encode overhead.
        try:
            if Path(image_path).stat().st_size <= 64 * 1024:
                reencode = False
        except Exception:
            pass

        return ms, q, fmt, bool(reencode)

    def _chat(
        self,
        image_path: str,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
        tag: str,
        ) -> str:
        image_max_side, image_quality, image_format, image_reencode = self._resolve_image_preset(
            tag, image_path
        )
        cache_key = (
            str(image_path),
            str(system_prompt or ""),
            str(prompt),
            float(temperature),
            int(max_tokens),
            int(image_max_side),
            int(image_quality),
            str(image_format),
            bool(image_reencode),
        )
        if cache_key in self._chat_cache:
            raw = self._chat_cache[cache_key]
        else:
            sem = self._vlm_sem
            if sem is None:
                raw = self.client.chat(
                    image_path=image_path,
                    prompt=prompt,
                    temperature=temperature,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    image_max_side=image_max_side,
                    image_quality=image_quality,
                    image_format=image_format,
                    image_reencode=image_reencode,
                )
            else:
                with sem:
                    raw = self.client.chat(
                        image_path=image_path,
                        prompt=prompt,
                        temperature=temperature,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        image_max_side=image_max_side,
                        image_quality=image_quality,
                        image_format=image_format,
                        image_reencode=image_reencode,
                    )

            # Extra retries for transient "ERROR:" responses (timeouts / gateway errors).
            try:
                extra = int(os.getenv("ILLUSION_BUSTER_EXTRA_ERROR_RETRIES", "1"))
            except ValueError:
                extra = 1
            if isinstance(raw, str) and raw.startswith("ERROR:") and extra > 0:
                for attempt in range(extra):
                    time.sleep(min(6.0, 1.0 + 1.5 * attempt))
                    sem = self._vlm_sem
                    if sem is None:
                        retry_raw = self.client.chat(
                            image_path=image_path,
                            prompt=prompt,
                            temperature=temperature,
                            system_prompt=system_prompt,
                            max_tokens=max_tokens,
                            image_max_side=image_max_side,
                            image_quality=image_quality,
                            image_format=image_format,
                            image_reencode=image_reencode,
                        )
                    else:
                        with sem:
                            retry_raw = self.client.chat(
                                image_path=image_path,
                                prompt=prompt,
                                temperature=temperature,
                                system_prompt=system_prompt,
                                max_tokens=max_tokens,
                                image_max_side=image_max_side,
                                image_quality=image_quality,
                                image_format=image_format,
                                image_reencode=image_reencode,
                            )
                    self._log_event(
                        "vlm_retry",
                        {"tag": tag, "attempt": attempt + 1, "raw_response": retry_raw},
                    )
                    if isinstance(retry_raw, str) and not retry_raw.startswith("ERROR:"):
                        raw = retry_raw
                        break
            self._chat_cache[cache_key] = raw
        self._log_event(
            "vlm_call",
            {
                "tag": tag,
                "image_path": image_path,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "system_prompt": system_prompt or "",
                "prompt": prompt,
                "raw_response": raw,
            },
        )
        return raw

    def _chat_json(
        self,
        image_path: str,
        prompt: str,
        system_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.0,
        tag: str = "json",
        ) -> Tuple[Dict, str]:
        raw = self._chat(
            image_path=image_path,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            tag=tag,
        )
        objs = extract_json_objects(raw)
        return (objs[-1] if objs else {}), raw

    @staticmethod
    def _extract_option_from_obj_or_text(obj: Dict, raw: str) -> Optional[str]:
        for key in ("final_option", "option", "answer", "prediction"):
            if key not in obj:
                continue
            value = obj[key]
            if isinstance(value, str):
                letter_match = re.search(r"\b([ABCD])\b", value.upper())
                if letter_match:
                    return letter_match.group(1)
                number_match = re.search(r"\b([0-3])\b", value)
                if number_match:
                    return number_to_option(int(number_match.group(1)))
            num = extract_first_int(value)
            if num is not None and 0 <= num <= 3:
                return number_to_option(num)
        return extract_option_letter(raw)
