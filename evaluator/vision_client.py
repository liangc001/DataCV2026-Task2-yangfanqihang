from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import random
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from .config import VLMSettings
from .deps import Image, RESAMPLING_LANCZOS, requests

class OpenAIVisionClient:
    """OpenAI-compatible vision chat client using HTTP requests only."""

    def __init__(self, settings: VLMSettings):
        self.settings = settings
        self._local = threading.local()
        self._image_cache: Dict[Tuple, str] = {}
        self._image_cache_lock = threading.Lock()
        self._preferred_api_style_lock = threading.Lock()
        self._preferred_api_style: Optional[str] = None

    def _get_session(self):
        if requests is None:
            return None
        session = getattr(self._local, "session", None)
        if session is not None:
            return session

        session = requests.Session()
        try:
            pool_max = int(os.getenv("VLM_POOL_MAXSIZE", "16"))
        except ValueError:
            pool_max = 16
        pool_max = max(4, pool_max)
        try:
            pool_conn = int(os.getenv("VLM_POOL_CONNECTIONS", "16"))
        except ValueError:
            pool_conn = 16
        pool_conn = max(4, pool_conn)

        try:
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=pool_conn,
                pool_maxsize=pool_max,
                max_retries=0,
            )
            session.mount("http://", adapter)
            session.mount("https://", adapter)
        except Exception:
            # Safe fallback: keep default Session adapter settings.
            pass

        self._local.session = session
        return session

    def _get_preferred_api_style(self) -> Optional[str]:
        with self._preferred_api_style_lock:
            return self._preferred_api_style

    def _set_preferred_api_style(self, api_style: Optional[str]) -> None:
        if api_style not in ("chat", "responses", None):
            return
        with self._preferred_api_style_lock:
            self._preferred_api_style = api_style

    @staticmethod
    def _safe_int_env(name: str, default: int) -> int:
        try:
            return int(os.getenv(name, str(default)))
        except ValueError:
            return int(default)

    @staticmethod
    def _safe_float_env(name: str, default: float) -> float:
        try:
            return float(os.getenv(name, str(default)))
        except ValueError:
            return float(default)

    def _image_to_data_url(
        self,
        image_path: str,
        *,
        max_side: Optional[int] = None,
        quality: Optional[int] = None,
        image_format: Optional[str] = None,
        reencode: bool = True,
    ) -> str:
        """Convert an image file into a data URL with optional resize/compression.

        This helps reduce payload size (and therefore timeout probability) under
        OpenAI-compatible vision APIs.
        """
        if max_side is None:
            try:
                max_side = int(os.getenv("VLM_IMAGE_MAX_SIDE", "1024"))
            except ValueError:
                max_side = 1024
        max_side = int(max_side) if max_side is not None else 0
        if quality is None:
            try:
                quality = int(os.getenv("VLM_IMAGE_QUALITY", "85"))
            except ValueError:
                quality = 85
        quality = max(30, min(95, int(quality)))
        image_format = (image_format or os.getenv("VLM_IMAGE_FORMAT", "jpeg")).strip().lower() or "jpeg"

        stat = None
        try:
            stat = Path(image_path).stat()
        except Exception:
            stat = None
        cache_key = (
            str(image_path),
            int(getattr(stat, "st_mtime_ns", 0) or 0),
            int(max_side),
            int(quality),
            str(image_format),
            bool(reencode),
        )
        with self._image_cache_lock:
            cached = self._image_cache.get(cache_key)
        if cached:
            return cached

        mime = "image/jpeg" if image_format in ("jpg", "jpeg") else "image/png"
        # Default: no re-encoding -> base64 the original bytes.
        if not reencode or Image is None or max_side <= 0:
            src_mime, _ = mimetypes.guess_type(image_path)
            if src_mime:
                mime = src_mime
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            out = f"data:{mime};base64,{b64}"
            with self._image_cache_lock:
                self._image_cache[cache_key] = out
            return out

        # Re-encode path: resize + JPEG/PNG to shrink payload.
        try:
            img = Image.open(image_path)
            if img.mode not in ("RGB", "L"):
                # Composite alpha onto a dark background to preserve marker contrast.
                if "A" in img.getbands():
                    bg = Image.new("RGBA", img.size, (18, 18, 18, 255))
                    bg.alpha_composite(img.convert("RGBA"))
                    img = bg.convert("RGB")
                else:
                    img = img.convert("RGB")
            else:
                img = img.convert("RGB")

            w, h = img.size
            if max(w, h) > int(max_side):
                scale = float(max_side) / float(max(1, max(w, h)))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                img = img.resize((nw, nh), RESAMPLING_LANCZOS)

            buf = io.BytesIO()
            if image_format in ("jpg", "jpeg"):
                img.save(buf, format="JPEG", quality=quality, optimize=True)
                mime = "image/jpeg"
            else:
                img.save(buf, format="PNG", optimize=True)
                mime = "image/png"
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            out = f"data:{mime};base64,{b64}"
        except Exception:
            src_mime, _ = mimetypes.guess_type(image_path)
            if src_mime:
                mime = src_mime
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            out = f"data:{mime};base64,{b64}"

        with self._image_cache_lock:
            self._image_cache[cache_key] = out
        return out

    @staticmethod
    def _normalize_content(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    texts.append(item.get("text", ""))
                elif isinstance(item, str):
                    texts.append(item)
            return "\n".join(t for t in texts if t)
        return str(content)

    @staticmethod
    def _normalize_responses_output(data: Dict) -> str:
        output_text = data.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()
        if isinstance(output_text, list):
            texts = [str(item).strip() for item in output_text if str(item).strip()]
            if texts:
                return "\n".join(texts)

        texts = []
        output = data.get("output")
        if isinstance(output, list):
            for item in output:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "output_text":
                    text = str(item.get("text", "")).strip()
                    if text:
                        texts.append(text)
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "output_text":
                            text = str(part.get("text", "")).strip()
                            if text:
                                texts.append(text)
        if texts:
            return "\n".join(texts)
        return json.dumps(data, ensure_ascii=False)

    @staticmethod
    def _is_empty_model_text(text: str) -> bool:
        return not str(text or "").strip()

    def _is_retryable_exception(self, exc: Exception) -> bool:
        status = None
        try:
            status = getattr(getattr(exc, "response", None), "status_code", None)
        except Exception:
            status = None

        if status in (408, 409, 425, 429, 500, 502, 503, 504):
            return True

        if requests is not None:
            try:
                if isinstance(
                    exc,
                    (
                        requests.exceptions.Timeout,
                        requests.exceptions.ConnectionError,
                        requests.exceptions.ChunkedEncodingError,
                    ),
                ):
                    return True
            except Exception:
                pass
        return False

    def _compute_retry_delay(self, attempt: int) -> float:
        base_sleep = max(0.1, self._safe_float_env("VLM_RETRY_BASE_SLEEP", 0.6))
        max_sleep = max(base_sleep, self._safe_float_env("VLM_RETRY_MAX_SLEEP", 8.0))
        jitter = max(0.0, self._safe_float_env("VLM_RETRY_JITTER", 0.25))
        delay = min(max_sleep, base_sleep * (2 ** max(0, int(attempt))))
        if jitter > 0.0:
            delay += random.uniform(0.0, jitter)
        return min(delay, max_sleep + jitter)

    def _request_json_with_retry(self, url: str, headers: Dict, payload: Dict, timeout) -> Dict:
        configured_retries = max(int(self.settings.retries), 0)
        min_attempts = max(1, self._safe_int_env("VLM_MIN_RETRY_ATTEMPTS", max(configured_retries + 1, 3)))
        max_attempts = max(min_attempts, self._safe_int_env("VLM_MAX_RETRY_ATTEMPTS", max(configured_retries + 1, 8)))
        retry_deadline_s = max(
            float(timeout[1]) if isinstance(timeout, tuple) and len(timeout) >= 2 else float(self.settings.timeout_s),
            self._safe_float_env("VLM_RETRY_DEADLINE_S", max(float(self.settings.timeout_s) * 3.0, 180.0)),
        )
        started_at = time.monotonic()
        last_error = None

        for attempt in range(max_attempts):
            try:
                session = self._get_session()
                post = session.post if session is not None else requests.post
                response = post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
                response.raise_for_status()
                return response.json()
            except Exception as e:
                last_error = e
                elapsed = time.monotonic() - started_at
                retryable = self._is_retryable_exception(e)
                if not retryable:
                    raise last_error
                if attempt + 1 >= max_attempts or elapsed >= retry_deadline_s:
                    raise last_error
                time.sleep(self._compute_retry_delay(attempt))

        raise last_error if last_error is not None else RuntimeError("Unknown request error")

    def _request_json(self, url: str, headers: Dict, payload: Dict, timeout) -> Dict:
        return self._request_json_with_retry(url, headers, payload, timeout)

    def _chat_via_completions(
        self,
        url: str,
        headers: Dict,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
        image_url: str,
        timeout,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        )

        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self.settings.max_tokens,
            "seed": 42,
        }
        reasoning_effort = os.getenv("VLM_REASONING_EFFORT", "").strip()
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        data = self._request_json(url, headers, payload, timeout)
        message = data.get("choices", [{}])[0].get("message", {})
        text = self._normalize_content(message.get("content", ""))
        if self._is_empty_model_text(text):
            raise RuntimeError("Empty model response from chat/completions")
        return text

    def _chat_via_responses(
        self,
        url: str,
        headers: Dict,
        prompt: str,
        system_prompt: Optional[str],
        max_tokens: Optional[int],
        image_url: str,
        timeout,
    ) -> str:
        user_content = [{"type": "input_text", "text": prompt}]
        user_content.append({"type": "input_image", "image_url": image_url})

        payload = {
            "model": self.settings.model,
            "input": [{"role": "user", "content": user_content}],
            "max_output_tokens": max_tokens or self.settings.max_tokens,
        }
        if system_prompt:
            payload["instructions"] = system_prompt

        data = self._request_json(url, headers, payload, timeout)
        text = self._normalize_responses_output(data)
        if self._is_empty_model_text(text):
            raise RuntimeError("Empty model response from responses")
        return text

    def chat(
        self,
        image_path: str,
        prompt: str,
        temperature: float = 0.2,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        image_max_side: Optional[int] = None,
        image_quality: Optional[int] = None,
        image_format: Optional[str] = None,
        image_reencode: bool = True,
    ) -> str:
        if requests is None:
            return "ERROR: requests is not installed"

        image_url = self._image_to_data_url(
            image_path,
            max_side=image_max_side,
            quality=image_quality,
            image_format=image_format,
            reencode=image_reencode,
        )
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            connect_timeout = float(os.getenv("VLM_CONNECT_TIMEOUT", "10"))
        except ValueError:
            connect_timeout = 10.0
        connect_timeout = max(1.0, min(60.0, float(connect_timeout)))
        timeout = (connect_timeout, float(self.settings.timeout_s))
        api_style = (os.getenv("VLM_API_STYLE", "auto") or "auto").strip().lower()
        preferred_style = self._get_preferred_api_style()
        if api_style == "auto" and preferred_style in ("chat", "responses"):
            api_style = preferred_style

        chat_url = self.settings.base_url.rstrip("/") + "/chat/completions"
        responses_url = self.settings.base_url.rstrip("/") + "/responses"

        try:
            if api_style == "responses":
                text = self._chat_via_responses(
                    responses_url,
                    headers,
                    prompt,
                    system_prompt,
                    max_tokens,
                    image_url,
                    timeout,
                )
                self._set_preferred_api_style("responses")
                return text
            if api_style == "auto":
                try:
                    text = self._chat_via_completions(
                        chat_url,
                        headers,
                        prompt,
                        system_prompt,
                        temperature,
                        max_tokens,
                        image_url,
                        timeout,
                    )
                    self._set_preferred_api_style("chat")
                    return text
                except Exception as e:
                    status = getattr(getattr(e, "response", None), "status_code", None)
                    if status not in (400, 404, 405):
                        raise
                    text = self._chat_via_responses(
                        responses_url,
                        headers,
                        prompt,
                        system_prompt,
                        max_tokens,
                        image_url,
                        timeout,
                    )
                    self._set_preferred_api_style("responses")
                    return text

            try:
                text = self._chat_via_completions(
                    chat_url,
                    headers,
                    prompt,
                    system_prompt,
                    temperature,
                    max_tokens,
                    image_url,
                    timeout,
                )
                self._set_preferred_api_style("chat")
                return text
            except Exception as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                allow_chat_fallback = os.getenv("VLM_ALLOW_CHAT_FALLBACK", "1").strip() != "0"
                if not allow_chat_fallback or status not in (400, 404, 405):
                    raise
                text = self._chat_via_responses(
                    responses_url,
                    headers,
                    prompt,
                    system_prompt,
                    max_tokens,
                    image_url,
                    timeout,
                )
                self._set_preferred_api_style("responses")
                return text
        except Exception as e:
            return f"ERROR: {e}"
