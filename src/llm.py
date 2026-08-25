"""OpenAI-compatible LLM client with JSON validation."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from src.config import get_settings
from src.exceptions import LLMConfigError, LLMResponseError
from src.models import LLMDiagnosis

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are TraceIQ, an incident investigation assistant.
You may reason only from the current failure, retrieved historical evidence, and tool results.
Do not invent incident IDs or facts that are not in the evidence.
If evidence is weak or conflicting, set root_cause to "Insufficient evidence" and say what extra data is needed.
Never use a hidden ground-truth label. Historical incidents do not include a root_cause field.
Return JSON only with keys:
root_cause, confidence (0-1), reasoning, supporting_evidence (incident ids), alternative_causes, next_action.
"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < 0:
        raise LLMResponseError("LLM response did not contain JSON")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"Invalid LLM JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise LLMResponseError("LLM JSON was not an object")
    return payload


class LLMClient:
    def __init__(self) -> None:
        self.settings = get_settings()

    def _require_key(self) -> str:
        key = self.settings.openai_api_key.strip()
        if not key:
            raise LLMConfigError(
                "OPENAI_API_KEY is missing. Set it in .env or enable DEMO_MODE=true."
            )
        return key

    def complete(self, user_prompt: str) -> tuple[LLMDiagnosis, float]:
        start = time.perf_counter()
        api_key = self._require_key()
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMConfigError("openai package is not installed") from exc

        client = OpenAI(
            api_key=api_key,
            base_url=self.settings.openai_base_url,
            timeout=self.settings.llm_timeout_seconds,
        )
        try:
            response = client.chat.completions.create(
                model=self.settings.openai_model,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except Exception as exc:  # noqa: BLE001
            message = str(exc).lower()
            if "invalid" in message and "api" in message:
                raise LLMConfigError("OPENAI_API_KEY was rejected by the API.") from exc
            if "timeout" in message:
                raise LLMResponseError("The LLM request timed out.") from exc
            raise LLMResponseError(f"LLM request failed: {exc}") from exc

        content = response.choices[0].message.content or ""
        diagnosis = parse_llm_diagnosis(content)
        elapsed = (time.perf_counter() - start) * 1000
        return diagnosis, elapsed


def parse_llm_diagnosis(text: str) -> LLMDiagnosis:
    """Parse and validate an LLM payload. Safe for unit tests."""
    payload = _extract_json(text)
    try:
        return LLMDiagnosis.model_validate(payload)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM JSON failed schema validation: %s", exc)
        raise LLMResponseError(f"LLM JSON failed validation: {exc}") from exc
