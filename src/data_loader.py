"""Load historical incidents and evaluation cases. Strip ground truth for diagnosis."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import DATA_DIR
from src.models import EvaluationCase, IncidentEvidence, IncidentRecord


def _read_json(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return payload


def load_incidents(path: Path | None = None) -> list[IncidentRecord]:
    """Load the full historical set, including ground-truth root causes."""
    data_path = path or (DATA_DIR / "incidents.json")
    return [IncidentRecord.model_validate(item) for item in _read_json(data_path)]


def to_evidence(incident: IncidentRecord) -> IncidentEvidence:
    """Return investigation fields without the ground-truth root_cause label."""
    payload = incident.model_dump(exclude={"root_cause"})
    return IncidentEvidence.model_validate(payload)


def load_evidence(path: Path | None = None) -> list[IncidentEvidence]:
    """Historical knowledge available to retrieval, tools, and the LLM."""
    return [to_evidence(incident) for incident in load_incidents(path)]


def load_evaluation_cases(path: Path | None = None) -> list[EvaluationCase]:
    data_path = path or (DATA_DIR / "evaluation_cases.json")
    return [EvaluationCase.model_validate(item) for item in _read_json(data_path)]


def evidence_by_id(evidence: list[IncidentEvidence]) -> dict[str, IncidentEvidence]:
    return {item.id: item for item in evidence}


def searchable_text(item: IncidentRecord | IncidentEvidence | dict) -> str:
    """Concatenate the fields used for embeddings and BM25."""
    if not isinstance(item, dict):
        item = item.model_dump()
    symptoms = item.get("symptoms") or []
    if isinstance(symptoms, list):
        symptom_text = " ".join(str(value) for value in symptoms)
    else:
        symptom_text = str(symptoms)
    parts = [
        item.get("title", ""),
        item.get("service", ""),
        item.get("error_message", ""),
        item.get("description", ""),
        symptom_text,
        item.get("logs", ""),
    ]
    return " ".join(str(part) for part in parts if part).strip()
