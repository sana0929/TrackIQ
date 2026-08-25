"""Explainable evidence ranking on top of hybrid retrieval."""

from __future__ import annotations

import time

from src.data_loader import searchable_text
from src.keyword_search import tokenize
from src.models import FailureInput, IncidentEvidence, RankedIncident, RetrievedIncident


RANK_WEIGHTS = {
    "semantic": 0.30,
    "keyword": 0.25,
    "service": 0.20,
    "error": 0.15,
    "symptom": 0.10,
}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _service_score(current: FailureInput, incident: IncidentEvidence) -> float:
    left = current.service.strip().lower()
    right = incident.service.strip().lower()
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return _jaccard(set(tokenize(left)), set(tokenize(right)))


def _error_score(current: FailureInput, incident: IncidentEvidence) -> float:
    return _jaccard(set(tokenize(current.error_message)), set(tokenize(incident.error_message)))


def _symptom_score(current: FailureInput, incident: IncidentEvidence) -> float:
    query = " ".join(
        [
            current.error_message,
            current.logs,
            current.service,
            current.traffic_level,
        ]
    )
    incident_text = searchable_text(incident)
    return _jaccard(set(tokenize(query)), set(tokenize(incident_text)))


def rank_evidence(
    current: FailureInput,
    retrieved: list[RetrievedIncident],
    evidence_map: dict[str, IncidentEvidence],
) -> tuple[list[RankedIncident], float]:
    start = time.perf_counter()
    ranked: list[RankedIncident] = []
    for item in retrieved:
        incident = evidence_map.get(item.incident_id)
        if incident is None:
            continue
        service = _service_score(current, incident)
        error = _error_score(current, incident)
        symptom = _symptom_score(current, incident)
        score = (
            RANK_WEIGHTS["semantic"] * item.semantic_score
            + RANK_WEIGHTS["keyword"] * item.keyword_score
            + RANK_WEIGHTS["service"] * service
            + RANK_WEIGHTS["error"] * error
            + RANK_WEIGHTS["symptom"] * symptom
        )
        reasons = []
        if item.semantic_score >= 0.5:
            reasons.append(f"semantic similarity {item.semantic_score:.2f}")
        if item.keyword_score >= 0.5:
            reasons.append(f"keyword overlap {item.keyword_score:.2f}")
        if service >= 0.5:
            reasons.append(f"same/similar service ({incident.service})")
        if error >= 0.4:
            reasons.append("overlapping error tokens")
        if symptom >= 0.2:
            reasons.append("overlapping symptoms/logs")
        if not reasons:
            reasons.append("weak but non-zero hybrid match")
        ranked.append(
            RankedIncident(
                incident_id=item.incident_id,
                rank_score=round(score, 4),
                semantic_score=item.semantic_score,
                keyword_score=item.keyword_score,
                service_score=round(service, 4),
                error_score=round(error, 4),
                symptom_score=round(symptom, 4),
                reasons=reasons,
            )
        )
    ranked.sort(key=lambda row: row.rank_score, reverse=True)
    elapsed = (time.perf_counter() - start) * 1000
    return ranked, elapsed
