"""Application-level confidence. Do not blindly trust the LLM score."""

from __future__ import annotations

from src.config import get_settings
from src.models import RankedIncident


def retrieval_strength(ranked: list[RankedIncident]) -> float:
    if not ranked:
        return 0.0
    return max(0.0, min(1.0, ranked[0].rank_score))


def evidence_agreement(ranked: list[RankedIncident]) -> float:
    """High when the top incidents have similar rank scores (they agree)."""
    if not ranked:
        return 0.0
    if len(ranked) == 1:
        return ranked[0].rank_score
    top = ranked[0].rank_score
    second = ranked[1].rank_score
    if top <= 1e-9:
        return 0.0
    # Close top-2 scores with a strong leader => agreement; a lone spike with a huge drop is mixed.
    closeness = 1.0 - min(1.0, abs(top - second) / max(top, 1e-9))
    return max(0.0, min(1.0, 0.5 * top + 0.5 * closeness))


def final_confidence(
    retrieval: float,
    agreement: float,
    llm_confidence: float,
) -> float:
    settings = get_settings()
    value = (
        settings.retrieval_confidence_weight * retrieval
        + settings.agreement_confidence_weight * agreement
        + settings.llm_confidence_weight * llm_confidence
    )
    return max(0.0, min(1.0, value))


def score_from_ranked(ranked: list[RankedIncident], llm_confidence: float) -> dict[str, float]:
    retrieval = retrieval_strength(ranked)
    agreement = evidence_agreement(ranked)
    return {
        "retrieval_strength": retrieval,
        "evidence_agreement": agreement,
        "llm_confidence": max(0.0, min(1.0, llm_confidence)),
        "final_confidence": final_confidence(retrieval, agreement, llm_confidence),
    }
