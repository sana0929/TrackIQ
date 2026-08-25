"""Pydantic models for failures, retrieval, diagnosis, and evaluation."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class FailureInput(BaseModel):
    """Current failure as submitted by an engineer. No ground-truth cause."""

    error_message: str = ""
    service: str = ""
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    traffic_level: str = ""
    database_connections: float = 0.0
    recent_deployment: bool = False
    response_time: float = 0.0
    logs: str = ""

    def query_text(self) -> str:
        """Build the retrieval query from observable fields only."""
        parts = [
            self.error_message,
            self.service,
            self.logs,
            f"traffic {self.traffic_level}" if self.traffic_level else "",
            "recent deployment" if self.recent_deployment else "",
        ]
        return " ".join(part for part in parts if part).strip()

    def is_empty(self) -> bool:
        return not (self.error_message.strip() or self.logs.strip() or self.service.strip())


class IncidentRecord(BaseModel):
    """Historical incident. root_cause is ground truth and must be stripped for diagnosis."""

    id: str
    title: str
    service: str
    error_message: str
    description: str
    cpu_usage: float
    memory_usage: float
    traffic_level: str
    database_connections: float
    recent_deployment: bool
    response_time: float
    logs: str
    symptoms: list[str]
    root_cause: str
    resolution: str
    recommended_check: str


class IncidentEvidence(BaseModel):
    """Incident fields allowed in retrieval, ranking, tools, and the LLM."""

    id: str
    title: str
    service: str
    error_message: str
    description: str
    cpu_usage: float
    memory_usage: float
    traffic_level: str
    database_connections: float
    recent_deployment: bool
    response_time: float
    logs: str
    symptoms: list[str]
    resolution: str
    recommended_check: str


class RetrievedIncident(BaseModel):
    incident_id: str
    semantic_score: float
    keyword_score: float
    hybrid_score: float


class RankedIncident(BaseModel):
    incident_id: str
    rank_score: float
    semantic_score: float
    keyword_score: float
    service_score: float
    error_score: float
    symptom_score: float
    reasons: list[str]


class LatencyBreakdown(BaseModel):
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    ranking_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


class LLMDiagnosis(BaseModel):
    root_cause: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    supporting_evidence: list[str]
    alternative_causes: list[str]
    next_action: str

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, number))


class AnalysisResult(BaseModel):
    root_cause: str
    confidence: float
    reasoning: str
    supporting_evidence: list[str]
    alternative_causes: list[str]
    next_action: str
    retrieved_incidents: list[RetrievedIncident]
    ranked_incidents: list[RankedIncident]
    latency: LatencyBreakdown
    demo_mode: bool = False
    error: str | None = None


class AnalyzeRequest(FailureInput):
    persist: bool = True


class AnalyzeResponse(AnalysisResult):
    pass


class EvaluationCase(BaseModel):
    id: str
    error_message: str
    service: str
    cpu_usage: float
    memory_usage: float
    traffic_level: str
    database_connections: float
    recent_deployment: bool
    response_time: float
    logs: str
    expected_root_cause: str
    relevant_incident_ids: list[str] = Field(default_factory=list)

    def as_failure(self) -> FailureInput:
        return FailureInput(
            error_message=self.error_message,
            service=self.service,
            cpu_usage=self.cpu_usage,
            memory_usage=self.memory_usage,
            traffic_level=self.traffic_level,
            database_connections=self.database_connections,
            recent_deployment=self.recent_deployment,
            response_time=self.response_time,
            logs=self.logs,
        )


class CaseEvaluation(BaseModel):
    case_id: str
    expected_root_cause: str
    predicted_root_cause: str
    correct: bool
    retrieval_hit: bool
    evidence_supported: bool
    failure_category: str | None = None
    retrieved_ids: list[str]
    latency: LatencyBreakdown
