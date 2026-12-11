"""Data models and enums for the multi-domain support triage agent."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class TicketStatus(str, Enum):
    REPLIED = "replied"
    ESCALATED = "escalated"


class RequestType(str, Enum):
    PRODUCT_ISSUE = "product_issue"
    FEATURE_REQUEST = "feature_request"
    BUG = "bug"
    INVALID = "invalid"


VALID_COMPANIES = {"HackerRank", "Claude", "Visa", "None"}


class Ticket(BaseModel):
    """Normalized input ticket from CSV or CLI."""

    issue: str
    subject: str = ""
    company: str = "None"

    @field_validator("issue", "subject", mode="before")
    @classmethod
    def _clean_text(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("company", mode="before")
    @classmethod
    def _normalize_company(cls, value: object) -> str:
        if value is None:
            return "None"
        raw = str(value).strip()
        if not raw or raw.lower() == "none":
            return "None"
        lookup = {
            "hackerrank": "HackerRank",
            "claude": "Claude",
            "anthropic": "Claude",
            "visa": "Visa",
        }
        return lookup.get(raw.lower(), raw)


class DocumentChunk(BaseModel):
    """A single heading-aware chunk from the local support corpus."""

    chunk_id: str
    doc_id: str
    company: str
    product_area: str
    title: str
    section: str = ""
    source_url: str = ""
    breadcrumbs: List[str] = Field(default_factory=list)
    rel_path: str
    text: str


class RetrievedChunk(BaseModel):
    """A retrieved corpus chunk with lexical and fused ranking scores."""

    chunk: DocumentChunk
    rrf_score: float
    bm25_score: float
    tfidf_score: float


class GuardrailReport(BaseModel):
    """Output of deterministic safety, prompt-injection, and risk pre-checks."""

    is_prompt_injection: bool = False
    is_harmful_request: bool = False
    is_pleasantry: bool = False
    is_non_english: bool = False
    sanitized_issue: str = ""
    risk_flags: List[str] = Field(default_factory=list)
    short_circuit_decision: Optional["TriageDecision"] = None


class TriageDecision(BaseModel):
    """Validated final triage output matching support_tickets/output.csv."""

    status: TicketStatus
    product_area: str = ""
    response: str
    justification: str
    request_type: RequestType
    cited_urls: List[str] = Field(default_factory=list)

    @field_validator("product_area", mode="before")
    @classmethod
    def _normalize_area(cls, value: object) -> str:
        if value is None:
            return ""
        area = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        return area

    @field_validator("response", "justification", mode="before")
    @classmethod
    def _strip_required(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()


GuardrailReport.model_rebuild()
