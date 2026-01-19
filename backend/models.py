"""
Pydantic models for the BC Articles Verifier API.
Defines request/response schemas for the /analyze_articles endpoint.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Request Models
# ─────────────────────────────────────────────────────────────────────────────

class AnalysisRequest(BaseModel):
    """
    Request payload for analyzing Articles of Incorporation.
    Sent by n8n workflow after downloading PDF from Google Drive.
    """
    application_id: str = Field(..., description="Unique application identifier (e.g., APP-001)")
    jurisdiction: str = Field(..., description="Province/region (e.g., British Columbia)")
    directors: List[str] = Field(default_factory=list, description="Director names from application sheet")
    owners: List[str] = Field(default_factory=list, description="Beneficial owners from application sheet")
    file_name: str = Field(..., description="Original PDF filename")
    file_base64: str = Field(..., description="Base64-encoded PDF bytes")


# ─────────────────────────────────────────────────────────────────────────────
# Response Models
# ─────────────────────────────────────────────────────────────────────────────

class ParsedIndividual(BaseModel):
    """An individual extracted from the document with their role."""
    name: str = Field(..., description="Full name of the individual")
    role: str = Field(..., description="Role (e.g., Director, Officer, Incorporator)")
    ownership_pct: Optional[float] = Field(None, description="Ownership percentage if applicable")


class MatchResult(BaseModel):
    """Result of comparing an application director against document."""
    application_name: str = Field(..., description="Name from the application")
    status: Literal["match", "missing_in_documents", "extra_in_documents"] = Field(
        ..., description="Match status"
    )
    document_name: Optional[str] = Field(None, description="Matched name from document (if found)")


class AnalysisResponse(BaseModel):
    """
    Response from the /analyze_articles endpoint.
    Contains classification, extracted data, comparison results, and summaries.
    """
    doc_type: str = Field(
        ..., 
        description="Document classification: BC_ARTICLES_OF_INCORPORATION, BC_CERTIFICATE_OF_INCORPORATION, BC_NOTICE_OF_ARTICLES, or OTHER"
    )
    sufficient_for_director_check: bool = Field(
        ..., 
        description="Whether this document type is sufficient to verify directors"
    )
    parsed_individuals: List[ParsedIndividual] = Field(
        default_factory=list, 
        description="Individuals extracted from the document"
    )
    matches: List[MatchResult] = Field(
        default_factory=list, 
        description="Comparison results for each application director"
    )
    missing_in_documents: List[str] = Field(
        default_factory=list, 
        description="Directors in application but NOT found in document"
    )
    extra_in_documents: List[str] = Field(
        default_factory=list, 
        description="Directors in document but NOT in application"
    )
    summary_internal: str = Field(..., description="Internal summary for Compliance team")
    client_message: str = Field(..., description="Client-facing message with next steps")


# ─────────────────────────────────────────────────────────────────────────────
# Internal Models (used by LangChain structured output)
# ─────────────────────────────────────────────────────────────────────────────

class DocumentClassification(BaseModel):
    """LLM output for document classification."""
    doc_type: Literal[
        "BC_ARTICLES_OF_INCORPORATION",
        "BC_CERTIFICATE_OF_INCORPORATION", 
        "BC_NOTICE_OF_ARTICLES",
        "OTHER"
    ] = Field(..., description="The type of BC corporate document")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0-1")
    reasoning: str = Field(..., description="Brief explanation for the classification")


class ExtractedIndividual(BaseModel):
    """LLM output for an extracted individual."""
    name: str = Field(..., description="Full name as it appears in the document")
    role: str = Field(..., description="Role/title (Director, Officer, Incorporator, Shareholder, etc.)")
    ownership_pct: Optional[float] = Field(None, description="Ownership percentage if mentioned")


class ExtractionResult(BaseModel):
    """LLM output for individual extraction."""
    individuals: List[ExtractedIndividual] = Field(
        default_factory=list, 
        description="All individuals found in the document"
    )


class SummaryOutput(BaseModel):
    """LLM output for summary generation."""
    summary_internal: str = Field(..., description="Concise internal summary for Compliance")
    client_message: str = Field(..., description="Polite, clear message for the client")
