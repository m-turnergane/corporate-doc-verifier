"""
LangChain chains and LLM logic for BC Articles analysis.
Uses Gemini (ChatGoogleGenerativeAI) with structured output.
All key functions are decorated with @traceable for LangSmith observability.
"""

import os
from difflib import SequenceMatcher
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable

from backend.models import (
    DocumentClassification,
    ExtractionResult,
    ExtractedIndividual,
    SummaryOutput,
    ParsedIndividual,
    MatchResult,
    AnalysisRequest,
    AnalysisResponse,
)
from backend.utils import extract_text_from_pdf

# Load environment variables at module import time
load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────
# LLM Initialization
# ─────────────────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """
    Get a configured Gemini LLM instance.
    
    Args:
        temperature: Sampling temperature (0.0 for deterministic output)
        
    Returns:
        Configured ChatGoogleGenerativeAI instance
    """
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=temperature,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """You are an expert at analyzing British Columbia corporate documents.

Analyze the following document text and classify it into one of these categories:

1. BC_ARTICLES_OF_INCORPORATION - The Articles of Incorporation filed with BC Registry
   - Contains the company's articles, share structure, restrictions
   - Usually includes directors and their addresses
   
2. BC_CERTIFICATE_OF_INCORPORATION - The certificate issued by BC Registry
   - Short document confirming incorporation
   - Contains incorporation number and date
   - Usually does NOT list directors
   
3. BC_NOTICE_OF_ARTICLES - Notice of Articles filed with BC Registry
   - Contains current director information
   - Lists registered office address
   - Shows share structure summary
   
4. OTHER - Any other document type (not one of the above)

DOCUMENT TEXT:
{document_text}

Classify this document and explain your reasoning."""


EXTRACTION_PROMPT = """You are an expert at extracting structured information from British Columbia corporate documents.

Extract ALL individuals mentioned in this document along with their roles.
Look for:
- Directors (current and former)
- Officers (CEO, CFO, Secretary, etc.)
- Incorporators
- Shareholders (with ownership percentages if mentioned)
- Registered agents

For each person, extract:
- Their full name exactly as it appears
- Their role/title
- Ownership percentage (if mentioned, otherwise null)

DOCUMENT TEXT:
{document_text}

Extract all individuals with their roles."""


SUMMARY_PROMPT = """You are a compliance analyst at a regulated financial services company.

Generate two summaries for this document analysis:

1. INTERNAL SUMMARY (for Compliance team):
   - Be concise and technical
   - Highlight any issues or discrepancies
   - Note the document type and what was found

2. CLIENT MESSAGE:
   - Be polite and professional
   - Explain what document was received
   - If there are missing directors or issues, explain what additional documents are needed
   - Provide clear next steps

CONTEXT:
- Application ID: {application_id}
- Document Type: {doc_type}
- Expected Directors: {expected_directors}
- Directors Found in Document: {found_directors}
- Missing Directors: {missing_directors}
- Extra Directors in Document: {extra_directors}
- Document is Sufficient: {is_sufficient}

Generate both summaries."""


# ─────────────────────────────────────────────────────────────────────────────
# Chain Functions
# ─────────────────────────────────────────────────────────────────────────────

@traceable(name="classify_document")
def classify_document(document_text: str) -> DocumentClassification:
    """
    Classify a BC corporate document into predefined categories.
    
    Args:
        document_text: Extracted text from the PDF
        
    Returns:
        DocumentClassification with doc_type, confidence, and reasoning
    """
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(DocumentClassification)
    
    prompt = CLASSIFICATION_PROMPT.format(document_text=document_text[:8000])
    result = structured_llm.invoke(prompt)
    
    return result


@traceable(name="extract_individuals")
def extract_individuals(document_text: str) -> List[ExtractedIndividual]:
    """
    Extract all individuals and their roles from a document.
    
    Args:
        document_text: Extracted text from the PDF
        
    Returns:
        List of ExtractedIndividual objects
    """
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(ExtractionResult)
    
    prompt = EXTRACTION_PROMPT.format(document_text=document_text[:8000])
    result = structured_llm.invoke(prompt)
    
    return result.individuals


@traceable(name="generate_summaries")
def generate_summaries(
    application_id: str,
    doc_type: str,
    expected_directors: List[str],
    found_directors: List[str],
    missing_directors: List[str],
    extra_directors: List[str],
    is_sufficient: bool,
) -> SummaryOutput:
    """
    Generate internal and client-facing summaries.
    
    Args:
        application_id: The application identifier
        doc_type: Classified document type
        expected_directors: Directors from the application
        found_directors: Directors found in the document
        missing_directors: Directors not found in document
        extra_directors: Directors in document but not in application
        is_sufficient: Whether the document is sufficient for verification
        
    Returns:
        SummaryOutput with summary_internal and client_message
    """
    llm = get_llm(temperature=0.3)  # Slightly higher for more natural text
    structured_llm = llm.with_structured_output(SummaryOutput)
    
    prompt = SUMMARY_PROMPT.format(
        application_id=application_id,
        doc_type=doc_type,
        expected_directors=", ".join(expected_directors) or "None provided",
        found_directors=", ".join(found_directors) or "None found",
        missing_directors=", ".join(missing_directors) or "None",
        extra_directors=", ".join(extra_directors) or "None",
        is_sufficient="Yes" if is_sufficient else "No",
    )
    
    result = structured_llm.invoke(prompt)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Director Comparison Logic (using difflib.SequenceMatcher)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_name(name: str) -> str:
    """Normalize a name for comparison (lowercase, stripped, single spaces)."""
    return " ".join(name.lower().strip().split())


def fuzzy_match(name1: str, name2: str, threshold: float = 0.85) -> bool:
    """
    Check if two names match using fuzzy string comparison.
    
    Uses difflib.SequenceMatcher to compare normalized names.
    
    Args:
        name1: First name to compare
        name2: Second name to compare
        threshold: Minimum similarity ratio (0.0 to 1.0) to consider a match
        
    Returns:
        True if names are similar enough, False otherwise
    """
    norm1 = normalize_name(name1)
    norm2 = normalize_name(name2)
    
    # Exact match after normalization
    if norm1 == norm2:
        return True
    
    # Fuzzy match using SequenceMatcher
    ratio = SequenceMatcher(None, norm1, norm2).ratio()
    return ratio >= threshold


@traceable(name="compare_directors")
def compare_directors(
    application_directors: List[str],
    document_individuals: List[ExtractedIndividual],
) -> Tuple[List[MatchResult], List[str], List[str]]:
    """
    Compare directors from application against individuals found in document.
    
    Uses difflib.SequenceMatcher for fuzzy matching to handle:
    - Case variations ("JOHN SMITH" vs "John Smith")
    - Minor typos
    - Middle name variations ("John A. Smith" vs "John Smith")
    
    Args:
        application_directors: Director names from the application
        document_individuals: Individuals extracted from the document
        
    Returns:
        Tuple of (matches, missing_in_documents, extra_in_documents)
    """
    # Get directors from document (filter by role containing "director")
    doc_directors = [
        ind for ind in document_individuals 
        if "director" in ind.role.lower()
    ]
    
    matches: List[MatchResult] = []
    matched_doc_indices: set[int] = set()
    
    # Check each application director
    for app_name in application_directors:
        found = False
        for i, doc_dir in enumerate(doc_directors):
            if i in matched_doc_indices:
                continue  # Already matched
            
            if fuzzy_match(app_name, doc_dir.name):
                matches.append(MatchResult(
                    application_name=app_name,
                    status="match",
                    document_name=doc_dir.name,
                ))
                matched_doc_indices.add(i)
                found = True
                break
        
        if not found:
            matches.append(MatchResult(
                application_name=app_name,
                status="missing_in_documents",
                document_name=None,
            ))
    
    # Find extra directors in document (not matched to any application director)
    missing_in_documents = [m.application_name for m in matches if m.status == "missing_in_documents"]
    extra_in_documents = [
        doc_directors[i].name 
        for i in range(len(doc_directors)) 
        if i not in matched_doc_indices
    ]
    
    # Add extra directors to matches list
    for extra_name in extra_in_documents:
        matches.append(MatchResult(
            application_name=extra_name,
            status="extra_in_documents",
            document_name=extra_name,
        ))
    
    return matches, missing_in_documents, extra_in_documents


def determine_sufficiency(doc_type: str, missing_directors: List[str]) -> bool:
    """
    Determine if document is sufficient for director verification.
    
    Args:
        doc_type: The classified document type
        missing_directors: List of directors not found in document
        
    Returns:
        True if document is sufficient, False otherwise
    """
    # Document types that can contain director information
    sufficient_doc_types = {
        "BC_ARTICLES_OF_INCORPORATION",
        "BC_NOTICE_OF_ARTICLES",
    }
    
    # Sufficient only if:
    # 1. Document type can contain directors AND
    # 2. No directors are missing
    if doc_type in sufficient_doc_types and len(missing_directors) == 0:
        return True
    
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────────────────

@traceable(name="analyze_articles_pipeline", run_type="chain")
def analyze_articles_pipeline(request: AnalysisRequest, pdf_bytes: bytes) -> AnalysisResponse:
    """
    Main pipeline to analyze a BC corporate document.
    
    Orchestrates text extraction, classification, individual extraction,
    director comparison, and summary generation.
    
    Args:
        request: The analysis request with application data
        pdf_bytes: Raw PDF bytes (already decoded from base64)
        
    Returns:
        AnalysisResponse with all analysis results
    """
    # Step 1: Extract text from PDF
    document_text = extract_text_from_pdf(pdf_bytes)
    
    # Step 2: Classify the document
    classification = classify_document(document_text)
    doc_type = classification.doc_type
    
    # Step 3: Extract individuals from document
    extracted_individuals = extract_individuals(document_text)
    
    # Step 4: Compare directors
    matches, missing_in_documents, extra_in_documents = compare_directors(
        application_directors=request.directors,
        document_individuals=extracted_individuals,
    )
    
    # Step 5: Determine sufficiency
    found_directors = [
        ind.name for ind in extracted_individuals 
        if "director" in ind.role.lower()
    ]
    sufficient = determine_sufficiency(doc_type, missing_in_documents)
    
    # Step 6: Generate summaries
    summaries = generate_summaries(
        application_id=request.application_id,
        doc_type=doc_type,
        expected_directors=request.directors,
        found_directors=found_directors,
        missing_directors=missing_in_documents,
        extra_directors=extra_in_documents,
        is_sufficient=sufficient,
    )
    
    # Step 7: Convert extracted individuals to response format
    parsed_individuals = [
        ParsedIndividual(
            name=ind.name,
            role=ind.role,
            ownership_pct=ind.ownership_pct,
        )
        for ind in extracted_individuals
    ]
    
    return AnalysisResponse(
        doc_type=doc_type,
        sufficient_for_director_check=sufficient,
        parsed_individuals=parsed_individuals,
        matches=matches,
        missing_in_documents=missing_in_documents,
        extra_in_documents=extra_in_documents,
        summary_internal=summaries.summary_internal,
        client_message=summaries.client_message,
    )
