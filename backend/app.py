"""
FastAPI application for BC Articles Verifier.
Exposes POST /analyze_articles endpoint for analyzing Articles of Incorporation.
"""

import base64
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.models import AnalysisRequest, AnalysisResponse
from backend.chains import analyze_articles_pipeline


# ─────────────────────────────────────────────────────────────────────────────
# Application Lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Validates environment on startup.
    """
    # Load .env (also loaded in chains.py, but ensure it's loaded here too)
    load_dotenv()
    
    # Validate required environment variables (never log the actual keys!)
    required_vars = ["GOOGLE_API_KEY"]
    missing = [v for v in required_vars if not os.getenv(v)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")
    
    # Log startup info
    print("✓ Environment variables loaded")
    if os.getenv("LANGSMITH_TRACING") == "true":
        project = os.getenv("LANGSMITH_PROJECT", "default")
        print(f"✓ LangSmith tracing enabled for project: {project}")
    
    print("✓ BC Articles Verifier API started")
    
    yield
    
    print("✓ BC Articles Verifier API shutting down")


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="BC Articles Verifier API",
    description="Analyzes BC Articles of Incorporation using LangChain + Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware (adjust origins for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Health Check
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


# ─────────────────────────────────────────────────────────────────────────────
# Main Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/analyze_articles", response_model=AnalysisResponse)
async def analyze_articles(request: AnalysisRequest) -> AnalysisResponse:
    """
    Analyze an Articles of Incorporation PDF.
    
    This endpoint:
    1. Decodes the base64 PDF to raw bytes
    2. Extracts text from the PDF
    3. Classifies the document type using Gemini
    4. Extracts individuals (directors, officers, etc.)
    5. Compares extracted directors against application data
    6. Generates internal and client-facing summaries
    
    Args:
        request: AnalysisRequest with PDF and application data
        
    Returns:
        AnalysisResponse with classification, extraction, and summaries
        
    Raises:
        HTTPException 400: If base64 decoding fails
        HTTPException 500: If analysis fails
    """
    # Step 1: Decode base64 to bytes
    try:
        pdf_bytes = base64.b64decode(request.file_base64)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid base64 encoding for file '{request.file_name}': {str(e)}"
        )
    
    # Step 2: Run the analysis pipeline
    try:
        result = analyze_articles_pipeline(request, pdf_bytes)
        return result
    except ValueError as e:
        # PDF parsing errors
        raise HTTPException(
            status_code=400,
            detail=f"Failed to process PDF '{request.file_name}': {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed for application {request.application_id}: {str(e)}"
        )


# Generic alias for public-facing documentation
@app.post("/analyze_document", response_model=AnalysisResponse, include_in_schema=False)
async def analyze_document_alias(request: AnalysisRequest) -> AnalysisResponse:
    """
    Alias for /analyze_articles endpoint.
    Provided for generic usage as documented in public README.
    """
    return await analyze_articles(request)


# ─────────────────────────────────────────────────────────────────────────────
# Development Server
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
