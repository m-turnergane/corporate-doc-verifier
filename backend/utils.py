"""
Utility functions for the BC Articles Verifier.
Includes PDF text extraction and other helpers.
"""

import io

import pdfplumber
from langsmith import traceable


@traceable(name="extract_pdf_text")
def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extract all text content from a PDF.
    
    Args:
        pdf_bytes: Raw PDF bytes (already decoded from base64)
        
    Returns:
        Extracted text from all pages, concatenated with page separators
        
    Raises:
        ValueError: If the PDF cannot be parsed
    """
    try:
        pdf_stream = io.BytesIO(pdf_bytes)
        
        text_parts = []
        with pdfplumber.open(pdf_stream) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_parts.append(f"--- Page {i} ---\n{page_text}")
        
        if not text_parts:
            return "[No text content could be extracted from this PDF]"
            
        return "\n\n".join(text_parts)
        
    except Exception as e:
        raise ValueError(f"Failed to extract text from PDF: {e}")


def get_pdf_page_count(pdf_bytes: bytes) -> int | None:
    """
    Get the number of pages in a PDF.
    
    Args:
        pdf_bytes: Raw PDF bytes
        
    Returns:
        Number of pages, or None if the PDF cannot be parsed
    """
    try:
        pdf_stream = io.BytesIO(pdf_bytes)
        with pdfplumber.open(pdf_stream) as pdf:
            return len(pdf.pages)
    except Exception:
        return None


