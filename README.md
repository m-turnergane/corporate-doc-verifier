# Corporate Document Verifier

A FastAPI microservice that analyzes corporate incorporation documents using LangChain + Google Gemini, with LangSmith observability. Designed to automate document intake and verification in regulated financial environments.

> **Note:** This is a sanitized, public-shareable version. All proprietary identifiers and internal references have been removed. For implementation details specific to your organization, contact the repository owner.

## Overview

This service automates the verification of corporate documents (Articles of Incorporation, Certificates, Notices) by:

1. **Extracting text** from PDF documents
2. **Classifying** the document type using AI
3. **Extracting** individuals (directors, officers, shareholders)
4. **Comparing** against expected data from an application
5. **Generating** compliance summaries and client communications

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Workflow Automation (n8n)                       │
├─────────────────────────────────────────────────────────────────────────┤
│  1. Folder Trigger     - Watches incoming documents folder              │
│  2. File Download      - Downloads the PDF file                         │
│  3. Data Lookup        - Retrieves application data from spreadsheet    │
│  4. Transform          - Merges data + converts PDF to base64           │
│  5. HTTP Request       - POSTs to /analyze_document                     │
│  6. Write Results      - Stores analysis results                        │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼ (via tunnel for cloud workflows)
┌─────────────────────────────────────────────────────────────────────────┐
│                         FastAPI Backend Service                         │
├─────────────────────────────────────────────────────────────────────────┤
│  1. Decode base64 PDF                                                   │
│  2. Extract text with pdfplumber                                        │
│  3. Classify document type (Gemini AI)                                  │
│  4. Extract individuals/directors (Gemini AI)                           │
│  5. Compare against application data                                    │
│  6. Generate summaries (Gemini AI)                                      │
│  7. Return structured JSON response                                     │
└─────────────────────────────────────────────────────────────────────────┘
```

## Features

- **Document Classification**: Automatically identifies document types
- **Entity Extraction**: Extracts names, roles, and ownership percentages
- **Fuzzy Matching**: Compares names with tolerance for variations
- **Compliance Summaries**: Generates internal and client-facing messages
- **Observability**: Full LangSmith tracing for debugging and monitoring
- **Workflow Integration**: Designed for n8n but adaptable to other platforms

## Quick Start

### Prerequisites

- Python 3.10+
- Google Gemini API key ([Get one here](https://aistudio.google.com/))
- Optional: LangSmith account for observability

### Installation

```bash
# Clone the repository
git clone https://github.com/m-turnergane/corporate-doc-verifier.git
cd corporate-doc-verifier

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

### Running the Service

```bash
# From the project root
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### Testing

```bash
# Health check
curl http://localhost:8000/health

# Test with sample payload
curl -X POST http://localhost:8000/analyze_document \
  -H "Content-Type: application/json" \
  -d @sample_payload.json
```

## API Reference

### `GET /health`

Returns service health status.

### `POST /analyze_document`

Analyzes a corporate document.

> **Note:** The internal endpoint is `/analyze_articles` but can be aliased to `/analyze_document` for generic usage.

**Request:**

```json
{
  "application_id": "APP-001",
  "jurisdiction": "Sample Province",
  "directors": ["John Smith", "Jane Doe"],
  "owners": ["John Smith"],
  "file_name": "APP-001_Articles.pdf",
  "file_base64": "<base64-encoded-pdf>"
}
```

**Response:**

```json
{
  "doc_type": "ARTICLES_OF_INCORPORATION",
  "sufficient_for_director_check": true,
  "parsed_individuals": [
    { "name": "John Smith", "role": "Director", "ownership_pct": null }
  ],
  "matches": [
    {
      "application_name": "John Smith",
      "status": "match",
      "document_name": "John Smith"
    }
  ],
  "missing_in_documents": [],
  "extra_in_documents": [],
  "summary_internal": "Document verified successfully.",
  "client_message": "Thank you for your submission..."
}
```

## Document Types

| Type                           | Description                                 |
| ------------------------------ | ------------------------------------------- |
| `ARTICLES_OF_INCORPORATION`    | Primary incorporation document              |
| `CERTIFICATE_OF_INCORPORATION` | Official certificate (usually no directors) |
| `NOTICE_OF_ARTICLES`           | Notice document with current directors      |
| `OTHER`                        | Unrecognized document type                  |

## Project Structure

```
corporate-doc-verifier/
├── backend/
│   ├── __init__.py      # Package init
│   ├── app.py           # FastAPI routes
│   ├── models.py        # Pydantic schemas
│   ├── chains.py        # LangChain/Gemini logic
│   ├── utils.py         # PDF extraction
│   └── requirements.txt # Dependencies
├── sample_payload.json  # Demo request payload
├── test_request.http    # VS Code REST Client tests
├── .env.example         # Environment template
├── .gitignore
└── README.md            # This file
```

## Configuration

### Environment Variables

| Variable            | Required | Description                          |
| ------------------- | -------- | ------------------------------------ |
| `GOOGLE_API_KEY`    | Yes      | Gemini API key from Google AI Studio |
| `LANGSMITH_TRACING` | No       | Set to `true` to enable tracing      |
| `LANGSMITH_API_KEY` | No       | LangSmith API key                    |
| `LANGSMITH_PROJECT` | No       | Project name for traces              |

### Gemini Model

The service uses `gemini-2.5-flash` by default. To change, edit `backend/chains.py`:

```python
model="gemini-2.5-flash",  # Change model here
```

## Workflow Integration

This service is designed to receive requests from workflow automation platforms like n8n. The workflow should:

1. **Trigger** on new file uploads
2. **Download** the PDF file
3. **Lookup** application data
4. **Transform** data (merge + base64 encode)
5. **Call** this service
6. **Store** the results

See the internal documentation for detailed workflow configuration.

## Security & Privacy

- **No credentials stored**: All API keys are loaded from environment variables
- **No PII in code**: All sample data uses synthetic names
- **Sanitized for public sharing**: Proprietary identifiers removed
- **Demo mode**: Use `sample_payload.json` for testing without real data

## Limitations

- PDFs must be text-based (not scanned images)
- Designed for British Columbia corporate documents (adaptable to other jurisdictions)
- Free tier Gemini has rate limits (~15 requests/minute)

## License

This repository is provided for **educational and reference purposes only**.

**You MAY:**

- View and study this code
- Learn from the patterns and techniques
- Reference it in your own original implementations

**You MAY NOT:**

- Copy or use this code in production
- Distribute copies of this code
- Create derivative works without permission

All rights reserved. For licensing inquiries or permissions, please [open an issue](../../issues) or contact the repository owner.

## Acknowledgments

Built with:

- [FastAPI](https://fastapi.tiangolo.com/)
- [LangChain](https://langchain.com/)
- [Google Gemini](https://ai.google.dev/)
- [LangSmith](https://smith.langchain.com/)
- [pdfplumber](https://github.com/jsvine/pdfplumber)

---

_For implementation details specific to regulated environments or enterprise deployments, contact the repository owner._
