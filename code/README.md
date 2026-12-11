# Multi-Domain Support Triage Agent (`code/`)

A deterministic, terminal-based AI support triage agent for **HackerRank**, **Claude**, and **Visa** grounded strictly in the local `data/` markdown corpus and powered by **Google Gemini** structured JSON output.

## Architecture

```text
Ticket (issue, subject, company)
   │
   ▼
1. Deterministic Guardrails (guardrails.py)
   ├── Refuses harmful/destructive requests immediately (invalid)
   ├── Handles pure pleasantries cleanly (invalid)
   ├── Detects & strips prompt-injection directives (EN/FR/ES)
   └── Flags high-risk signals (outages, refunds/order IDs, unauthorized access, security/identity)
   │
   ▼
2. Multilingual Query Normalization (agent.py + llm.py)
   └── Translates non-English issues into clean English search keywords while keeping response language intact
   │
   ▼
3. Deterministic Hybrid Retrieval (corpus.py + retriever.py)
   ├── Parses YAML frontmatter (title, source_url, breadcrumbs) & heading-aware chunks
   ├── Scores with Okapi BM25 (title/breadcrumb-boosted) + TF-IDF (1,2)-gram cosine similarity
   └── Fuses rankings via Reciprocal Rank Fusion (RRF), scoped by company with cross-domain fallback
   │
   ▼
4. Grounded Structured Triage (llm.py + agent.py)
   └── Gemini REST API (`temperature=0.0`, `seed=42`, strict `responseSchema` JSON)
   │
   ▼
5. Post-LLM Verification (guardrails.py)
   ├── Validates `status` and `request_type` enums via Pydantic
   ├── Strips any URL not present in retrieved corpus chunks (zero hallucinated links)
   └── Prevents internal prompt/policy leakage on prompt-injection tickets
```

### Module Breakdown
- `main.py` — Terminal CLI entry point (batch CSV, sample benchmark `--eval`, offline `--check-retrieval`, and `--interactive` mode).
- `agent.py` — End-to-end triage orchestrator and grounding prompt builder.
- `corpus.py` — YAML frontmatter parser, `product_area` mapper, and heading-aware markdown chunker.
- `retriever.py` — Deterministic Okapi BM25 + TF-IDF n-gram hybrid retriever with RRF fusion.
- `guardrails.py` — Pre-LLM safety/prompt-injection/risk analysis and post-LLM URL & leak verification.
- `llm.py` — Deterministic Gemini REST API client (`httpx`, exponential backoff retries, strict JSON schema).
- `models.py` — Pydantic v2 models and allowed output enums (`replied`/`escalated`, `product_issue`/`feature_request`/`bug`/`invalid`).
- `tests/test_agent.py` — Offline pytest suite validating corpus loading, retrieval quality, guardrails, and end-to-end orchestration.

## Setup

1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r code/requirements.txt
   ```
2. Add your Gemini API key to the repository root `.env` file (or export it as an environment variable):
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   # Optional: defaults to gemini-3.5-flash-lite
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
   Never commit `.env` or hardcode API keys.

## Usage

Run from the repository root:

- **Generate predictions (`support_tickets/output.csv`):**
  ```bash
  python code/main.py
  ```
- **Evaluate on the labeled sample tickets:**
  ```bash
  python code/main.py --eval
  ```
- **Offline retrieval & guardrail check (no API key needed):**
  ```bash
  python code/main.py --check-retrieval
  python code/main.py --check-retrieval --input support_tickets/sample_support_tickets.csv
  ```
- **Interactive terminal triage:**
  ```bash
  python code/main.py --interactive
  ```
- **Run unit tests (offline):**
  ```bash
  pytest code/tests -v
  ```
