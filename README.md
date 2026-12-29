# DocuCite-RAG — Private Arabic & English Document Q&A Assistant

A production-style, source-cited **Retrieval-Augmented Generation (RAG)** web application built with **Python & Streamlit** for clinics, small businesses, and internal teams that need verifiable Arabic & English answers strictly grounded in their own PDF, DOCX, and TXT documents—without hallucinating prices, dates, or policies.

---

## Key Features

1. **Multi-Format Bilingual Ingestion (Arabic & English)**
   - Upload up to **10 PDF, DOCX, or TXT files** via `src/ingestion.py`.
   - Preserves document filenames, exact page numbers, tables, and RTL/LTR text cleanly across overlapping semantic chunks.
   - Includes **1-click "Load sample docs (AR + EN)"** bundling two realistic multi-page `.docx` files (`sample_docs/AlNoor_Medical_Clinic_Policy_AR.docx` and `sample_docs/TechBridge_Employee_Handbook_EN.docx`) for instant testing.

2. **Zero-Cost Local Multilingual Retrieval (FAISS + SentenceTransformers)**
   - Uses local multilingual embeddings (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` or `intfloat/multilingual-e5-small`) with normalized cosine similarity over **FAISS (`IndexFlatIP`)**.
   - Runs 100% locally with **zero embedding API fees** (~31 ms average retrieval latency).

3. **Multi-Provider LLM Sidebar Switcher**
   - **Groq (Default — Fast & Free Tier):** via OpenAI-compatible SDK (`https://api.groq.com/openai/v1`) supporting `llama-3.3-70b-versatile`, `qwen/qwen3-32b`, and `openai/gpt-oss-120b`.
   - **OpenAI:** `gpt-4o-mini`, `gpt-4o`.
   - **Anthropic:** `claude-sonnet-4-20250514`, `claude-3-5-haiku-20241022`.
   - **Retrieval-Only Preview Mode:** Works immediately without an API key so clients can test document ingestion, multilingual FAISS search, and Layer-1 out-of-scope refusal before connecting an LLM.

4. **Privacy-First PII Masking (`src/privacy.py`)**
   - Regex scrubber automatically redacts email addresses (`[REDACTED_EMAIL]`) and international/regional phone numbers including Arabic-Indic digits (`[REDACTED_PHONE]`) before text is sent to any external LLM API.
   - Carefully preserves prices (`500 EGP`, `$1,500`), ISO dates (`2026-01-15`), and working hours (`09:00-17:00`).
   - Includes an interactive **Live PII Scrubber** tester inside the Streamlit app.

5. **Two-Layer Zero-Hallucination Guardrail (`src/vector_store.py` + `src/rag_engine.py`)**
   - **Layer 1 — Similarity Threshold Gate:** Queries whose top cosine similarity falls below the configurable threshold (default `0.35`) are refused cleanly in the user's language (AR/EN) **without calling the LLM API**.
   - **Layer 2 — Grounded System Prompt + Pydantic Validation:** Enforces strict JSON output validated by Pydantic (`LLMGroundedResponse`), refusing subtle same-entity questions that are not explicitly answered in the retrieved chunks.

6. **Visible Verifiable Citations**
   - Every grounded response renders expandable source cards displaying **file name**, **page number**, **cosine match score**, and **exact supporting excerpt**, alongside a collapsible guardrail trace.

7. **Automated 15-Question Evaluation Suite (`eval/`)**
   - Benchmarks **10 in-scope questions** (5 Arabic + 5 English) and **5 out-of-scope refusal traps** (3 Arabic + 2 English).
   - Executable both via CLI (`python eval/run_eval.py`) and interactively inside the **Evaluation suite** view in Streamlit, with 1-click JSON report export.

8. **Optional Telegram Bot Adapter (`telegram_bot/bot.py`)**
   - Lightweight `python-telegram-bot` interface reusing the exact same `DocuCiteRAGEngine` pipeline with `/start`, `/docs`, `/status`, and source-cited Q&A replies.

---

## Verified Benchmark Snapshot (Bundled AR + EN Sample Docs)

Offline Retrieval & Layer-1 Guardrail Audit (`python eval/run_eval.py --retrieval-only`, threshold `0.35`):

| Metric | Result | Notes |
| --- | --- | --- |
| **In-Scope Retrieval & Fact Coverage** | **10 / 10 (100.0%)** | 5/5 Arabic + 5/5 English exact file, page & fact hit |
| **Layer-1 Out-of-Scope Refusal** | **3 / 5 (60.0%)** | Unrelated AR/EN queries refused at 0 LLM cost; 2 same-entity clinic traps (`q11`, `q13`) caught by Layer-2 Pydantic LLM guardrail |
| **Average Retrieval Latency** | **~31 ms** | Local CPU FAISS + `paraphrase-multilingual-MiniLM-L12-v2` |
| **Automated Test Suite (`pytest`)** | **11 / 11 Passed** | Covers PII masking, PDF/DOCX/TXT ingestion, FAISS persistence, Layer 1 & 2 guardrails, and headless Streamlit `AppTest` |

---

## Project Structure

```text
DocuCite-RAG/
├── app.py                        # Streamlit web application (Chat Q&A, Eval Suite, KB & Privacy)
├── .streamlit/
│   └── config.toml               # Light/Dark dual-mode executive theme configuration
├── src/
│   ├── config.py                 # Provider configs, model lists, and runtime settings
│   ├── ingestion.py              # PDF, DOCX, TXT extraction + AR/EN page-aware chunking
│   ├── privacy.py                # Local regex PII scrubber (emails & phone numbers)
│   ├── vector_store.py           # Local multilingual SentenceTransformers + FAISS cosine index
│   ├── llm_client.py             # Unified Groq / OpenAI / Anthropic structured-JSON client
│   └── rag_engine.py             # Two-layer zero-hallucination engine + Pydantic schemas
├── eval/
│   ├── eval_dataset.json         # 15-question bilingual benchmark (10 in-scope + 5 OOS)
│   └── run_eval.py               # Reproducible CLI & UI evaluation harness
├── sample_docs/
│   ├── AlNoor_Medical_Clinic_Policy_AR.docx
│   └── TechBridge_Employee_Handbook_EN.docx
├── telegram_bot/
│   └── bot.py                    # Optional Telegram bot reusing src/rag_engine.py
├── tests/
│   ├── test_core.py              # Unit tests for privacy, ingestion, FAISS, guardrails
│   └── test_app.py               # Headless Streamlit AppTest UI smoke test
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start (Local)

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/mahmoud-mokh/DocuCite-RAG.git
cd DocuCite-RAG
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Keys (Optional — Free Groq Key Recommended)
```bash
copy .env.example .env   # or cp .env.example .env on macOS/Linux
```
Add your free `GROQ_API_KEY` (from [console.groq.com/keys](https://console.groq.com/keys)) to `.env`, or paste it directly into the Streamlit sidebar at runtime.

### 4. Run the Streamlit App
```bash
streamlit run app.py
```

### 5. Run the 15-Question Evaluation Suite & Unit Tests
```bash
# Offline retrieval & Layer-1 guardrail benchmark (zero API cost)
python eval/run_eval.py --retrieval-only

# Full end-to-end LLM + Two-Layer Guardrail benchmark (uses GROQ_API_KEY from .env)
python eval/run_eval.py --provider groq --save-json eval/results/groq_report.json

# Unit & Streamlit AppTest suite
pytest -v tests/
```

### 6. Run the Optional Telegram Bot
Set `TELEGRAM_BOT_TOKEN` and `GROQ_API_KEY` in `.env`, then run:
```bash
python telegram_bot/bot.py
```

---

## Author
**Mahmoud Mokhtar** — AI & Machine Learning Engineer  
GitHub: [mahmoud-mokh](https://github.com/mahmoud-mokh)
