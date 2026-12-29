# DocuCite-RAG — Private Arabic & English Document Q&A Assistant

A private, source-cited **Retrieval-Augmented Generation (RAG)** web application built with **Python & Streamlit** for small businesses, clinics, and teams that need fast, verifiable answers strictly from their own PDF, DOCX, and TXT documents—without inventing prices, policies, or details.

> **Status:** Active build — core architecture & evaluation pipeline in active development.

---

## Why This Project Exists
Generic AI chats guess when company information is missing. Real clients on freelance platforms consistently ask for four things:
1. **Strict Grounding & Source Citations** — Show the exact document name, page number, and excerpt behind every answer.
2. **Zero-Hallucination Refusal** — Explicitly refuse to guess when a question falls outside the uploaded documents.
3. **Privacy-First PII Masking** — Automatically mask emails and phone numbers before sending text to an LLM API.
4. **Measurable Quality** — Include an automated **15-question evaluation test suite** checking in-scope accuracy and out-of-scope refusal rate.

---

## Planned Architecture & Core Features
- **Multi-Format Ingestion (AR / EN):** Upload up to 10 PDF, DOCX, or TXT files with clean chunking and page metadata preservation.
- **Vector Retrieval (FAISS):** Fast semantic retrieval with configurable top-k chunks and similarity threshold gating.
- **Verifiable Citations UI (Streamlit):** Side-by-side answer + expandable source cards showing exact matching passages.
- **PII Scrubber:** Regex-based masking of sensitive emails and phone numbers prior to external API calls.
- **15-Question Evaluation Suite:** Reproducible script measuring grounded accuracy and out-of-scope refusal rate.
- **Modular Telegram Bot Adapter (Optional Add-on):** Connects the same RAG engine to a Telegram support bot via `python-telegram-bot`.

---

## Tech Stack
- **Language:** Python 3.10+
- **UI:** Streamlit
- **RAG & Vector Store:** FAISS, PyMuPDF / python-docx, Embeddings + LLM API (OpenAI / Gemini / LangChain)
- **Validation & Testing:** Pydantic + 15-Question Evaluation Harness
- **Optional Channel:** Telegram Bot API (`python-telegram-bot`)

---

## Author
**Mahmoud Mokhtar** — AI & Machine Learning Engineer  
GitHub: [mahmoud-mokh](https://github.com/mahmoud-mokh)