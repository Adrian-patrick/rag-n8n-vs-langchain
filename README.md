# RAG: n8n vs LangChain

## What it is

This repository contains two Retrieval-Augmented Generation (RAG) implementations that answer questions about PyTorch documentation:

- An n8n workflow in `n8n/n8n-RAG.json`.
- A Python pipeline in `langchain/` using LangChain, Chroma, and Ollama or OpenAI.

Both implementations embed a question, retrieve matching document chunks, and pass the retrieved context to an LLM to generate an answer.

## Comparison

| Aspect | n8n workflow | LangChain pipeline |
| --- | --- | --- |
| Vector store | Supabase (`documents` table and `match_documents` RPC) | Chroma, persisted locally in `VECTOR_DIR` (`data/chroma`) |
| Embeddings | `nomic-embed-text` via Ollama `/api/embeddings` | `nomic-embed-text` by default via `OllamaEmbeddings` |
| LLM | `llama3` via Ollama `/api/generate` | `llama3.2` by default via `ChatOllama` |
| Chunking | 1000 characters, 200 overlap (JavaScript code node) | 1200 characters, 200 overlap (`RecursiveCharacterTextSplitter`, configurable) |
| Data source | The connected ingestion path fetches `https://pytorch.org/tutorials/beginner/basics/intro.html`, extracts `article.bd-article`, chunks, embeds, and inserts into Supabase. The workflow also contains unconnected nodes that fetch `https://pytorch.org/sitemap.xml` and extract `loc` entries. | Reads `SITEMAP_URL`, keeps URLs starting with `URL_PREFIXES`, caps at `MAX_URLS` (default 60), downloads pages, strips `script`, `style`, and `noscript`, chunks, embeds, and stores in Chroma. Default sitemap: `https://docs.pytorch.org/docs/stable/sitemap.xml`; default prefix: `https://docs.pytorch.org/docs/stable`. |
| Retrieval | Calls Supabase RPC `match_documents` with `match_count` 5 | Chroma retriever with `TOP_K` (default 5) |
| OpenAI option | Not present | Yes, for embeddings and LLM via `EMBEDDING_PROVIDER=openai` and `LLM_PROVIDER=openai` |

## Status

The LangChain side has a small evaluation script. It runs `evaluation/qa_pairs.json`, which contains three questions, and measures keyword recall and latency. It writes a report to `evaluation/results.json` with `avg_keyword_recall` and `avg_latency_s`.

No measured comparison between the two implementations has been published yet. The settings differ (vector store, LLM, chunk size, and data source), so they must be aligned before a fair comparison can be made.

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create the env file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

4. Install the Ollama models used by default:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

5. Keep `OPENAI_API_KEY` as a placeholder unless you select OpenAI providers.

Configuration is read from `.env`:

- `SITEMAP_URL` and `URL_PREFIXES`: sitemap source and URL filter.
- `MAX_URLS`: maximum number of sitemap URLs to ingest.
- `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`: chunking and retrieval settings.
- `EMBEDDING_PROVIDER`, `LLM_PROVIDER`: `ollama` or `openai`.
- `VECTOR_DIR`, `COLLECTION_NAME`: local Chroma location and collection name.

## Usage

Ingest documents into Chroma:

```bash
python langchain/ingest.py --reset
```

Ask a single question:

```bash
python langchain/query.py "What is torch.nn.Module?"
```

Run interactive mode:

```bash
python langchain/query.py
```

Run the evaluation:

```bash
python langchain/evaluate.py --input evaluation/qa_pairs.json --output evaluation/results.json
```

If no sitemap URLs match `URL_PREFIXES`, ingestion raises a `ValueError` naming `SITEMAP_URL` and `URL_PREFIXES`.

## n8n setup

1. Import `n8n/n8n-RAG.json` into n8n.
2. Replace the placeholders in the workflow:
   - `YOUR_SUPABASE_KEY` in the `apikey` and `authorization` headers of the `retrieval` and `send to db` nodes.
   - `YOUR_PROJECT.supabase.co` in the Supabase URLs of those nodes.
   - Confirm the Ollama base URL `http://localhost:11434` in the `embed query`, `embed`, and `generation` nodes.
3. Provide a Supabase `documents` table with `content` and `embedding` columns and a `match_documents` RPC that accepts `query_embedding` and `match_count`.
4. Start Ollama with `nomic-embed-text` and `llama3` available.

The chat trigger runs the query path: embed query, `retrieval`, `top k`, `generation`, and `Respond to Chat`. The manual trigger runs the ingestion path currently connected to it: fetch the fixed tutorial page, extract, chunk, embed, and send to Supabase.

## Tests

Install test dependencies:

```bash
pip install -r requirements-dev.txt
```

Run tests from the repository root:

```bash
pytest tests -q
```

The tests mock `requests.get` and cover sitemap URL filtering and `max_urls` capping, the shared host of the default sitemap and prefix, the `ValueError` when ingestion matches no URLs, and `keyword_recall`.

## Limitations

- The n8n ingestion path connected to the manual trigger fetches one fixed tutorial page. Its sitemap fetch and extraction nodes are not connected to any trigger.
- The n8n workflow still contains `pytorch.org` URLs; PyTorch documentation now lives on `docs.pytorch.org`.
- The implementations use different vector stores, LLMs, chunk sizes, and data sources, so current results are not directly comparable.
- The LangChain evaluation set has three questions. Keyword recall checks substring matches in the answer and does not judge semantic correctness.
- Failed page downloads during LangChain ingestion are skipped.
- The n8n workflow depends on a Supabase table and RPC function that are not included in this repository.
