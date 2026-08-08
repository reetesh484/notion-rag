# Notion Chatbot

A local RAG chatbot that answers questions about the contents of a Notion page. It fetches a page via the Notion API, embeds it with a sentence-transformers model, stores it in ChromaDB, and serves a Streamlit chat UI backed by a local LLM through Ollama.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally
- The `llama3.2` model pulled (`ollama pull llama3.2`)
- A Notion integration with access to the page you want to chat with

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment variables

Create a `.env` file in the project root:

```
NOTION_TOKEN=<your Notion integration secret>
PAGE_IDS=<space-separated list of Notion page IDs>
DATABASE_IDS=<space-separated list of Notion database IDs>
```

For a single page or database, you can still use `PAGE_ID` / `NOTION_PAGE_ID` and `DATABASE_ID` / `NOTION_DATABASE_ID`. Any combination of `PAGE_IDS` and `DATABASE_IDS` is supported — all pages from all sources are ingested together.

To get a `NOTION_TOKEN`, create an internal integration at https://www.notion.so/my-integrations and share each target page and database with that integration. Each ID is the 32-char hex segment from the page/database URL (e.g. `https://www.notion.so/My-Page-1a2b3c4d5e6f...` → `1a2b3c4d5e6f...`).

## Usage

1. Ingest the Notion page into the local vector store:
   ```bash
   python ingest.py
   ```
   This writes embeddings to `./chroma_db`.

2. Launch the chat UI:
   ```bash
   streamlit run chat.py
   ```
   Open the URL Streamlit prints (default http://localhost:8501) and start asking questions.

## How it works

- `ingest.py` resolves any `DATABASE_IDS` to their member pages via the Notion query API, then calls the Blocks API for each page (plus any direct `PAGE_IDS`) to extract text (including nested children). It chunks the text with `RecursiveCharacterTextSplitter`, embeds with `sentence-transformers/all-mpnet-base-v2`, and persists to ChromaDB. Each chunk's `source` metadata records which page it came from.
- `chat.py` retrieves chunks using MMR (`k=8`, `fetch_k=25`, `λ=0.5`) for cross-page diversity, then prompts `llama3.2` to answer using only that context. If the answer isn't in the context, the model says it doesn't know.
