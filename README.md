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
PAGE_ID=<the Notion page ID to ingest>
```

`NOTION_PAGE_ID` is accepted as an alias for `PAGE_ID`.

To get a `NOTION_TOKEN`, create an internal integration at https://www.notion.so/my-integrations and share the target page with that integration. The `PAGE_ID` is the 32-char hex segment from the page URL (e.g. `https://www.notion.so/My-Page-1a2b3c4d5e6f...` → `1a2b3c4d5e6f...`).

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

- `ingest.py` calls the Notion Blocks API to extract text (including nested children), chunks it with `RecursiveCharacterTextSplitter`, embeds with `sentence-transformers/all-mpnet-base-v2`, and persists to ChromaDB.
- `chat.py` retrieves the top 5 similar chunks for each question and prompts `llama3.2` to answer using only that context. If the answer isn't in the context, the model says it doesn't know.
