import os
import shutil

import requests
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

NOTION_TOKEN = os.getenv("NOTION_TOKEN", "").strip()
PAGE_ID = os.getenv("PAGE_ID", "").strip() or os.getenv("NOTION_PAGE_ID", "").strip()


def extract_text_from_blocks(blocks):
    """Extract plain text from a Notion block list, including nested children."""
    text_parts = []
    for block in blocks:
        block_type = block.get("type")
        if not block_type:
            continue

        block_data = block.get(block_type, {})
        rich_text = block_data.get("rich_text", [])
        if rich_text:
            for item in rich_text:
                plain_text = item.get("plain_text", "")
                if plain_text:
                    text_parts.append(plain_text)

        children = block_data.get("children") or []
        if children:
            child_text = extract_text_from_blocks(children)
            if child_text:
                text_parts.append(child_text)

    return "\n".join(text_parts).strip()


def fetch_notion_page(page_id, token):
    """Fetch a regular Notion page's content via the API."""
    if not token:
        raise ValueError("NOTION_TOKEN is missing. Set it in your environment or .env file.")
    if not page_id:
        raise ValueError("PAGE_ID or NOTION_PAGE_ID is missing. Set it before running the script.")

    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": "2022-06-28",
    }

    url = f"https://api.notion.com/v1/blocks/{page_id}/children"
    response = requests.get(url, headers=headers, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"Notion API request failed: {response.status_code} {response.text}")

    payload = response.json()
    blocks = payload.get("results", [])
    text = extract_text_from_blocks(blocks)

    if not text:
        raise ValueError(
            "No text content was found in the Notion page. Check that the page exists, the integration has access, and the page contains visible text blocks."
        )

    return text


def build_vectorstore(page_id, token, persist_directory="./chroma_db"):
    print("Fetching page content from Notion...")
    content = fetch_notion_page(page_id, token)

    docs = [Document(page_content=content, metadata={"source": f"Notion:{page_id}"})]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=40,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No chunks were produced from the Notion page content.")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)

    Chroma.from_documents(chunks, embeddings, persist_directory=persist_directory)
    return len(chunks)


if __name__ == "__main__":
    chunk_count = build_vectorstore(PAGE_ID, NOTION_TOKEN)
    print(f"✅ Stored {chunk_count} chunks from the Notion page")