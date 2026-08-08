import os
import shutil

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from notion_client import Client

load_dotenv()

NOTION_TOKEN = os.getenv("NOTION_TOKEN", "").strip()

_PAGE_IDS_RAW = os.getenv("PAGE_IDS", "").strip()
if not _PAGE_IDS_RAW:
    single = os.getenv("PAGE_ID", "").strip() or os.getenv("NOTION_PAGE_ID", "").strip()
    _PAGE_IDS_RAW = single

PAGE_IDS = [pid for pid in _PAGE_IDS_RAW.split() if pid]
DATABASE_IDS = [
    did for did in os.getenv("DATABASE_IDS", "").split() if did
]
if not DATABASE_IDS:
    single_db = os.getenv("DATABASE_ID", "").strip() or os.getenv("NOTION_DATABASE_ID", "").strip()
    if single_db:
        DATABASE_IDS = [single_db]


def extract_text_from_blocks(blocks, client):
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

        if block.get("has_children"):
            children = client.blocks.children.list(block_id=block["id"]).get("results", [])
            child_text = extract_text_from_blocks(children, client)
            if child_text:
                text_parts.append(child_text)

    return "\n".join(text_parts).strip()


def get_client():
    if not NOTION_TOKEN:
        raise ValueError("NOTION_TOKEN is missing. Set it in your environment or .env file.")
    return Client(auth=NOTION_TOKEN, notion_version="2022-06-28")


def fetch_notion_page(client, page_id):
    """Fetch a regular Notion page's content via the API."""
    if not page_id:
        raise ValueError("PAGE_ID or NOTION_PAGE_ID is missing. Set it before running the script.")

    blocks = client.blocks.children.list(block_id=page_id).get("results", [])
    text = extract_text_from_blocks(blocks, client)

    if not text:
        raise ValueError(
            "No text content was found in the Notion page. Check that the page exists, the integration has access, and the page contains visible text blocks."
        )

    return text


def query_database_page_ids(client, database_id):
    """Return all page IDs in a Notion database (handles data sources and pagination)."""
    db = client.databases.retrieve(database_id=database_id)
    data_sources = db.get("data_sources")

    page_ids = []
    if data_sources:
        for ds in data_sources:
            has_more = True
            start_cursor = None
            while has_more:
                params = {"data_source_id": ds["id"], "page_size": 100}
                if start_cursor:
                    params["start_cursor"] = start_cursor
                response = client.data_sources.query(**params)
                for row in response.get("results", []):
                    row_id = row.get("id")
                    if row_id:
                        page_ids.append(row_id)
                has_more = response.get("has_more", False)
                start_cursor = response.get("next_cursor")
    else:
        has_more = True
        start_cursor = None
        while has_more:
            body = {"page_size": 100}
            if start_cursor:
                body["start_cursor"] = start_cursor
            response = client.request(
                path=f"databases/{database_id}/query",
                method="POST",
                body=body,
            )
            for row in response.get("results", []):
                row_id = row.get("id")
                if row_id:
                    page_ids.append(row_id)
            has_more = response.get("has_more", False)
            start_cursor = response.get("next_cursor")
    return page_ids


def build_vectorstore(page_ids, database_ids, persist_directory="./chroma_db"):
    client = get_client()

    all_page_ids = list(page_ids)

    if database_ids:
        print(f"Resolving {len(database_ids)} database(s)...")
        for db_id in database_ids:
            db_pages = query_database_page_ids(client, db_id)
            print(f"  - {db_id}: {len(db_pages)} page(s)")
            all_page_ids.extend(db_pages)

    if not all_page_ids:
        raise ValueError(
            "No pages to ingest. Set PAGE_IDS or DATABASE_IDS in your .env file."
        )

    print(f"Fetching {len(all_page_ids)} page(s) from Notion...")
    docs = []
    for page_id in all_page_ids:
        try:
            content = fetch_notion_page(client, page_id)
            docs.append(Document(page_content=content, metadata={"source": f"Notion:{page_id}"}))
            print(f"  - fetched {page_id}")
        except (ValueError, RuntimeError) as e:
            print(f"  - skipped {page_id}: {e}")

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
    chunk_count = build_vectorstore(PAGE_IDS, DATABASE_IDS)
    print(
        f"✅ Stored {chunk_count} chunks from {len(PAGE_IDS)} page(s) "
        f"and {len(DATABASE_IDS)} database(s)"
    )
