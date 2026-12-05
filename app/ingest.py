from __future__ import annotations
import os, glob, re, uuid, traceback
from collections import defaultdict
from typing import List, Tuple

from sqlalchemy import text
from langchain_classic.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredMarkdownLoader, PyMuPDFLoader, UnstructuredWordDocumentLoader,TextLoader

from .utils import get_vector_store, PG_ENGINE
from langchain_postgres.v2.indexes import HNSWIndex, DistanceStrategy

DATA_DIR = os.getenv("DATA_DIR", "data")
TABLE = "langchain_pg_embedding"

# Fixed namespace -> the same (file, position) always produces the same chunk id
_ID_NAMESPACE = uuid.UUID("6f1c2a8e-3b7d-4c55-9a0e-5d2f8b1e7c41")

# Some PDFs (e.g. Expense_Policy.pdf) use a font where PyMuPDF extracts the rupee sign "₹" as "I"
# -> "I1,500/day". An "I" glued directly to a digit (and not part of a word) is the rupee sign.
_RUPEE_AS_I = re.compile(r"(?<![A-Za-z])I(?=\d)")

def _fix_pdf_text(text: str) -> str:
    return _RUPEE_AS_I.sub("₹", text)


def _load_docs(base: str = DATA_DIR) -> List[Document]:
    docs: List[Document] = []

    # recurse through all files under base
    for path in glob.glob(os.path.join(base, "**", "*"), recursive=True):
        if os.path.isdir(path) or os.path.basename(path).startswith("."):
            continue
        ext = os.path.splitext(path)[1].lower()

        relative_path=os.path.relpath(path,base)
        category=relative_path.split(os.sep)[0] if os.sep in relative_path else "general"

        try:
            loaded_docs=[]
            if ext == ".md":
                loaded_docs = UnstructuredMarkdownLoader(path).load()
            elif ext == ".txt" :
                loaded_docs = TextLoader(path, encoding="utf-8").load()
            elif ext == ".docx" :
                loaded_docs = UnstructuredWordDocumentLoader(path).load()
            elif ext == ".pdf" :
                loaded_docs = PyMuPDFLoader(path).load()
                for d in loaded_docs:
                    d.page_content = _fix_pdf_text(d.page_content)
            for d in loaded_docs:
                d.metadata["category"]=category
                docs.append(d)

        except Exception:
            print(f"INGEST ERROR: failed to load {path}")
            traceback.print_exc()

    return docs


def _chunk(docs: List[Document]) -> Tuple[List[Document], List[str]]:
    """Split into chunks AND give every chunk a deterministic id.

    id = uuid5(source | page/part number | chunk number inside that page)
    -> re-ingesting the same file produces the same ids, so rows are UPDATED instead of duplicated.
    """
    splitter=RecursiveCharacterTextSplitter(chunk_size=900,chunk_overlap=120)
    chunks: List[Document] = []
    ids: List[str] = []
    part_counter = defaultdict(int)   # several Documents can come from one file (e.g. one per PDF page)
    try:
        for d in docs:
            source = d.metadata.get("source", "unknown")
            part = part_counter[source]
            part_counter[source] += 1
            for i, chunk in enumerate(splitter.split_documents([d])):
                chunks.append(chunk)
                ids.append(str(uuid.uuid5(_ID_NAMESPACE, f"{source}|{part}|{i}")))
        return chunks, ids
    except Exception:
        print(f"INGEST ERROR: chunking failed")
        traceback.print_exc()
        raise


async def _delete_stale_rows(keep_ids: List[str]) -> int:
    """Remove rows that are not part of this ingest: chunks of deleted/shortened files,
    and old rows with random ids from before deterministic ids were added."""
    async with PG_ENGINE._pool.connect() as conn:
        result = await conn.execute(
            text(f"DELETE FROM {TABLE} WHERE NOT (langchain_id::text = ANY(:ids))"),
            {"ids": keep_ids},
        )
        await conn.commit()
        return result.rowcount


async def _create_index(store):
    index=HNSWIndex(
        name="hnsw_idx",
        distance_strategy=DistanceStrategy.COSINE_DISTANCE,#strategy used to measure closeness
        m=16,#controls number of bidirectional connections from one node to another,higher better but takes more memory
        ef_construction=64 #controls quality of the graph built
    )
    try:
        await store.aapply_vector_index(index,concurrently=True)
        print("Index Created Successfully")
    except Exception as e:   # already exists after the first ingest -> fine
        print(f"Index not (re)created: {e.__class__.__name__}")


async def run_ingest_async() -> dict:
    docs=_load_docs()
    chunks, ids = _chunk(docs)
    if not chunks:
        raise RuntimeError(f"No documents found in '{DATA_DIR}' - refusing to wipe the table")

    store= await get_vector_store()
    await store.aadd_documents(chunks, ids=ids)   # same id -> UPSERT (update), new id -> insert
    removed = await _delete_stale_rows(ids)
    print(f"INGEST: {len(docs)} docs, {len(chunks)} chunks, {removed} stale rows removed")
    await _create_index(store)
    return {"documents": len(docs),"chunks": len(chunks), "removed": removed}
