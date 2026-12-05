import os
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_postgres.v2.engine import PGEngine
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore

PG_CONN_STR = os.getenv("DATABASE_URL")

PG_ENGINE=PGEngine.from_connection_string(PG_CONN_STR)
# embeddings=OpenAIEmbeddings(model="text-embedding-3-small")  # 1536 dims

# Free local embeddings (ONNX, CPU). bge-small-en-v1.5 -> 384 dims (must match vector(384) in init-db/init.sql).
# cache_dir is relative to the working dir (/app in Docker = your project folder), so the model survives container rebuilds.
embeddings=FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    cache_dir=os.getenv("FASTEMBED_CACHE_DIR", ".fastembed_cache"),
    threads=2,   # cap CPU usage (default = all cores)
)


async def get_vector_store()->AsyncPGVectorStore:
    return await AsyncPGVectorStore.create(
        engine=PG_ENGINE,
        embedding_service=embeddings,
        table_name="langchain_pg_embedding",
        metadata_json_column="langchain_metadata",
        metadata_columns=["category"]
    )


