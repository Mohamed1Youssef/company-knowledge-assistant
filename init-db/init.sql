CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS langchain_pg_embedding (
    langchain_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    content text,                                       
    embedding vector(384),   -- 384 = BAAI/bge-small-en-v1.5 (FastEmbed); was 1536 for OpenAI text-embedding-3-small                             
    langchain_metadata jsonb,
    category text                     
);