from typing import Any, Dict, List, Tuple, Optional
import os
import json
import asyncio

from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.docstore.document import Document

from langchain_core.outputs import Generation
from langchain_redis import RedisSemanticCache
from langsmith import traceable, get_current_run_tree

from .utils import get_vector_store, embeddings   # embeddings = FastEmbed (reuse it anywhere the course uses OpenAIEmbeddings)

from langchain_cohere import CohereRerank
from langchain_classic.retrievers import ContextualCompressionRetriever




SYSTEM = """You are a grounded company knowledge assistant.
Always base answers strictly on the provided context.
If the answer isn't present, reply with "I don't know."
If the context answers only PART of the question, answer that part and clearly say
which part is not covered by the documents (never silently drop a condition of the question).
Respond concisely and clearly.
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("user",
     "Question:\n{input}\n\n"
     "Context:\n{context}\n\n"
     "Rule: Prefer the most recent policy by effective date.")
])

REDIS_URL=os.getenv("REDIS_URL")
# `embeddings` comes from utils (imported above) -> one shared FastEmbed model, not a second copy in memory

# Question-level semantic cache (replaces the old set_llm_cache(...) LLM-level cache).
# Old way: the WHOLE prompt (system + question + retrieved chunks) was embedded. Questions that retrieved
# the same chunks looked almost identical -> another question's cached answer was returned.
# New way: only the QUESTION is embedded, and entries are scoped per category (via llm_string),
# so a hit means "a very similar question was already asked in the same category".
QA_CACHE = RedisSemanticCache(
    redis_url=REDIS_URL,
    embeddings=embeddings,
    name="qa_cache",          # new index (separate from the old 'llmcache')
    distance_threshold=0.1,   # strict: only near-identical questions reuse an answer
)

def _cache_scope(category: Optional[str]) -> str:
    # Plays the role of llm_string: entries only match within the same scope.
    # Bump the version (v1 -> v2) after changing prompt/retriever/model to ignore old answers.
    return f"cka-rag:v2:category={category or 'all'}"   # v2: prompt now handles partial answers

async def clear_answer_cache() -> None:
    """Delete all cached answers (called after a successful ingest: new data -> old answers may be wrong).
    clear() is sync (redis call) -> run it in a thread so the event loop isn't blocked."""
    try:
        await asyncio.to_thread(QA_CACHE.clear)
        print("QA cache cleared")
    except Exception as e:
        print(f"CACHE CLEAR FAILED: {e}")


# One chain per category, built on first use and then reused
# (before: a new vector store + reranker + LLM client + chain were created on EVERY question).
_CHAINS: Dict[Optional[str], Any] = {}
_CHAINS_LOCK = asyncio.Lock()

async def _get_chain(category: Optional[str]):
    if category in _CHAINS:
        return _CHAINS[category]
    async with _CHAINS_LOCK:                     # two first requests at once -> build only once
        if category not in _CHAINS:
            _CHAINS[category] = await _build_chain(category)
        return _CHAINS[category]

async def _build_chain(category:Optional[str] = None):
    store=await get_vector_store()
    search_kwargs={"k":int(os.getenv("RETRIEVAL_K",20))}
    if category:
        search_kwargs["filter"]={"category":category}

    base_retriever=store.as_retriever(search_kwargs=search_kwargs)
    compressor=CohereRerank(
        top_n=3,
        model="rerank-multilingual-v3.0"
    )
    retriever=ContextualCompressionRetriever(
        base_retriever=base_retriever,
        base_compressor=compressor
    )
    llm=ChatDeepSeek(model="deepseek-chat", temperature=0)
    doc_chain=create_stuff_documents_chain(llm,PROMPT)
    rag_chain=create_retrieval_chain(retriever,doc_chain)
    return rag_chain

def _mark_run(**metadata) -> None:
    """Attach metadata (e.g. cache_hit) to the current LangSmith trace, if tracing is on."""
    run = get_current_run_tree()
    if run is not None:
        run.add_metadata(metadata)


# @traceable makes EVERY call a LangSmith trace - including cache hits, which never run a LangChain
# component and were therefore invisible before. On a miss, the retriever/rerank/LLM runs nest inside it.
# Filter in LangSmith with: metadata.cache_hit = true / false
@traceable(name="answer_with_docs", run_type="chain")
async def answer_with_docs_async(question: str,category:Optional[str]=None) -> Tuple[str, List[str],List[str]]:
    scope = _cache_scope(category)

    # 1) Cache lookup on the question. A hit skips retrieval, Cohere rerank AND the LLM call.
    try:
        cached = await QA_CACHE.alookup(question, scope)
        if cached:
            data = json.loads(cached[0].text)
            print(f"CACHE HIT ({scope}): {question}")
            _mark_run(cache_hit=True, cache_scope=scope, category=category or "all")
            return data["answer"], data["sources"], data["contexts"]
    except Exception as e:   # Redis down / bad entry -> just answer normally
        print(f"CACHE LOOKUP FAILED: {e}")

    _mark_run(cache_hit=False, cache_scope=scope, category=category or "all")

    # 2) Normal RAG pipeline
    chain=await _get_chain(category)
    result=await chain.ainvoke({"input":question})
    answer=result["answer"]

    docs:List[Document] = result["context"]
    unique_sources = {d.metadata["source"] for d in docs if d.metadata.get("source")} #the if here to deal with nulls
    sources=sorted(unique_sources)
    contexts=[d.page_content for d in docs]

    # 3) Store the full result (answer + sources + contexts) as JSON in one Generation
    try:
        payload = json.dumps({"answer": answer, "sources": sources, "contexts": contexts})
        await QA_CACHE.aupdate(question, scope, [Generation(text=payload)])
    except Exception as e:
        print(f"CACHE UPDATE FAILED: {e}")

    return answer,sources,contexts

