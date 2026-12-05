import asyncio
import json
import pandas as pd
import requests
import time  
from ragas import evaluate
from ragas import SingleTurnSample, EvaluationDataset
from langchain_deepseek import ChatDeepSeek
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.embeddings import Embeddings
from pathlib import Path
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper

# DeepSeek only accepts n=1. answer_relevancy (strictness=3) asks for n=3 -> 400 error -> nan.
# bypass_n=True makes RAGAS send 3 separate n=1 calls instead.
ds_llm = LangchainLLMWrapper(ChatDeepSeek(model="deepseek-chat", temperature=0), bypass_n=True)

# RAGAS needs embeddings too (answer_relevancy); without this it silently falls back to OpenAI.
# Same model as the app; cache shared with the project root's .fastembed_cache.
_fastembed = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    # Separate Windows cache OUTSIDE OneDrive: the project's .fastembed_cache was filled by the Linux
    # container (symlinks) and Windows can't read it -> WinError 1920.
    cache_dir=str(Path.home() / ".cache" / "fastembed_windows"),
    threads=2,   # cap CPU usage (default = all cores)
)


class NamedEmbeddings(Embeddings):
    """RAGAS logs `embeddings.model` and requires a string, but FastEmbedEmbeddings.model is the
    ONNX model object -> ValidationError(EmbeddingUsageEvent) -> answer_relevancy = nan.
    This thin wrapper just delegates and exposes the model name as a string."""
    def __init__(self, inner: Embeddings, name: str):
        self.inner, self.model = inner, name
    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)
    def embed_query(self, text):
        return self.inner.embed_query(text)


eval_embeddings = NamedEmbeddings(_fastembed, "BAAI/bge-small-en-v1.5")

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def print_eval_res(eval_result):
    scores = eval_result.scores
    eval_str = ' | Q | '
    for k in scores[0].keys():
        eval_str = eval_str + str(k) + ' | '
    print(eval_str)
    for i, score in enumerate(scores):
        eval_str = ' | ' + str(i + 1) + ' | '
        for k in score.keys():
            eval_str = eval_str + str(score[k]) + ' | '
        print(eval_str)
    res = eval_result.to_pandas()
    means = res.mean(numeric_only=True).to_dict()
    print("\n📈 Averages:")
    for k, v in means.items():
        print(f"- {k}: {v:.3f}")

async def evaluate_rag_system(test_path="../seed/qna_test.json"):
    test_data = load_jsonl(test_path)
    results = []
    
    for item in test_data:
        question = item["question"]
        reference_answer = item["answer"]
        url = 'http://localhost:8000/ask'
        myobj = {'question': question}
        r = requests.post(url, json=myobj)
        if r.status_code != 200:                      # clear error instead of a JSON crash
            raise RuntimeError(f"/ask failed ({r.status_code}) on: {question}\n{r.text[:300]}")
        res = r.json()
        answer, contexts = res['answer'], res['contexts']
        time.sleep(7)                                 # Cohere trial key: ~10 rerank calls/min

        results.append(
            SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
                reference=reference_answer
            )
        )

    ds=EvaluationDataset(results)
    metrics=[faithfulness,answer_relevancy,context_precision,context_recall]
    # timeout 120: answer_relevancy makes 3 DeepSeek calls per question -> longer queue; 60s caused nan rows
    run_config=RunConfig(max_workers=4,timeout=120)
    eval_results=evaluate(dataset=ds,metrics=metrics,llm=ds_llm,embeddings=eval_embeddings,run_config=run_config)
    print("RAGAS evaluation results")
    print_eval_res(eval_results)
        

if __name__ == "__main__":
    asyncio.run(evaluate_rag_system())
