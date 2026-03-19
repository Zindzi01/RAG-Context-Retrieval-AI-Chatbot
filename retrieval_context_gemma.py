# retrieval.py - Full Anthropic Contextual Retrieval RAG with BM25 + Reranking (COMPLETE FIX)
import os
import asyncio
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct  # Fixed imports
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

load_dotenv()

# CONFIG - Match your ingestion
COLLECTION_NAME = "context_retrieval_gemma"  # CHANGE THIS TO MATCH YOUR INGEST
EMBED_MODEL = "RedHatAI/embeddinggemma-300m"
LLM_MODEL = "qwen/qwen3-32b"
TOP_K_VECTOR = 20
TOP_K_BM25 = 20
TOP_K_FUSION = 10
TOP_K_RERANK = 5

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize clients
client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    timeout=60.0
)
embedder = SentenceTransformer(EMBED_MODEL)

def retrieve_all_contexts(collection_name):
    """Fetch ALL payloads for BM25 index building."""
    logger.info("Fetching all contexts for BM25 index...")
    all_points = client.scroll(
        collection_name=collection_name,
        limit=10000,
        with_payload=True,
        with_vectors=False
    )[0]
    
    contexts = [p.payload['contextual_text'] for p in all_points]
    ids = [p.payload['source'] + f" (chunk {p.payload['chunk_index']})" for p in all_points]
    
    logger.info(f"Loaded {len(contexts)} contexts for BM25")
    return contexts, ids, all_points

def build_bm25_index(contexts):
    """Build BM25 index from all contextual texts."""
    tokenized_corpus = [doc.split(" ") for doc in contexts]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25

def vector_search(query, top_k=TOP_K_VECTOR):
    """Semantic vector search - FIXED FOR NEW QDRANT API."""
    query_embedding = embedder.encode(query).tolist()
    
    # FIXED: Use query_points() instead of deprecated search()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        with_payload=True
    )
    
    hits = response.points
    
    vector_results = []
    for hit in hits:
        payload = hit.payload
        vector_results.append({
            'id': payload['source'] + f" (chunk {payload['chunk_index']})",
            'score': hit.score,
            'text': payload['contextual_text'],
            'source': payload['source']
        })
    return vector_results

def bm25_search(query, bm25, contexts, ids, top_k=TOP_K_BM25):
    """BM25 keyword search."""
    tokenized_query = query.split(" ")
    doc_scores = bm25.get_scores(tokenized_query)
    
    top_indices = np.argsort(doc_scores)[::-1][:top_k]
    bm25_results = []
    
    for idx in top_indices:
        bm25_results.append({
            'id': ids[idx],
            'score': doc_scores[idx],
            'text': contexts[idx],
            'source': ids[idx].split(" (")[0]
        })
    return bm25_results

def reciprocal_rank_fusion(vector_results, bm25_results, k=60):
    """RRF fusion of vector + BM25 results."""
    all_results = {}
    
    for i, res in enumerate(vector_results):
        all_results[res['id']] = all_results.get(res['id'], 0) + 1 / (k + i)
    
    for i, res in enumerate(bm25_results):
        all_results[res['id']] = all_results.get(res['id'], 0) + 1 / (k + i)
    
    fused_results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)
    return fused_results[:TOP_K_FUSION]

def rerank_chunks(query, chunks):
    """LLM reranking of top fused candidates."""
    logger.info(f"Reranking {len(chunks)} candidates...")
    
    prompt = f"""You are ranking document chunks by relevance to the query. Return ONLY the indices (0-N) of the top 5 most relevant chunks, one per line.

QUERY: {query}

CHUNKS:
"""
    for i, chunk in enumerate(chunks):
        prompt += f"{i}. {chunk['text'][:200]}...\n"
    
    prompt += "\nTOP 5 INDICES:"
    
    try:
        result = llm.invoke(prompt)
        rerank_output = result.content.strip()
        
        top_indices = []
        for line in rerank_output.split("\n"):
            try:
                idx = int(line.strip())
                if 0 <= idx < len(chunks):
                    top_indices.append(idx)
            except:
                continue
        
        if len(top_indices) < 3:
            top_indices = list(range(min(5, len(chunks))))
            
        return [chunks[i] for i in top_indices[:TOP_K_RERANK]]
        
    except Exception as e:
        logger.warning(f"Rerank failed: {e}, using top 5")
        return chunks[:TOP_K_RERANK]

async def generate_response(query, chunks):
    """Generate final answer with retrieved context."""
    context = "\n\n".join([f"Source: {c['source']}\n{c['text']}" for c in chunks])
    
    prompt = f"""You are a helpful Barbados Licensing Authority assistant located in the country of Barbados. Foreign countries are any country that is not Barbados. Use ONLY the provided context to answer the query accurately.

CONTEXT:
{context}

QUERY: {query}

ANSWER:"""
    
    result = await llm.ainvoke(prompt)
    return {
        'answer': result.content.strip(),
        'sources': [c['source'] for c in chunks],
        'context_used': len(chunks)
    }

# FastAPI app
app = FastAPI(title="Barbados Licensing Authority RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat")
async def chat_endpoint(request: dict):
    query = request.get("message", "")
    if not query:
        return {"error": "No message provided"}
    
    try:
        # Full Anthropic pipeline - ALL VARIABLES DEFINED LOCALLY
        logger.info(f"Processing query: {query[:50]}...")
        
        vector_results = vector_search(query)
        contexts, ids, all_points = retrieve_all_contexts(COLLECTION_NAME)
        bm25 = build_bm25_index(contexts)
        bm25_results = bm25_search(query, bm25, contexts, ids)
        
        fused_scores = reciprocal_rank_fusion(vector_results, bm25_results)
        fused_chunks = []
        for doc_id, score in fused_scores:
            for res in vector_results + bm25_results:
                if res['id'] == doc_id:
                    fused_chunks.append(res)
                    break
        
        chunks = await asyncio.to_thread(rerank_chunks, query, fused_chunks)
        response = await generate_response(query, chunks)
        
        logger.info(f"Query complete: {len(chunks)} chunks used")
        
        return {
            **response,
            "retrieval_stats": {
                "vector_hits": len(vector_results),
                "bm25_hits": len(bm25_results),
                "fused": len(fused_chunks),
                "final": len(chunks)
            }
        }
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return {"error": "Retrieval failed", "details": str(e)}

@app.get("/")
async def root():
    return {"message": "Barbados Licensing Authority RAG API is running"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    logger.info("Starting Barbados Licensing Authority RAG server...")
    logger.info(f"Collection: {COLLECTION_NAME}")
    logger.info(f"Embed model: {EMBED_MODEL}")
    logger.info(f"LLM model: {LLM_MODEL}")
    uvicorn.run(app, host="0.0.0.0", port=8000)
