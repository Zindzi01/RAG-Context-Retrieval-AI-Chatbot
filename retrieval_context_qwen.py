import os
import asyncio
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

load_dotenv()


COLLECTION_NAME = "context_retrieval_qwen3_blacontent"  
QWEN_EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"  
LLM_MODEL = "qwen/qwen3-32b"                  
TOP_K_VECTOR = 20
TOP_K_BM25 = 20
TOP_K_FUSION = 10
TOP_K_RERANK = 5

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# QWEN EMBEDDING MODEL SETUP
class QwenEmbedder:
    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
        self.max_length = 8192
        
    def encode(self, texts):
        # Qwen embedding format: Instruct + Query
        task = 'Given a web search query, retrieve relevant passages that answer the query'
        input_texts = [f"Instruct: {task}\nQuery: {text}" for text in texts]
        
        batch_dict = self.tokenizer(
            input_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        with torch.no_grad():
            outputs = self.model(**batch_dict)
            embeddings = self.last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return embeddings.cpu().numpy()

    def last_token_pool(self, last_hidden_states, attention_mask):
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

# Initialize FULL QWEN STACK
client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
qwen_embedder = QwenEmbedder(QWEN_EMBED_MODEL)
llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    timeout=60.0,
    max_tokens=800,
    temperature=0.1,
    top_p=0.9
)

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
    """Semantic vector search - FULL QWEN EMBEDDING."""
    logger.info("Generating Qwen embedding for query...")
    query_embedding = qwen_embedder.encode([query])[0].tolist()
    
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
    logger.info(f"Vector search returned {len(vector_results)} results")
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
    """RRF fusion of Qwen vector + BM25 results."""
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
        result = llm.invoke(prompt, max_tokens=100)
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
    """Generate final answer with Qwen context."""
    context = "\n\n".join([f"Source: {c['source']}\n{c['text']}" for c in chunks])
    
    prompt = f"""## 

You are a helpful Barbados Licensing Authority (BLA) assistant based in Barbados, serving local and international customers.

Use ONLY the provided context to answer queries. Never invent, assume, or guess rules, fees, or procedures not clearly stated in the context.

Key Handling Rules
Foreign licenses: Treat any non-Barbados driver's license (e.g., French, Spanish, Chinese, German) as a foreign license. Non-English speaking/writing countries (e.g., France, China, Spain, Arabic countries) understand as foreign language.

Specific processes:

For "transfer", "exchange", or "conversion" of foreign licenses: Check context for exact details.

If query mentions a country, rule, or process not covered in context: Reply plainly: Not covered in my guidelines. Visit [BLA website](https://bla.gov.bb) for the latest rules.

Tone and Response Style
Be clear, concise, and helpful, but never over-confident.

Use short intro sentences, then bullet points for steps/requirements.

When in doubt, admit limits and redirect to the official site. 






CONTEXT:
{context}

QUERY: {query}

ANSWER:"""
    
    result = await llm.ainvoke(prompt)
    return {
        'answer': result.content.strip(),
        'sources': [c['source'] for c in chunks],
        'context_used': len(chunks),
        'tokens_output': len(result.content) // 4
    }

# FastAPI app
app = FastAPI(title="Barbados Licensing Authority FULL Qwen RAG API")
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
        logger.info(f"Processing query with FULL QWEN STACK: {query[:50]}...")
        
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
        
        logger.info(f"Query complete: {len(chunks)} chunks, ~{response['tokens_output']} output tokens")
        
        return {
            **response,
            "retrieval_stats": {
                "vector_hits": len(vector_results),
                "bm25_hits": len(bm25_results),
                "fused": len(fused_chunks),
                "final": len(chunks),
                "embedding_model": QWEN_EMBED_MODEL,
                "llm_model": LLM_MODEL
            }
        }
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return {"error": "Retrieval failed", "details": str(e)}

@app.get("/")
async def root():
    return {"message": "Barbados Licensing Authority FULL Qwen RAG API (Embedding + LLM) is running"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    logger.info("Starting Barbados Licensing Authority FULL Qwen RAG server...")
    logger.info(f"Collection: {COLLECTION_NAME}")
    logger.info(f"Embedding: {QWEN_EMBED_MODEL}")
    logger.info(f"LLM: {LLM_MODEL} (max_tokens=800)")
    uvicorn.run(app, host="0.0.0.0", port=8000)
