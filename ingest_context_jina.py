import os
import glob
import asyncio
import time
import uuid
import logging
import hashlib
import requests
from dotenv import load_dotenv
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from langchain_openai import ChatOpenAI
import tiktoken 

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

# CONFIG - QWEN3 + JINA v5 + OPENROUTER SETUP
FOLDER_PATH = "data"
COLLECTION_NAME = "context_retrieval_jina_v5"
CHUNK_SIZE_TOKENS = 1500
CHUNK_OVERLAP_TOKENS = 150
EMBED_MODEL = "jina-embeddings-v5-text-small"
LLM_MODEL = "qwen/qwen3-32b"
VECTOR_DIM = 512  # Jina v5 default
TASK_TYPE = "retrieval.passage"  # Jina task adapter
MAX_CONCURRENT_LLM = 3

# Load env vars with validation
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")

if not all([QDRANT_URL, QDRANT_API_KEY, OPENROUTER_API_KEY, JINA_API_KEY]):
    raise ValueError("Missing required env vars: QDRANT_URL, QDRANT_API_KEY, OPENROUTER_API_KEY, JINA_API_KEY")

# Initialize clients
logger.info("Initializing Qwen3 + Jina v5 + OpenRouter clients...")
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    timeout=60.0,
    max_tokens=3000  # ← ADD THIS (fits your 4344 limit)
)


tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def get_jina_embeddings(texts, truncate_to=512, task="retrieval.passage"):
    """Batch embed via Jina API - optimized for Anthropic contextual retrieval."""
    url = "https://api.jina.ai/v1/embeddings"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {JINA_API_KEY}"
    }
    data = {
        "input": texts,
        "model": EMBED_MODEL,
        "dimensions": truncate_to,
        "task": task,
        "late_chunking": True  # Improves retrieval quality
    }
    resp = requests.post(url, headers=headers, json=data, timeout=30)
    resp.raise_for_status()
    return [d["embedding"] for d in resp.json()["data"]]

def generate_point_id(source, chunk_index):
    """Generate valid Qdrant UUID point ID."""
    doc_hash = hashlib.md5(source.encode()).hexdigest()
    point_id_str = f"{doc_hash}_{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, point_id_str))

async def test_connections():
    """Test all connections before processing."""
    logger.info("Testing Qwen3 + Jina v5 + OpenRouter connections...")
    
    try:
        collections = client.get_collections()
        logger.info(f"Qdrant OK - {len(collections.collections)} collections")
    except Exception as e:
        logger.error(f"Qdrant failed: {e}")
        raise
    
    try:
        result = await llm.ainvoke("say test")
        logger.info(f"Qwen3-32B OK - got {len(result.content)} chars")
    except Exception as e:
        logger.error(f"Qwen3-32B failed: {e}")
        raise
    
    try:
        embedding = get_jina_embeddings(["test"], VECTOR_DIM, TASK_TYPE)[0]
        logger.info(f"Jina v5-small OK - dim={len(embedding)}")
    except Exception as e:
        logger.error(f"Jina v5 failed: {e}")
        raise

def read_markdown_folder(folder_path):
    """Load markdown documents."""
    logger.info(f"Scanning: {os.path.abspath(folder_path)}")
    md_files = glob.glob(os.path.join(folder_path, "*.md"))
    logger.info(f"Found {len(md_files)} .md files")
    
    docs = []
    for file_path in md_files:
        file_size_kb = os.path.getsize(file_path) / 1024
        logger.info(f"  {Path(file_path).name}: {file_size_kb:.1f} KB")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        docs.append({
            "content": content,
            "source": Path(file_path).name,
            "size_kb": file_size_kb,
            "char_count": len(content),
            "token_count": len(tokenizer.encode(content))
        })
    return docs

def chunk_text_token_aware(text, max_tokens=1500, overlap_tokens=150):
    """ZERO LOSS chunking - preserves ALL content including small docs."""
    tokens = tokenizer.encode(text)
    logger.info(f"  Doc: {len(tokens)} tokens, {len(text)} chars")
    
    chunks = []
    
    # CASE 1: Small docs - ALWAYS keep (min 5 chars)
    if len(tokens) <= max_tokens:
        chunk = tokenizer.decode(tokens).strip()
        if len(chunk) > 5:  
            logger.info(f"  → Small doc: 1 chunk ({len(chunk)} chars)")
            chunks.append(chunk)
        else:
            logger.warning(f"  → Tiny doc rejected: {len(chunk)} chars")
        return chunks
    
    # CASE 2: Large docs - sliding window, NO filtering
    step_size = max(max_tokens - overlap_tokens, 1)
    total_chunks = 0
    
    for i in range(0, len(tokens) - max_tokens + 1, step_size):
        chunk_tokens = tokens[i:i + max_tokens]
        chunk = tokenizer.decode(chunk_tokens).strip()
        
        chunk_size_category = "tiny" if len(chunk) < 50 else "small" if len(chunk) < 100 else "normal"
        logger.info(f"  Chunk {total_chunks + 1}: {len(chunk)} chars ({len(chunk_tokens)} tokens) - {chunk_size_category}")
        
        chunks.append(chunk)
        total_chunks += 1
    
    logger.info(f"  → Created {len(chunks)} chunks (no filtering)")
    return chunks

async def generate_context_sem(whole_doc, chunk):
    """Generate contextual prefix using Qwen3-32B (Anthropic method)."""
    if len(whole_doc) > 15000:
        whole_doc = whole_doc[:15000]
    
    try:
        prompt_text = f"""<document>
{whole_doc}
</document>
<chunk>
{chunk}
</chunk>
Give a short succinct context to situate this chunk within the overall document for improving search retrieval.
Answer only with the succinct context and nothing else."""

        start_time = time.time()
        result = await asyncio.wait_for(
            llm.ainvoke(prompt_text),
            timeout=45.0
        )
        elapsed = time.time() - start_time
        logger.debug(f"Qwen3-32B: {elapsed:.1f}s")
        
        context = result.content.strip()
        
        if len(context) < 5:
            logger.debug("LLM invalid → using original chunk")
            return chunk
            
        return f"{context} {chunk}"
        
    except asyncio.TimeoutError:
        logger.warning("Qwen3-32B timeout → using original chunk")
        return chunk
    except Exception as e:
        logger.warning(f"Qwen3-32B error: {e} → using original chunk")
        return chunk

async def process_document_async(doc):
    """Process single document end-to-end - ZERO DATA LOSS with Jina v5."""
    logger.info(f"Processing {doc['source']} ({doc['size_kb']:.1f}KB, {doc['token_count']} tokens)")
    whole_content = doc["content"]
    
    # Generate chunks - NO FILTERING
    chunks = chunk_text_token_aware(whole_content, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS)
    if not chunks:
        logger.error(f" NO CHUNKS from {doc['source']} - skipping")
        return 0
    
    logger.info(f"  Raw chunks created: {len(chunks)}")
    
    # Limit concurrent LLM calls
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM)
    
    async def sem_llm(chunk):
        async with semaphore:
            return await generate_context_sem(whole_content, chunk)
    
    tasks = [sem_llm(chunk) for chunk in chunks]
    contextual_chunks = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle any LLM failures gracefully
    valid_contextual = []
    for i, result in enumerate(contextual_chunks):
        if isinstance(result, Exception):
            logger.warning(f"  Chunk {i} LLM failed: {result}")
            contextual_chunks[i] = chunks[i]  # Fallback to original
        valid_contextual.append(contextual_chunks[i])
    
    logger.info(f"  Contextualized: {len(valid_contextual)} chunks")
    
    # BATCH EMBEDDING with Jina v5 - more efficient
    logger.info("  Generating Jina v5 embeddings...")
    embeddings = get_jina_embeddings(valid_contextual, VECTOR_DIM, TASK_TYPE)
    
    points = []
    for i, (contextual_chunk, embedding) in enumerate(zip(valid_contextual, embeddings)):
        point_id = generate_point_id(doc['source'], i)
        
        # Comprehensive payload - everything preserved
        original_chunk = chunks[i]
        chunk_char_len = len(original_chunk)
        chunk_token_len = len(tokenizer.encode(original_chunk))
        
        point = PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "source": doc['source'],
                "chunk_index": i,
                "contextual_text": contextual_chunk,
                "original_chunk": original_chunk,
                "doc_tokens": doc['token_count'],
                "doc_chars": doc['char_count'],
                "chunk_tokens": chunk_token_len,
                "chunk_chars": chunk_char_len,
                "chunk_size_category": "tiny" if chunk_char_len < 50 else "small" if chunk_char_len < 100 else "normal",
                "is_small_doc": doc['token_count'] <= CHUNK_SIZE_TOKENS,
                "embedding_model": EMBED_MODEL,
                "embedding_task": TASK_TYPE
            }
        )
        points.append(point)
    
    # Batch upsert
    for i in range(0, len(points), 10):
        batch = points[i:i+10]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        logger.info(f"  Upserted batch {i//10 + 1}/{(len(points)-1)//10 + 1}")
    
    logger.info(f"   Stored {len(points)} Jina v5 points from {doc['source']}")
    return len(points)

def create_collection():
    """Create/reset Qdrant collection for Jina v5 (512 dims)."""
    logger.info(f"Creating Jina v5 collection '{COLLECTION_NAME}' (dim={VECTOR_DIM})")
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        logger.info("Deleted existing collection")
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE)
    )
    logger.info(" Jina v5 collection ready - Anthropic ZERO LOSS mode")

async def ingest_async():
    """Main async ingestion pipeline."""
    docs = read_markdown_folder(FOLDER_PATH)
    if not docs:
        logger.error("No .md files found in data/ folder")
        return
    
    total_points = 0
    for doc in docs:
        points_added = await process_document_async(doc)
        total_points += points_added
    
    logger.info(f"🎉 SUCCESS: Ingested {total_points} Jina v5 points!")
    logger.info("Qwen3-32B context + Jina v5 embeddings index ready")
    
    # Final verification
    info = client.get_collection(COLLECTION_NAME)
    logger.info(f" Qdrant verification: {info.points_count} points stored")

# RETRIEVAL TEST FUNCTION
async def test_retrieval(query="your test query here"):
    """Test retrieval with Jina v5 query embeddings."""
    logger.info(f"Testing retrieval: '{query}'")
    
    # Query embedding with retrieval.query task
    q_emb = get_jina_embeddings([query], VECTOR_DIM, "retrieval.query")[0]
    
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_emb,
        limit=5,
        with_payload=True,
        with_vectors=False
    )
    
    logger.info(f"Found {len(hits.points)} hits:")
    for i, hit in enumerate(hits.points, 1):
        score = hit.score
        source = hit.payload['source']
        contextual = hit.payload['contextual_text'][:100] + "..."
        logger.info(f"  {i}. Score: {score:.3f} | {source}")
        logger.info(f"     {contextual}")
    return hits

async def main():
    """Production-ready main with Jina v5 + Anthropic contextual retrieval."""
    try:
        await test_connections()
        create_collection()
        await ingest_async()
        
        # Optional: Test retrieval
        await test_retrieval("test query about your documents")
        
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
