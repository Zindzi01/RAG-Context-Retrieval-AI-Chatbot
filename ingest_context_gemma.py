###gemma + qwen
import os
import glob
import asyncio
import time
import uuid
import logging
import hashlib
from dotenv import load_dotenv
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
import tiktoken 

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

# CONFIG - EmbeddingGemma-300M + Qwen3-32B SETUP
FOLDER_PATH = "data"
COLLECTION_NAME = "context_retrieval_gemma"
CHUNK_SIZE_TOKENS = 1500
CHUNK_OVERLAP_TOKENS = 150
EMBED_MODEL = "RedHatAI/embeddinggemma-300m"  
LLM_MODEL = "qwen/qwen3-32b"               
MAX_CONCURRENT_LLM = 3                      

# Load env vars with validation
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not all([QDRANT_URL, QDRANT_API_KEY, OPENROUTER_API_KEY]):
    raise ValueError("Missing required env vars: QDRANT_URL, QDRANT_API_KEY, OPENROUTER_API_KEY")

# Initialize clients
logger.info("Initializing EmbeddingGemma-300M + Qwen3-32B clients...")
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# OpenRouter LLM (unchanged)
llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    timeout=60.0
)

embedder = SentenceTransformer(EMBED_MODEL)
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def generate_point_id(source, chunk_index):
    """Generate valid Qdrant UUID point ID."""
    doc_hash = hashlib.md5(source.encode()).hexdigest()
    point_id_str = f"{doc_hash}_{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, point_id_str))

async def test_connections():
    """Test all connections before processing."""
    logger.info("Testing EmbeddingGemma + Qwen3 connections...")
    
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
        embedding = embedder.encode("test").tolist()
        logger.info(f"EmbeddingGemma-300M OK - dim={len(embedding)}")  # Expect 768 dims
    except Exception as e:
        logger.error(f"EmbeddingGemma failed: {e}")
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
            "size_kb": file_size_kb
        })
    return docs

def chunk_text_token_aware(text, max_tokens=1500, overlap_tokens=150):
    """Robust chunking - handles small docs too."""
    tokens = tokenizer.encode(text)
    logger.info(f"  Doc: {len(tokens)} tokens")
    
    chunks = []
    
    if len(tokens) <= max_tokens:
        chunk = tokenizer.decode(tokens).strip()
        if len(chunk) > 50:
            chunks.append(chunk)
        logger.info(f"  Created 1 chunk (small doc)")
        return chunks
    
    step_size = max_tokens - overlap_tokens
    for i in range(0, len(tokens) - max_tokens + 1, step_size):
        chunk_tokens = tokens[i:i + max_tokens]
        chunk = tokenizer.decode(chunk_tokens).strip()
        if len(chunk) > 100:
            chunks.append(chunk)
    
    logger.info(f"  Created {len(chunks)} chunks")
    return chunks

async def generate_context_sem(whole_doc, chunk):
    """Generate contextual prefix using Qwen3-32B."""
    if len(whole_doc) > 15000:
        whole_doc = whole_doc[:15000]
    
    try:
        prompt_text = f"""<document>
{whole_doc}
</document>
Here is the chunk we want to situate within the whole document
<chunk>
{chunk}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk.
Answer only with the succinct context and nothing else."""

        start_time = time.time()
        result = await asyncio.wait_for(
            llm.ainvoke(prompt_text),
            timeout=45.0
        )
        elapsed = time.time() - start_time
        logger.debug(f"Qwen3-32B: {elapsed:.1f}s")
        
        context = result.content.strip()
        
        if "{CHUNK_CONTENT}" in context or "{WHOLE_DOCUMENT}" in context or len(context) < 10:
            logger.warning("LLM returned invalid response -> using original chunk")
            return chunk
            
        return f"{context} {chunk}"
        
    except asyncio.TimeoutError:
        logger.warning("Qwen3-32B timeout -> using original chunk")
        return chunk
    except Exception as e:
        logger.warning(f"Qwen3-32B error: {e} -> using original chunk")
        return chunk

async def process_document_async(doc):
    """Process single document end-to-end."""
    logger.info(f"Processing {doc['source']} ({doc['size_kb']:.1f}KB)")
    whole_content = doc["content"]
    
    logger.info(f"Exact token count: {len(tokenizer.encode(whole_content))}")
    
    chunks = chunk_text_token_aware(whole_content, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS)
    if not chunks:
        logger.warning(f"No valid chunks from {doc['source']}")
        return 0
    
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM)
    
    async def sem_llm(chunk):
        async with semaphore:
            return await generate_context_sem(whole_content, chunk)
    
    tasks = [sem_llm(chunk) for chunk in chunks]
    contextual_chunks = await asyncio.gather(*tasks)
    
    logger.info(f"Contextualized {len(contextual_chunks)} chunks")
    
    points = []
    for i, contextual_chunk in enumerate(contextual_chunks):
        embedding = embedder.encode(contextual_chunk).tolist()
        point_id = generate_point_id(doc['source'], i)
        
        point = PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "source": doc['source'],
                "chunk_index": i,
                "contextual_text": contextual_chunk,
                "original_chunk": chunks[i],
                "doc_tokens": len(tokenizer.encode(whole_content)),
                "chunk_tokens": len(tokenizer.encode(chunks[i]))
            }
        )
        points.append(point)
    
    # Batch upsert
    for i in range(0, len(points), 10):
        batch = points[i:i+10]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        logger.info(f"  Upserted batch {i//10 + 1}/{(len(points)-1)//10 + 1}")
    
    return len(points)

def create_collection():
    """Create/reset Qdrant collection - EmbeddingGemma uses 768 dims."""
    logger.info(f"Creating EmbeddingGemma collection '{COLLECTION_NAME}'")
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        logger.info("Deleted existing collection")
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE)  # EmbeddingGemma = 768 dims
    )
    logger.info("EmbeddingGemma-300M Contextual Retrieval collection ready")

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
    
    logger.info(f"SUCCESS: Ingested {total_points} total EmbeddingGemma points!")
    logger.info("EmbeddingGemma-300M + Qwen3-32B Contextual Retrieval index ready")

async def main():
    """Production-ready main."""
    try:
        await test_connections()
        create_collection()
        await ingest_async()
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
