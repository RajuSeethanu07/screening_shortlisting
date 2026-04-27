import os
import asyncio
import numpy as np
from openai import AsyncOpenAI
from dotenv import load_dotenv
from functools import lru_cache

load_dotenv()

# Initialize Async client
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------
# CONFIG & LIMITS
# -----------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
BATCH_SIZE = 100  # OpenAI supports up to 2048, but 100-200 is safer for latency
MAX_CONCURRENT_REQUESTS = 5 # Semaphore to prevent hitting Rate Limits (TPM/RPM)

# -----------------------------
# SEMAPHORE (CONCURRENCY CONTROL)
# -----------------------------
sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

@lru_cache(maxsize=2048)
def _clean_text(text: str) -> str:
    """Standardized cleaning to ensure cache hits."""
    return str(text or "").lower().strip()

# -----------------------------
# 1. SINGLE EMBEDDING (WITH SEMAPHORE)
# -----------------------------
async def get_embedding(text: str):
    """Fetches a single vector with rate-limit protection."""
    cleaned = _clean_text(text)
    if not cleaned:
        return None

    async with sem:
        try:
            response = await client.embeddings.create(
                input=[cleaned],
                model=EMBEDDING_MODEL
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"❌ Embedding API Error: {e}")
            return None

# -----------------------------
# 2. BATCH EMBEDDINGS (THE "POWERHOUSE")
# -----------------------------
async def get_embeddings_batch(texts: list):
    """
    Production batcher: 
    - Handles empty strings
    - Manages chunks automatically
    - Preserves original list order
    """
    if not texts:
        return []

    # Prepare inputs: store (original_index, cleaned_text) for valid items
    cleaned_inputs = [(_clean_text(t), i) for i, t in enumerate(texts)]
    valid_items = [(t, i) for t, i in cleaned_inputs if t]
    
    # Pre-fill result list with Nones
    results = [None] * len(texts)
    
    if not valid_items:
        return results

    # Split valid items into chunks of BATCH_SIZE
    chunks = [valid_items[i : i + BATCH_SIZE] for i in range(0, len(valid_items), BATCH_SIZE)]

    async def process_chunk(chunk):
        chunk_texts = [item[0] for item in chunk]
        chunk_indices = [item[1] for item in chunk]
        
        async with sem:
            try:
                response = await client.embeddings.create(
                    input=chunk_texts,
                    model=EMBEDDING_MODEL
                )
                # Map vectors back to their original positions
                for idx, data_item in enumerate(response.data):
                    original_pos = chunk_indices[idx]
                    results[original_pos] = data_item.embedding
            except Exception as e:
                print(f"❌ Batch Chunk Error: {e}")

    # Run all chunks concurrently (respecting the semaphore)
    await asyncio.gather(*(process_chunk(c) for c in chunks))
    
    return results

# -----------------------------
# 3. FAST SIMILARITY (NUMPY OPTIMIZED)
# -----------------------------
def calculate_cosine_similarity(vec1, vec2):
    """Fast similarity check for local validation if needed."""
    if vec1 is None or vec2 is None:
        return 0.0
    
    # Use float32 for speed/memory efficiency in production
    v1 = np.array(vec1, dtype=np.float32)
    v2 = np.array(vec2, dtype=np.float32)
    
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    return float(dot_product / (norm_v1 * norm_v2 + 1e-9))