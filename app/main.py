import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

from app.embedder import get_embedder
from app.cache import SemanticCache
from app.search import retrieve

# ─── Globals ────────────────────────────────────────────────────────────────

embedder = None
cache = None
centers = None

# ─── Lifespan (startup/shutdown) ────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models and data on startup."""
    global embedder, cache, centers

    print("Loading embedding model...")
    embedder = get_embedder()

    print("Loading FCM centers...")
    centers = np.load("embeddings/fcm_centers.npy")

    print("Initializing semantic cache...")
    cache = SemanticCache(similarity_threshold=0.75)

    print("Service ready!")
    yield
    print("Shutting down...")


# ─── App ────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Semantic Search API",
    description="Semantic search over 20 Newsgroups with fuzzy clustering and semantic cache",
    version="1.0.0",
    lifespan=lifespan
)


# ─── Helpers ────────────────────────────────────────────────────────────────

def get_cluster_id(embedding, centers):
    """Find nearest FCM cluster center using euclidean distance."""
    emb = embedding / (np.linalg.norm(embedding) + 1e-9)
    center_dim = centers.shape[1]
    emb_truncated = emb[:center_dim]
    distances = np.linalg.norm(centers - emb_truncated, axis=1)
    return int(np.argmin(distances))


# ─── Schemas ────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str


# ─── Endpoints ──────────────────────────────────────────────────────────────

@app.post("/query")
async def query_endpoint(req: QueryRequest):
    """
    Accepts a natural language query.
    Checks semantic cache first — if hit, returns cached result.
    If miss, queries ChromaDB and stores result in cache.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Embed the query
    query_embedding = embedder.encode(
        [req.query],
        normalize_embeddings=True
    )[0]

    # Get cluster assignment
    cluster_id = get_cluster_id(query_embedding, centers)

    # Check cache
    hit, matched_query, similarity_score, result = cache.lookup(
        query_embedding, cluster_id
    )

    if not hit:
        # Cache miss — retrieve from ChromaDB
        result = retrieve(query_embedding)

        # Store in cache for future
        cache.store(req.query, query_embedding, result, cluster_id)

    return {
        "query": req.query,
        "cache_hit": hit,
        "matched_query": matched_query if hit else None,
        "similarity_score": similarity_score,
        "result": result,
        "dominant_cluster": cluster_id
    }


@app.get("/cache/stats")
async def cache_stats():
    """Returns current cache state and performance metrics."""
    return cache.get_stats()


@app.delete("/cache")
async def flush_cache():
    """Flushes the entire cache and resets all stats."""
    cache.flush()
    return {"message": "Cache cleared successfully", "status": "ok"}


# ─── Health Check ────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"message": "Semantic Search API is running!"}