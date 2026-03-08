import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.cache import SemanticCache
from app.embedder import get_embedder


def get_cluster_id(embedding, centers):
    """
    Find nearest FCM center using euclidean distance.
    Centers are in 50-dim UMAP space so we truncate/pad
    the embedding to match center dimensions.
    """
    emb = embedding / (np.linalg.norm(embedding) + 1e-9)
    center_dim = centers.shape[1]
    emb_truncated = emb[:center_dim]
    distances = np.linalg.norm(centers - emb_truncated, axis=1)
    return int(np.argmin(distances))


def test_cache():
    model = get_embedder()

    # Load actual FCM centers
    centers = np.load("embeddings/fcm_centers.npy")
    print(f"Loaded FCM centers: {centers.shape}")

    cache = SemanticCache(similarity_threshold=0.75)

    # ─── Store initial queries ───────────────────────────────────────────
    queries_to_store = {
        "What is the NASA space shuttle program?":
            "The Space Shuttle was a partially reusable low Earth orbital spacecraft system operated by NASA.",
        "Who wrote the Bible?":
            "The Bible was written by multiple authors over centuries, both human and considered divinely inspired.",
        "How do guns work mechanically?":
            "A gun works by igniting gunpowder to propel a bullet through the barrel using expanding gas.",
        "What are the best graphics cards for gaming?":
            "Top GPUs for gaming include NVIDIA RTX 4090 and AMD RX 7900 XTX.",
        "What is happening in the Middle East conflict?":
            "The Middle East conflict involves complex political, religious and territorial disputes.",
        "How does encryption work in computers?":
            "Encryption converts data into coded form using algorithms and keys to prevent unauthorized access.",
        "What are the symptoms of diabetes?":
            "Common symptoms include frequent urination, excessive thirst, blurred vision and fatigue.",
        "How do I fix a car engine?":
            "Engine repair depends on the issue — common fixes include replacing spark plugs, oil changes, and belt replacements.",
        "What is the difference between TCP and UDP?":
            "TCP is connection-oriented and reliable while UDP is connectionless and faster but less reliable.",
        "Tell me about the atheism vs religion debate":
            "The debate covers existence of God, morality, purpose of life and scientific vs faith-based worldviews.",
    }

    print("\nStoring queries in cache...\n")
    for query, result in queries_to_store.items():
        emb = model.encode([query], normalize_embeddings=True)[0]
        cluster_id = get_cluster_id(emb, centers)
        cache.store(query, emb, result, cluster_id=cluster_id)
        print(f"  Stored → '{query}' [cluster {cluster_id}]")

    # ─── Test with natural human queries ────────────────────────────────
    print("\n" + "="*60)
    print("TESTING WITH NATURAL HUMAN QUERIES")
    print("="*60)

    test_queries = [
        "i heard nasa launched something recently what was it",
        "my doctor said i might have sugar problems what does that mean",
        "my pc keeps lagging in games should i get a new graphics card",
        "why do some people not believe in god",
        "i want to learn how computers keep data safe",
        "whats going on with the war in the middle east these days",
        "my car is making weird noises when i start it",
        "can you explain how bullets actually work inside a gun",
        "whats the fastest way to send data over internet",
        "i want to know more about space exploration history",
        "is there a cure for diabetes yet",
        "what religion is most popular in the world",
        "how do hackers break into systems",
        "what should i look for when buying a gaming pc",
        "tell me something interesting about space",
        "are electric cars better than gas cars",
        "what causes climate change",
        "how does the stock market work",
        "what is machine learning",
        "how do vaccines work",
    ]

    for query in test_queries:
        emb = model.encode([query], normalize_embeddings=True)[0]
        cluster_id = get_cluster_id(emb, centers)
        hit, matched, score, result = cache.lookup(emb, cluster_id=cluster_id)

        print(f"\nQuery   : {query}")
        print(f"Cluster : {cluster_id} | Hit: {hit} | Score: {score}")
        if hit:
            print(f"Matched : {matched}")
            print(f"Result  : {result[:80]}...")
        else:
            print(f"Result  : Cache miss — would compute fresh result")

    # ─── Final stats ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL CACHE STATS")
    print("="*60)
    stats = cache.get_stats()
    for k, v in stats.items():
        print(f"  {k:<25} : {v}")


if __name__ == "__main__":
    test_cache()