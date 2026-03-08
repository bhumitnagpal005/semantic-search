import numpy as np
from datetime import datetime


class SemanticCache:
    """
    A semantic cache that recognizes similar queries even if phrased differently.
    
    Design decisions:
    - Cache is partitioned by cluster_id so lookup is O(cluster_size) not O(total)
    - Similarity is cosine distance (embeddings are already normalized)
    - threshold is the ONE tunable value — explored in detail below
    """

    def __init__(self, similarity_threshold=0.85):
        """
        similarity_threshold: float between 0 and 1
        - 0.70 → aggressive caching, may return loosely related results
        - 0.85 → balanced, recommended default
        - 0.95 → conservative, almost only exact matches
        """
        self.threshold = similarity_threshold

        # Partitioned cache: { cluster_id: [ {entry}, ... ] }
        # Storing by cluster avoids scanning the entire cache on every lookup
        self.cache = {}

        # Stats
        self.hit_count = 0
        self.miss_count = 0

    # ─── Core Operations ────────────────────────────────────────────────────

    def _cosine_similarity(self, vec_a, vec_b):
        """
        Cosine similarity between two vectors.
        Since embeddings are L2-normalized, this is just the dot product.
        """
        return float(np.dot(vec_a, vec_b))

    def lookup(self, query_embedding, cluster_id):
        """
        Search cache for a similar query within the same cluster.
        
        Returns:
            (hit, matched_query, similarity_score, result)
        """
        if cluster_id not in self.cache:
            self.miss_count += 1
            return False, None, 0.0, None

        best_score = 0.0
        best_entry = None

        # Only scan entries in the same cluster — this is the efficiency win
        for entry in self.cache[cluster_id]:
            score = self._cosine_similarity(query_embedding, entry["embedding"])
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_score >= self.threshold:
            self.hit_count += 1
            best_entry["hit_count"] += 1
            best_entry["last_accessed"] = datetime.utcnow().isoformat()
            return True, best_entry["query"], round(best_score, 4), best_entry["result"]

        self.miss_count += 1
        return False, None, round(best_score, 4), None

    def store(self, query_text, query_embedding, result, cluster_id):
        """
        Store a new query+result in the cache under its cluster.
        """
        if cluster_id not in self.cache:
            self.cache[cluster_id] = []

        entry = {
            "query": query_text,
            "embedding": np.array(query_embedding),
            "result": result,
            "cluster_id": cluster_id,
            "stored_at": datetime.utcnow().isoformat(),
            "last_accessed": datetime.utcnow().isoformat(),
            "hit_count": 0
        }
        self.cache[cluster_id].append(entry)

    def flush(self):
        """Clear all cache entries and reset stats."""
        self.cache = {}
        self.hit_count = 0
        self.miss_count = 0

    # ─── Stats ──────────────────────────────────────────────────────────────

    def get_stats(self):
        total_entries = sum(len(v) for v in self.cache.values())
        total_queries = self.hit_count + self.miss_count
        hit_rate = round(self.hit_count / total_queries, 4) if total_queries > 0 else 0.0

        return {
            "total_entries": total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate,
            "threshold": self.threshold,
            "clusters_in_cache": list(self.cache.keys())
        }

    # ─── Threshold Exploration ───────────────────────────────────────────────

    def explore_threshold(self, test_queries, embedder, get_cluster_fn):
        """
        Explore how different threshold values affect cache behaviour.
        
        This is the key analysis the assignment asks for:
        - Low threshold  → high hit rate, lower precision
        - High threshold → low hit rate, higher precision
        
        The interesting question is what each value REVEALS about the system.
        """
        thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
        results = []

        print("\n" + "="*55)
        print("THRESHOLD EXPLORATION")
        print("="*55)
        print(f"{'Threshold':<12} {'Hits':<8} {'Misses':<8} {'Hit Rate':<10}")
        print("-"*55)

        for t in thresholds:
            # Fresh cache for each threshold
            test_cache = SemanticCache(similarity_threshold=t)

            for query_text, query_emb, cluster_id in test_queries:
                hit, _, _, _ = test_cache.lookup(query_emb, cluster_id)
                if not hit:
                    # Simulate a result
                    test_cache.store(query_text, query_emb, f"result_for_{query_text}", cluster_id)

            stats = test_cache.get_stats()
            results.append((t, stats))
            print(f"{t:<12} {stats['hit_count']:<8} {stats['miss_count']:<8} {stats['hit_rate']:<10}")

        print("="*55)
        print("\nKey insight:")
        print("  t=0.70 → Aggressive: catches paraphrases but risks false hits")
        print("  t=0.85 → Balanced: good precision/recall tradeoff")
        print("  t=0.95 → Conservative: near-exact matches only")
        return results
        