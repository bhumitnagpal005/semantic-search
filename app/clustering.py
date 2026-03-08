import numpy as np
import os
import pickle
import umap
import skfuzzy as fuzz
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EMBEDDINGS_PATH = "embeddings/embeddings.npy"
REDUCED_PATH = "embeddings/umap_reduced.npy"
SOFT_LABELS_PATH = "embeddings/soft_labels.npy"
CENTERS_PATH = "embeddings/fcm_centers.npy"


# ─── Step 1: Dimensionality Reduction ───────────────────────────────────────

def reduce_dimensions(embeddings, n_components=50, save_path=REDUCED_PATH):
    """
    Reduce 384-dim embeddings to 50 dims using UMAP.
    - 50 dims retains semantic structure better than 2D
    - Makes FCM faster and more stable
    """
    if os.path.exists(save_path):
        print("Loading existing UMAP reduction...")
        return np.load(save_path)

    print(f"Reducing {embeddings.shape} embeddings to {n_components} dims with UMAP...")
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.1,
        metric='cosine',
        random_state=42,
        verbose=True
    )
    reduced = reducer.fit_transform(embeddings)
    np.save(save_path, reduced)
    print(f"Saved reduced embeddings: {reduced.shape}")
    return reduced


# ─── Step 2: Run Fuzzy C-Means ───────────────────────────────────────────────

def run_fuzzy_clustering(reduced, n_clusters=15):
    """
    Run Fuzzy C-Means using skfuzzy.
    soft_labels[i] = probability distribution over clusters for doc i.
    Hard assignment would just be argmax — we intentionally avoid that.
    m=2 is the standard fuzziness coefficient.
    """
    if os.path.exists(SOFT_LABELS_PATH) and os.path.exists(CENTERS_PATH):
        print("Loading existing soft labels...")
        soft_labels = np.load(SOFT_LABELS_PATH)
        centers = np.load(CENTERS_PATH)
        return centers, soft_labels

    print(f"\nRunning Fuzzy C-Means with k={n_clusters}...")

    # skfuzzy expects shape (features, samples) — transpose
    data = reduced.T

    cntr, soft_labels_T, _, _, _, _, _ = fuzz.cluster.cmeans(
        data,
        c=n_clusters,
        m=2,
        error=1e-4,
        maxiter=150,
        seed=42
    )

    # Back to (n_docs, n_clusters)
    soft_labels = soft_labels_T.T

    np.save(SOFT_LABELS_PATH, soft_labels)
    np.save(CENTERS_PATH, cntr)

    print(f"Soft labels shape: {soft_labels.shape}")
    return cntr, soft_labels


# ─── Step 3: Analyze Clusters ────────────────────────────────────────────────

def analyze_clusters(docs, label_names, soft_labels, n_clusters):
    """
    For each cluster:
    - Show dominant categories
    - Show sample documents
    - Show boundary documents (max prob < 0.4 — genuinely uncertain)
    """
    from collections import Counter

    dominant_clusters = np.argmax(soft_labels, axis=1)
    max_probs = np.max(soft_labels, axis=1)

    print("\n" + "="*60)
    print("CLUSTER ANALYSIS")
    print("="*60)

    for cluster_id in range(n_clusters):
        cluster_mask = dominant_clusters == cluster_id
        cluster_docs = [docs[i] for i in range(len(docs)) if cluster_mask[i]]
        cluster_cats = [label_names[i] for i in range(len(docs)) if cluster_mask[i]]

        if not cluster_docs:
            continue

        cat_counts = Counter(cluster_cats).most_common(3)
        print(f"\nCluster {cluster_id} ({len(cluster_docs)} docs)")
        print(f"  Top categories : {cat_counts}")
        print(f"  Sample doc     : {cluster_docs[0][:150]}...")

    # Boundary documents
    print("\n" + "="*60)
    print("BOUNDARY DOCUMENTS (max prob < 0.4 — most uncertain)")
    print("="*60)
    boundary_indices = [i for i, p in enumerate(max_probs) if p < 0.4]
    print(f"Found {len(boundary_indices)} boundary documents")

    for idx in boundary_indices[:3]:
        print(f"\n  Doc {idx} [{label_names[idx]}]")
        print(f"  Probabilities : {np.round(soft_labels[idx], 3)}")
        print(f"  Text          : {docs[idx][:150]}...")

    return dominant_clusters, max_probs


# ─── Step 4: Visualize ───────────────────────────────────────────────────────

def visualize_clusters(embeddings, soft_labels):
    """
    2D UMAP visualization colored by dominant cluster.
    Saved as a PNG for analysis.
    """
    print("\nGenerating 2D UMAP for visualization...")
    reducer_2d = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric='cosine',
        random_state=42
    )
    coords = reducer_2d.fit_transform(embeddings)
    dominant = np.argmax(soft_labels, axis=1)

    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        coords[:, 0], coords[:, 1],
        c=dominant,
        cmap='tab20',
        s=1,
        alpha=0.5
    )
    plt.colorbar(scatter, label='Cluster')
    plt.title("2D UMAP — Fuzzy Cluster Assignments")
    os.makedirs("embeddings", exist_ok=True)
    plt.savefig("embeddings/cluster_viz.png", dpi=150)
    plt.close()
    print("Saved visualization to embeddings/cluster_viz.png")


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from app.data_loader import load_and_clean
    from app.embedder import load_embeddings

    # Load data and embeddings
    docs, labels, label_names = load_and_clean()
    embeddings = load_embeddings()

    # Step 1: Reduce to 50 dims
    reduced = reduce_dimensions(embeddings, n_components=50)

    # Step 2: Fuzzy clustering with k=15
    # k=15 chosen because 20 newsgroups have overlapping topics
    # (e.g. politics/guns, religion/atheism) so true semantic
    # clusters are fewer than labeled categories
    centers, soft_labels = run_fuzzy_clustering(reduced, n_clusters=15)

    # Step 3: Analyze clusters
    dominant_clusters, max_probs = analyze_clusters(
        docs, label_names, soft_labels, n_clusters=15
    )

    # Step 4: Visualize
    visualize_clusters(embeddings, soft_labels)

    print("\nPart 2 Complete! ✅")