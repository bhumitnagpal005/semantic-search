from sentence_transformers import SentenceTransformer
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.data_loader import load_and_clean

# We use all-MiniLM-L6-v2 because:
# - 384-dim vectors (compact, fast)
# - Strong semantic quality for short-medium text
# - Runs well on CPU — no GPU needed for this task
MODEL_NAME = "all-MiniLM-L6-v2"

def get_embedder():
    print(f"Loading embedding model: {MODEL_NAME}")
    return SentenceTransformer(MODEL_NAME)

def generate_embeddings(docs, save_path="embeddings/embeddings.npy"):
    model = get_embedder()

    print(f"Generating embeddings for {len(docs)} documents...")
    embeddings = model.encode(
        docs,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True  # cosine similarity friendly
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, embeddings)
    print(f"Saved embeddings to {save_path}  shape: {embeddings.shape}")

    return embeddings

def load_embeddings(path="embeddings/embeddings.npy"):
    if not os.path.exists(path):
        raise FileNotFoundError("Embeddings not found. Run generate_embeddings() first.")
    return np.load(path)

if __name__ == "__main__":
    docs, _, _ = load_and_clean()
    generate_embeddings(docs)