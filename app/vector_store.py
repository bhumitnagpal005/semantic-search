import chromadb
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.data_loader import load_and_clean
from app.embedder import load_embeddings

CHROMA_PATH = "./embeddings/chroma_db"

def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name="newsgroups",
        metadata={"hnsw:space": "cosine"}
    )
    return collection

def build_vector_store(docs, embeddings, labels, label_names):
    collection = get_collection()

    ids = [f"doc_{i}" for i in range(len(docs))]
    metadatas = [
        {"label": labels[i], "category": label_names[i]}
        for i in range(len(docs))
    ]

    print(f"Inserting {len(docs)} documents into ChromaDB...")

    batch_size = 500
    for start in range(0, len(docs), batch_size):
        end = min(start + batch_size, len(docs))
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=docs[start:end],
            metadatas=metadatas[start:end]
        )
        print(f"  Inserted {end}/{len(docs)}")

    print(f"Done! Total in DB: {collection.count()}")
    return collection

def query_vector_store(query_embedding, n_results=5):
    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results
    )
    return results

if __name__ == "__main__":
    docs, labels, label_names = load_and_clean()
    embeddings = load_embeddings()
    build_vector_store(docs, embeddings, labels, label_names)