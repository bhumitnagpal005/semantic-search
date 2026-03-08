import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.data_loader import load_and_clean
from app.embedder import get_embedder, load_embeddings
from app.vector_store import query_vector_store

docs, labels, label_names = load_and_clean()
embeddings = load_embeddings()
model = get_embedder()

test_query = "NASA space shuttle mission launch"
query_vec = model.encode([test_query], normalize_embeddings=True)[0]
results = query_vector_store(query_vec, n_results=3)

print(f"\nQuery: {test_query}\n")
for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
    print(f"Result {i+1} [{meta['category']}]:")
    print(f"  {doc[:200]}\n")