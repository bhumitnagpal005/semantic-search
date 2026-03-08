import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.vector_store import query_vector_store


def retrieve(query_embedding, n_results=3):
    """
    Query ChromaDB and return top matching documents.
    This is called only on a cache miss.
    """
    results = query_vector_store(query_embedding, n_results=n_results)

    if not results or not results['documents'][0]:
        return "No results found."

    # Format top results into a readable response
    output = []
    for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
        output.append(
            f"[{i+1}] Category: {meta['category']}\n{doc[:300]}"
        )

    return "\n\n".join(output)