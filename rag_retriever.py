import json
import ollama
import faiss
import numpy as np

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
def normalize(vecs):
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

# Load FAISS index and documents
def retrieve(query):
    # Load FAISS 
    index = faiss.read_index("faiss_index.index")
    with open("faiss_docs.json", encoding='utf-8') as f:
        docs = json.load(f)

    # Query

    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
    query_embedding = normalize(np.array([query_embedding]))

    # FAISS Search
    D, I = index.search(query_embedding, k=3)
    context = [docs[idx] for idx in I[0]]
    print(D)
    return context

if __name__ == "__main__":
    query = input("Enter your query: ")
    context = retrieve(query)
    print("Context:", context)
