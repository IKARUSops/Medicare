import json
import csv
import ollama
import faiss
import numpy as np

# Load your intents JSON file
with open("intents.json", "r") as f:
    intents = json.load(f)

documents = []
for intent in intents["intents"]:
    text = f"Intent: {intent['tag']}\nPatterns: {'; '.join(intent['patterns'])}\nResponse: {' '.join(intent['responses'])}"
    documents.append(text)





EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
INDEX_FILE = 'faiss_index.index'
DOCS_FILE = 'faiss_docs.json'


JSON_FILE = './intents.json'

def load_chunks_from_json(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    chunks = []
    for intent in data["intents"]:
        tag = intent.get("tag", "")
        patterns = " | ".join(intent.get("patterns", []))
        response = " ".join(intent.get("responses", []))
        chunk = f"Intent: {tag} | Patterns: {patterns} | Response: {response}"
        chunks.append(chunk)

    return chunks



def normalize(vecs):
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def build_vector_db(chunks):
    embeddings = []
    for chunk in chunks:
        embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
        embeddings.append(embedding)

    embeddings = np.array(embeddings)
    embeddings = normalize(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])  # Cosine similarity
    index.add(embeddings)

    # ✅ Save FAISS index
    faiss.write_index(index, INDEX_FILE)

    # ✅ Save the documents (same order as embeddings)
    with open(DOCS_FILE, "w", encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print("✅ FAISS index and documents saved.")


if __name__ == '__main__':
    chunks = load_chunks_from_json(JSON_FILE)
    if not chunks:
        print("❌ No valid data found in CSV.")
    else:
        build_vector_db(chunks)

