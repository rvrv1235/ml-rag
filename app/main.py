import torch
import os

# FIX 1: Limit CPU threads immediately before importing sentence_transformers
# Set this to a low number (e.g., 2 or 4) to leave room for other containers
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
torch.set_num_threads(4)

import os, glob, json, time, uuid, requests
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# --- Configuration ---
EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
LLM_MODEL = "mistral" # Ensure this is pulled in Ollama
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
QDRANT_CLIENT = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"), port=6333)
COLLECTION_NAME = "movie_rag_2026"

def setup_collection():
    if QDRANT_CLIENT.collection_exists(COLLECTION_NAME):
        QDRANT_CLIENT.delete_collection(COLLECTION_NAME)
    QDRANT_CLIENT.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

def ingest_data():
    documents, payloads = [], []
    for file_path in glob.glob("/app/data/*.json"):
        with open(file_path, 'r') as f:
            data = json.load(f)
            items = data if isinstance(data, list) else [data]
            for item in items:
                # Format entire payload for better context
                context_str = ". ".join([f"{k}: {v}" for k, v in item.items()])
                documents.append(context_str)
                payloads.append(item)

    if documents:
        vectors = EMBED_MODEL.encode(documents)
        points = [PointStruct(id=str(uuid.uuid4()), vector=v.tolist(), payload=p)
                  for v, p in zip(vectors, payloads)]
        QDRANT_CLIENT.upload_points(COLLECTION_NAME, points)
        print(f"Ingested {len(points)} items.")

def ask_rag(question):
    # 1. Retrieval: Get top 3 relevant context chunks
    query_vec = EMBED_MODEL.encode(question).tolist()
    search_results = QDRANT_CLIENT.query_points(COLLECTION_NAME, query=query_vec, limit=3).points

    context = "\n".join([str(hit.payload) for hit in search_results])

    # 2. Augmentation & Generation: Build the prompt
    prompt = f"""
    Use the following movie data to answer the user's question.
    If the data doesn't contain the answer, say you don't know.
    
    CONTEXT:
    {context}
    
    USER QUESTION: {question}
    ANSWER:
    """

    # 3. Call local LLM via Ollama
    response = requests.post(f"{OLLAMA_URL}/api/generate",
                             json={"model": LLM_MODEL, "prompt": prompt, "stream": False})
    return response.json().get("response")

if __name__ == "__main__":
    print("Initializing RAG System...")
    setup_collection()
    ingest_data()

    # Example Query
    #query = "What happened in the Great Train Robbery movie from the early 1900s?"
    query = "summarize all the train robbery movies?"
    print(f"\nQuery: {query}")
    print(f"Response: {ask_rag(query)}")
