- The entire stack runs on your machine; no data leaves the Docker network.
- Embedding handles semantic search, while the LLM handles reasoning and natural language generation.
- Instead of passing raw text, the script passes formatted JSON strings, allowing the LLM to understand field relationships like year vs. title.

Setup Instructions:
- Dockerfile must be placed inside the app/ folder. This configuration ensures the Hugging Face model (all-MiniLM-L6-v2) is pre-downloaded into the image, so the container starts instantly without waiting for a 100MB+ download every time.
- Pull the LLM: Before running the app, you must pull the model into Ollama.
  
  - docker compose up -d ollama
  - docker exec -it ollama ollama pull mistral
  - docker exec -it ml-rag-ollama-1 ollama list (verify the model is ready)
  - build: docker compose up --build
  - docker compose build app (optional)
- Start the full stack with docker compose up --build . 

**Pipeline:**
Step 1: Ingestion (Preparing the Brain)
Before you ask a question, the ingest_data() function builds a searchable database.
1. Serialization: The code reads your JSON files and flattens every field (Title, Year, Extract) into a single descriptive string. This ensures the embedding model sees the relationship between all movie details.
2. Embedding Generation: The all-MiniLM-L6-v2 model converts these strings into 384-dimensional vectors (mathematical snapshots of the text's meaning).
3. Vector Storage: These vectors, along with the original JSON "payload," are sent to the Qdrant Vector DB. Qdrant maps these vectors in a multi-dimensional space where similar meanings sit close to each other.

Step 2: Retrieval (The "Search" Phase)
When you call ask_rag("What happened in the Great Train Robbery..."), the system doesn't go to the LLM yet.
1. Query Embedding: The EMBED_MODEL turns your question into the same 384-dimensional vector format.
2. Semantic Search: Qdrant compares your query vector against all stored movie vectors using Cosine Similarity.
3. Context Extraction: It finds the top 3 most "mathematically similar" movies (the limit=3 in your code) and pulls their raw JSON payloads.

Step 3: Augmentation (The "Prompt" Phase)
The code now combines your specific question with the data found in Step 2 to create a Structured Prompt.
- It formats a large block of text that essentially says: "Hey Mistral, here are three movie records I found. Based ONLY on these records, answer this specific question."
- This "augments" the LLM’s knowledge, preventing it from "hallucinating" or making up details not in your JSON.

Step 4: Generation (The "LLM" Phase)
The system finally communicates with the Ollama Server.
1. Request: Your script sends the Structured Prompt to Ollama via a REST API call (requests.post).
2. Mistral Processing: Inside the Ollama container, the Mistral model (the "LLM") reads the prompt. It uses its language logic to extract the relevant "Extract" or "Year" info from the provided context and formats it into a natural sentence.
3. Local Inference: Because Mistral is running locally in your Docker network, it processes the text on your CPU/GPU without sending data to the internet.
4. Response: Ollama sends the finished text back to your Python script, which prints it to your terminal.

Summary of Component Roles
- Embeddings (all-MiniLM): The "Librarian" that indexes and finds the right books.
- Qdrant: The "Bookshelf" that stores and organizes vectors.
- Ollama Server: The "Infrastructure" that hosts and manages the LLM.
- Mistral: The "Researcher" that reads the found books and writes a summarized answer.