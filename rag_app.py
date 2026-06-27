import sys
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def main():
    # 1. Initialize the embedding model
    print("Loading AI Embedding Model... Please wait.")
    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # 2. Define our knowledge database documents (Phase 1: Ingestion)
    documents = [
        "Data analysis involves inspecting, cleansing, and modeling data to discover useful information.",
        "PostgreSQL is an advanced, open-source relational database management system.",
        "A standard bicycle has two wheels, a frame, handlebars, and a chain drive mechanism.",
        "Baking a perfect chocolate cake requires flour, sugar, cocoa powder, and eggs.",
    ]

    # 3. Convert text library into vector coordinates
    print("Converting documents into vector embeddings...")
    document_embeddings = model.encode(documents)

    # 4. Initialize and build the FAISS Vector Database index
    dimension = document_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(document_embeddings).astype("float32"))

    print("\n" + "=" * 60)
    print(" 🚀 INTERACTIVE RAG PROMPT GENERATOR IS READY!")
    print(" Type 'exit' or 'quit' to close the program.")
    print("=" * 60 + "\n")

    # 5. Interactive loop to capture your custom queries live (Phase 2)
    while True:
        try:
            user_query = input("Ask a question: ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting search session. Goodbye!")
            break

        # Check for exit commands
        if user_query.strip().lower() in ["exit", "quit"]:
            print("Exiting search session. Goodbye!")
            break

        # Skip empty inputs
        if not user_query.strip():
            continue

        # Convert your input query into the same coordinate system
        query_embedding = model.encode([user_query])

        # Search the vector database for the single closest coordinate point (k=1)
        distances, indices = index.search(
            np.array(query_embedding).astype("float32"), k=1
        )

        # Extract the matching text document
        closest_match_idx = indices[0][0]
        retrieved_context = documents[closest_match_idx]
        distance_score = distances[0][0]

        # Construct the final augmented prompt block
        augmented_prompt = f"""
======================================================================
📦 LLM INPUT PAYLOAD (Ready to send to Gemini/OpenAI API)
======================================================================
You are a helpful assistant. Answer the user's question using ONLY the 
provided context block below. If the answer cannot be derived from the 
context, state that you do not know.

[REFERENCE CONTEXT]:
{retrieved_context}

[USER QUESTION]:
{user_query}

[INSTRUCTION]: 
Generate a concise response strictly using the facts above.
======================================================================
[Similarity Distance Score: {distance_score:.4f}]
"""
        print(augmented_prompt)

if __name__ == "__main__":
    main()