# ==========================================
# RAG CHATBOT USING MARKDOWN FILES + OPENAI
# ==========================================

import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

import os



from openai import OpenAI
client = OpenAI()

# ------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------
PARENT_FOLDER_PATH = "UBL/UBL/data"   # <-- set your parent folder path
OPENAI_MODEL = "gpt-4o-mini"
TOP_K = 4


# ------------------------------------------
# 2. LOAD MARKDOWN FILES RECURSIVELY
# ------------------------------------------
def load_md_files(parent_folder):
    documents = []
    metadata = []

    for root, _, files in os.walk(parent_folder):
        for file in files:
            if file.endswith(".md"):
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()

                documents.append(text)
                metadata.append(file_path)

    return documents, metadata


docs, doc_sources = load_md_files(PARENT_FOLDER_PATH)

print(f"[INFO] Loaded {len(docs)} markdown files")

# ------------------------------------------
# 3. CREATE EMBEDDINGS
# ------------------------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

doc_embeddings = embedding_model.encode(
    docs,
    show_progress_bar=True
)

embedding_dim = doc_embeddings.shape[1]

# ------------------------------------------
# 4. BUILD FAISS INDEX
# ------------------------------------------
index = faiss.IndexFlatL2(embedding_dim)
index.add(np.array(doc_embeddings))

print("[INFO] FAISS index ready")

# ------------------------------------------
# 5. RETRIEVER
# ------------------------------------------
def retrieve_docs(query, k=TOP_K):
    query_embedding = embedding_model.encode([query])
    distances, indices = index.search(query_embedding, k)

    retrieved_texts = [docs[i] for i in indices[0]]
    retrieved_sources = [doc_sources[i] for i in indices[0]]

    return retrieved_texts, retrieved_sources

# ------------------------------------------
# 6. PROMPT BUILDER
# ------------------------------------------
def build_prompt(query, retrieved_docs):
    context = "\n\n---\n\n".join(retrieved_docs)

    prompt = f"""
You are a UBL Bank chatbot that answers questions ONLY using the provided context.
If the answer is not found in the context, then say I have no information about it."

Context:
{context}

Question:
{query}

Answer:
"""
    return prompt.strip()

# ------------------------------------------
# 7. OPENAI CALL
# ------------------------------------------
def call_openai(prompt):
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You are a factual RAG-based assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )
    return response.choices[0].message.content

# ------------------------------------------
# 8. CHAT LOOP (REAL-TIME)
# ------------------------------------------
def chat():
    print("\n RAG Chatbot is ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        retrieved_docs, sources = retrieve_docs(query)
        prompt = build_prompt(query, retrieved_docs)
        answer = call_openai(prompt)

        print("\nBot:", answer)
        


# ------------------------------------------
# 9. RUN CHATBOT
# ------------------------------------------
if __name__ == "__main__":
    chat()
