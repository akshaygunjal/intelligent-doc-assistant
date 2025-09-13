from sentence_transformers import SentenceTransformer

# Free & fast embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "AI is the simulation of human intelligence.",
    "Cats are beautiful animals."
]

embeddings = model.encode(sentences)

print(f"Embedding shape: {embeddings.shape}")
print("First embedding snippet:", embeddings[0][:5])  # first 5 values
