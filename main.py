
from sentence_transformers import SentenceTransformer

print("Loading local embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The car is driving on the road.",
    "An automobile is moving along the highway."
]

embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)

print("Model loaded successfully!")
