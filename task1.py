
import os
import time
import numpy as np

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.cluster import KMeans

# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
API_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# ==========================================
# 2. SAMPLE SENTENCES (10 SENTENCES)
# ==========================================

sentences = [
    "The car is driving on the road.",
    "An automobile is moving along the highway.",
    "The bus transports passengers to the city.",
    "The train travels between two stations.",
    "I enjoy cooking delicious food.",
    "The chef prepares tasty meals in the kitchen.",
    "Fresh vegetables are used to make healthy dishes.",
    "I transfer money using online banking.",
    "Customers can check their bank account balance.",
    "Digital payments make financial transactions easier."
]

# ==========================================
# 3. LOCAL EMBEDDINGS
# ==========================================

print("\n========== LOCAL EMBEDDINGS ==========")

start_time = time.time()

local_model = SentenceTransformer("all-MiniLM-L6-v2")

local_embeddings = local_model.encode(sentences)

local_time = time.time() - start_time

print("Local model: all-MiniLM-L6-v2")
print("Number of sentences:", len(sentences))
print("Embedding dimensions:", local_embeddings.shape)
print("Time taken:", round(local_time, 4), "seconds")

# ==========================================
# 4. API EMBEDDINGS
# ==========================================

print("\n========== API EMBEDDINGS ==========")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in .env file")

client = OpenAI(api_key=API_KEY)

start_time = time.time()

api_response = client.embeddings.create(
    model=API_MODEL,
    input=sentences
)

api_embeddings = np.array([
    item.embedding for item in api_response.data
])

api_time = time.time() - start_time

print("API model:", API_MODEL)
print("Number of sentences:", len(sentences))
print("Embedding dimensions:", api_embeddings.shape)
print("Time taken:", round(api_time, 4), "seconds")

print("\n========== TIME COMPARISON ==========")
print("Local model time:", round(local_time, 4), "seconds")
print("API model time:", round(api_time, 4), "seconds")

# ==========================================
# 5. MANUAL COSINE SIMILARITY
# ==========================================

def cosine_similarity(a, b):

    a = np.array(a)
    b = np.array(b)

    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)

print("\n========== COSINE SIMILARITY TESTS ==========")

print("[1,2,3] vs [2,4,6] ->",
      round(cosine_similarity([1,2,3], [2,4,6]), 4))

print("[1,0] vs [0,1] ->",
      round(cosine_similarity([1,0], [0,1]), 4))

print("[1,0] vs [-1,0] ->",
      round(cosine_similarity([1,0], [-1,0]), 4))

# Compare with Scikit-learn

print("\n========== SCIKIT-LEARN COMPARISON ==========")

a = np.array([[1, 2, 3]])
b = np.array([[2, 4, 6]])

sklearn_result = sklearn_cosine(a, b)[0][0]

print("Manual result:", cosine_similarity([1,2,3], [2,4,6]))
print("Scikit-learn result:", sklearn_result)

# ==========================================
# 6. SIMILARITY MATRIX
# ==========================================

print("\n========== SIMILARITY MATRIX ==========")

similarity_matrix = sklearn_cosine(local_embeddings)

print(np.round(similarity_matrix, 2))

# ==========================================
# 7. TOP 3 MOST SIMILAR PAIRS
# ==========================================

print("\n========== TOP 3 SIMILAR PAIRS ==========")

pairs = []

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):

        score = similarity_matrix[i][j]

        pairs.append((score, i, j))

pairs.sort(reverse=True)

for score, i, j in pairs[:3]:

    print("\nSentence 1:", sentences[i])
    print("Sentence 2:", sentences[j])
    print("Similarity:", round(score, 4))

# ==========================================
# 8. SEMANTIC SEARCH (3 QUERIES)
# ==========================================

print("\n========== SEMANTIC SEARCH ==========")

queries = [
    "How can I travel from one place to another?",
    "How do people prepare healthy meals?",
    "How can I send money electronically?"
]

for query in queries:

    query_embedding = local_model.encode([query])

    scores = sklearn_cosine(
        query_embedding,
        local_embeddings
    )[0]

    best_index = np.argmax(scores)

    print("\nQuery:", query)
    print("Best matching sentence:", sentences[best_index])
    print("Similarity:", round(scores[best_index], 4))

# ==========================================
# 9. DUPLICATE DETECTION
# ==========================================

print("\n========== DUPLICATE DETECTION ==========")

threshold = 0.70

for score, i, j in pairs:

    if score >= threshold:

        print("\nPossible duplicate detected:")
        print("Sentence 1:", sentences[i])
        print("Sentence 2:", sentences[j])
        print("Similarity:", round(score, 4))

# ==========================================
# 10. K-MEANS CLUSTERING
# ==========================================

print("\n========== K-MEANS CLUSTERING ==========")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(local_embeddings)

cluster_names = {
    0: "Transportation",
    1: "Food and Cooking",
    2: "Banking and Payments"
}

# Determine cluster names using the sentences
# and their keywords.

for cluster_id in range(3):

    cluster_sentences = [
        sentences[i]
        for i in range(len(sentences))
        if cluster_labels[i] == cluster_id
    ]

    text = " ".join(cluster_sentences).lower()

    if any(word in text for word in ["car", "bus", "train", "automobile", "road"]):
        name = "Transportation"

    elif any(word in text for word in ["food", "chef", "cooking", "vegetables", "meals"]):
        name = "Food and Cooking"

    else:
        name = "Banking and Payments"

    print("\nCluster:", cluster_id, "-", name)

    for sentence in cluster_sentences:
        print("-", sentence)

# ==========================================
# 11. NO COMMON WORDS BUT HIGH SIMILARITY
# ==========================================

print("\n========== SEMANTIC SIMILARITY EXAMPLE ==========")

sentence_a = "The automobile stopped beside the highway."
sentence_b = "The car came to a halt near the road."

embedding_a = local_model.encode([sentence_a])
embedding_b = local_model.encode([sentence_b])

score = cosine_similarity(
    embedding_a[0],
    embedding_b[0]
)

print("Sentence 1:", sentence_a)
print("Sentence 2:", sentence_b)
print("Similarity:", round(score, 4))

print("\nThese sentences express similar meanings")
print("even though they use different words.")

# ==========================================
# 12. LOCAL MODEL VS API MODEL
# ==========================================

print("\n========== MODEL SELECTION ==========")

print("1. Local models are suitable when data privacy is important.")
print("2. Local models can work without internet after downloading.")
print("3. API models are easy to integrate and require less local setup.")
print("4. API models may have usage costs and require internet access.")

print("\n========== TASK 1 COMPLETED ==========")