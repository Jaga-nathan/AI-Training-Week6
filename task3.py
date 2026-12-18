
import os
import time
import uuid

import faiss
import numpy as np

from qdrant_client import QdrantClient, models


# ==========================================
# PART 1: ANN AND HNSW EXPERIMENT
# ==========================================

print("\n========== FAISS ANN EXPERIMENT ==========")

np.random.seed(42)

TOTAL_VECTORS = 50000
DIMENSIONS = 384
QUERY_COUNT = 100
TOP_K = 10

# Create random vectors
database = np.random.random(
    (TOTAL_VECTORS, DIMENSIONS)
).astype("float32")

queries = np.random.random(
    (QUERY_COUNT, DIMENSIONS)
).astype("float32")

# Normalize vectors for cosine similarity
faiss.normalize_L2(database)
faiss.normalize_L2(queries)

# Exact search
exact_index = faiss.IndexFlatIP(DIMENSIONS)
exact_index.add(database)

start = time.perf_counter()

exact_distances, exact_results = exact_index.search(
    queries, TOP_K
)

exact_time = (time.perf_counter() - start) * 1000

# HNSW approximate search
hnsw_index = faiss.IndexHNSWFlat(
    DIMENSIONS, 32, faiss.METRIC_INNER_PRODUCT
)

hnsw_index.hnsw.efConstruction = 100
hnsw_index.hnsw.efSearch = 64

hnsw_index.add(database)

start = time.perf_counter()

hnsw_distances, hnsw_results = hnsw_index.search(
    queries, TOP_K
)

hnsw_time = (time.perf_counter() - start) * 1000

# Calculate recall@10
recall_values = []

for i in range(QUERY_COUNT):
    exact_set = set(exact_results[i])
    hnsw_set = set(hnsw_results[i])

    recall = len(exact_set.intersection(hnsw_set)) / TOP_K
    recall_values.append(recall)

average_recall = np.mean(recall_values)

print("Total vectors:", TOTAL_VECTORS)
print("Vector dimensions:", DIMENSIONS)
print("Exact search time: %.2f ms" % exact_time)
print("HNSW search time: %.2f ms" % hnsw_time)
print("Recall@10: %.4f" % average_recall)


# ==========================================
# PART 2: READ DOCUMENTS
# ==========================================

print("\n========== PREPARING DOCUMENT CHUNKS ==========")

DOCUMENT_FOLDER = "documents"

chunks = []

for filename in os.listdir(DOCUMENT_FOLDER):

    path = os.path.join(DOCUMENT_FOLDER, filename)
    extension = filename.split(".")[-1].lower()

    pages = []

    if extension == "pdf":
        import fitz

        pdf = fitz.open(path)

        for page_number, page in enumerate(pdf, start=1):
            pages.append((page_number, page.get_text()))

    elif extension == "docx":
        from docx import Document

        document = Document(path)
        text = "\n".join(p.text for p in document.paragraphs)
        pages.append((1, text))

    elif extension == "txt":
        with open(path, "r", encoding="utf-8") as file:
            pages.append((1, file.read()))

    else:
        continue

    for page_number, text in pages:

        # Simple character chunking for this storage demonstration
        start = 0
        chunk_index = 0

        while start < len(text):

            chunk_text = text[start:start + 512]

            if chunk_text.strip():

                chunks.append({
                    "id": str(uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        filename + "|" + str(page_number)
                        + "|" + str(chunk_index) + "|" + chunk_text
                    )),
                    "text": chunk_text,
                    "source": filename,
                    "page": page_number,
                    "doc_type": extension.upper(),
                    "section_heading": "General"
                })

            if start + 512 >= len(text):
                break

            start += 512 - 50
            chunk_index += 1

if not chunks:
    raise ValueError(
        "No chunks found. Add documents to the documents folder."
    )

print("Total document chunks:", len(chunks))


# ==========================================
# PART 3: CREATE QDRANT COLLECTION
# ==========================================

print("\n========== QDRANT COLLECTION ==========")

client = QdrantClient(":memory:")

COLLECTION_NAME = "week6_documents"

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE
    ),
    hnsw_config=models.HnswConfigDiff(
        m=16,
        ef_construct=100
    ),
    optimizers_config=models.OptimizersConfigDiff(
        indexing_threshold=1
    )
)

print("Collection created:", COLLECTION_NAME)

before = client.get_collection(COLLECTION_NAME)

print("Before indexing:")
print("Points:", before.points_count)
print("Indexed vectors:", before.indexed_vectors_count)


# ==========================================
# PART 4: CREATE PAYLOAD INDEXES
# ==========================================

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="doc_type",
    field_schema=models.PayloadSchemaType.KEYWORD
)

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="page",
    field_schema=models.PayloadSchemaType.INTEGER
)

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="source",
    field_schema=models.PayloadSchemaType.KEYWORD
)


# ==========================================
# PART 5: INSERT VECTORS
# ==========================================

print("\n========== INSERTING VECTORS ==========")

# Demonstration vectors: random vectors, not semantic embeddings
vectors = np.random.default_rng(42).random(
    (len(chunks), 384)
).astype("float32")

faiss.normalize_L2(vectors)

points = []

for i, chunk in enumerate(chunks):

    points.append(
        models.PointStruct(
            id=chunk["id"],
            vector=vectors[i].tolist(),
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "doc_type": chunk["doc_type"],
                "section_heading": chunk["section_heading"]
            }
        )
    )

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

after = client.get_collection(COLLECTION_NAME)

print("After indexing:")
print("Points:", after.points_count)
print("Indexed vectors:", after.indexed_vectors_count)
print("HNSW configuration:", after.config.hnsw_config)


# ==========================================
# PART 6: FILTERED SEARCH
# ==========================================

print("\n========== FILTERED SEARCH ==========")

query_vector = vectors[0].tolist()

# Search only PDF documents
pdf_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="doc_type",
            match=models.MatchValue(value="PDF")
        )
    ]
)

pdf_results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    query_filter=pdf_filter,
    limit=5
).points

print("\nPDF filtered search:")
print("Results:", len(pdf_results))

for result in pdf_results:
    print(
        result.payload["source"],
        "Page:", result.payload["page"]
    )


# Search documents where page >= 3
page_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="page",
            range=models.Range(gte=3)
        )
    ]
)

page_results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    query_filter=page_filter,
    limit=5
).points

print("\nPage >= 3 search:")
print("Results:", len(page_results))


# ==========================================
# PART 7: RE-UPSERT TEST
# ==========================================

print("\n========== RE-UPSERT TEST ==========")

count_before = client.get_collection(
    COLLECTION_NAME
).points_count

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

count_after = client.get_collection(
    COLLECTION_NAME
).points_count

print("Before re-upsert:", count_before)
print("After re-upsert:", count_after)

if count_before == count_after:
    print("SUCCESS: Re-upsert did not increase vector count.")
else:
    print("Vector count changed.")


# ==========================================
# PART 8: DELETE ONE SOURCE
# ==========================================

print("\n========== DELETE SOURCE ==========")

source_to_delete = chunks[0]["source"]

client.delete(
    collection_name=COLLECTION_NAME,
    points_selector=models.FilterSelector(
        filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(
                        value=source_to_delete
                    )
                )
            ]
        )
    ),
    wait=True
)

final_count = client.get_collection(
    COLLECTION_NAME
).points_count

print("Deleted source:", source_to_delete)
print("Remaining points:", final_count)

print("\n========== TASK 3 COMPLETED ==========")
