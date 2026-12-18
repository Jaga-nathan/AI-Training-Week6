
import os
import fitz

from docx import Document
from io import BytesIO

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENT_FOLDER = "documents"

# Replace these examples with questions from your own documents.
# Expected source must match the actual filename.
# Expected page must match the actual page number.
EVALUATION_QUERIES = [
    {"query": "Question 1 from my documents", "source": "document1.pdf", "page": 1},
    {"query": "Question 2 from my documents", "source": "document1.pdf", "page": 2},
    {"query": "Question 3 from my documents", "source": "document2.pdf", "page": 1},
    {"query": "Question 4 from my documents", "source": "document2.pdf", "page": 2},
    {"query": "Question 5 from my documents", "source": "document3.docx", "page": 1},
    {"query": "Question 6 from my documents", "source": "document3.docx", "page": 1},
    {"query": "Question 7 from my documents", "source": "document4.txt", "page": 1},
    {"query": "Question 8 from my documents", "source": "document4.txt", "page": 1},
    {"query": "Question 9 from my documents", "source": "document5.txt", "page": 1},
    {"query": "Question 10 from my documents", "source": "document5.txt", "page": 1},
    {"query": "Question 11 from my documents", "source": "document1.pdf", "page": 3},
    {"query": "Question 12 from my documents", "source": "document2.pdf", "page": 3},
    {"query": "Question 13 from my documents", "source": "document1.pdf", "page": 4},
    {"query": "Question 14 from my documents", "source": "document2.pdf", "page": 4},
    {"query": "Question 15 from my documents", "source": "document3.docx", "page": 1}
]

def read_documents():

    documents = []

    for filename in os.listdir(DOCUMENT_FOLDER):

        path = os.path.join(DOCUMENT_FOLDER, filename)
        extension = filename.rsplit(".", 1)[-1].lower()

        if extension == "pdf":

            pdf = fitz.open(path)

            for page_number, page in enumerate(pdf, start=1):

                documents.append({
                    "source": filename,
                    "page": page_number,
                    "text": page.get_text()
                })

        elif extension == "docx":

            doc = Document(path)

            text = "\n".join(
                paragraph.text for paragraph in doc.paragraphs
            )

            documents.append({
                "source": filename,
                "page": 1,
                "text": text
            })

        elif extension == "txt":

            with open(path, "r", encoding="utf-8") as file:
                text = file.read()

            documents.append({
                "source": filename,
                "page": 1,
                "text": text
            })

    return documents

def evaluate_configuration(model, documents, chunk_size, overlap):

    client = QdrantClient(":memory:")

    collection_name = "evaluation"

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )

    points = []

    for document in documents:

        chunks = splitter.split_text(document["text"])

        for index, chunk in enumerate(chunks):

            if not chunk.strip():
                continue

            vector = list(model.embed([chunk]))[0].tolist()

            points.append(
                models.PointStruct(
                    id=len(points) + 1,
                    vector=vector,
                    payload={
                        "source": document["source"],
                        "page": document["page"],
                        "text": chunk
                    }
                )
            )

    if points:

        client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True
        )

    hit1 = 0
    hit3 = 0
    hit5 = 0
    reciprocal_rank_total = 0

    for item in EVALUATION_QUERIES:

        query_vector = list(
            model.embed([item["query"]])
        )[0].tolist()

        results = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=5
        ).points

        relevant_rank = None

        for rank, result in enumerate(results, start=1):

            if (
                result.payload["source"] == item["source"]
                and result.payload["page"] == item["page"]
            ):

                if relevant_rank is None:
                    relevant_rank = rank

        if relevant_rank is not None:

            if relevant_rank <= 1:
                hit1 += 1

            if relevant_rank <= 3:
                hit3 += 1

            if relevant_rank <= 5:
                hit5 += 1

            reciprocal_rank_total += 1 / relevant_rank

    total = len(EVALUATION_QUERIES)

    metrics = {
        "Hit@1": hit1 / total,
        "Hit@3": hit3 / total,
        "Hit@5": hit5 / total,
        "MRR": reciprocal_rank_total / total
    }

    client.close()

    return metrics

print("Loading embedding model...")

model = TextEmbedding(
    "sentence-transformers/all-MiniLM-L6-v2"
)

documents = read_documents()

if not documents:
    raise ValueError("No documents found.")

if len(EVALUATION_QUERIES) != 15:
    raise ValueError("Exactly 15 evaluation queries are required.")

print("\n========== CONFIGURATION A ==========")

config_a = evaluate_configuration(
    model, documents, 256, 25
)

print(config_a)

print("\n========== CONFIGURATION B ==========")

config_b = evaluate_configuration(
    model, documents, 512, 50
)

print(config_b)

print("\n========== COMPARISON ==========")

print("Metric       Config A       Config B")

for metric in ["Hit@1", "Hit@3", "Hit@5", "MRR"]:

    print(
        metric,
        "       ",
        round(config_a[metric], 3),
        "          ",
        round(config_b[metric], 3)
    )

if config_b["MRR"] > config_a["MRR"]:
    print("\nConfiguration B performed better based on MRR.")
elif config_a["MRR"] > config_b["MRR"]:
    print("\nConfiguration A performed better based on MRR.")
else:
    print("\nBoth configurations have the same MRR.")