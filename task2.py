
import os
import re
import uuid
import hashlib
from datetime import date

import fitz
import tiktoken
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DOCUMENT_FOLDER = "documents"
TOKENIZER = tiktoken.get_encoding("cl100k_base")

CHUNK_SIZE = 512
OVERLAP = 50


# -----------------------------------------
# 1. Read PDF, DOCX and TXT documents
# -----------------------------------------

def read_document(file_path):
    extension = os.path.splitext(file_path)[1].lower()
    pages = []

    if extension == ".pdf":
        pdf = fitz.open(file_path)

        for page_number, page in enumerate(pdf, start=1):
            pages.append({
                "page": page_number,
                "text": page.get_text()
            })

    elif extension == ".docx":
        document = Document(file_path)
        text = "\n".join(p.text for p in document.paragraphs)

        pages.append({
            "page": 1,
            "text": text
        })

    elif extension == ".txt":
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        pages.append({
            "page": 1,
            "text": text
        })

    return pages


# -----------------------------------------
# 2. Read all five or more documents
# -----------------------------------------

documents = []

for filename in os.listdir(DOCUMENT_FOLDER):
    path = os.path.join(DOCUMENT_FOLDER, filename)

    if filename.lower().endswith((".pdf", ".docx", ".txt")):
        pages = read_document(path)

        for page in pages:
            documents.append({
                "source": filename,
                "page": page["page"],
                "text": page["text"],
                "doc_type": filename.split(".")[-1].lower()
            })

if len(set(d["source"] for d in documents)) < 5:
    raise ValueError("Please add at least five documents.")


# -----------------------------------------
# 3. Token-based chunking
# -----------------------------------------

def fixed_chunk(text, size=512, overlap=50):
    tokens = TOKENIZER.encode(text)
    chunks = []

    start = 0

    while start < len(tokens):
        end = min(start + size, len(tokens))
        chunk = TOKENIZER.decode(tokens[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end == len(tokens):
            break

        start = end - overlap

    return chunks


# -----------------------------------------
# 4. Sentence-based chunking
# -----------------------------------------

def sentence_chunk(text, max_words=100):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks = []
    current = []

    for sentence in sentences:
        if not sentence:
            continue

        if len(" ".join(current + [sentence]).split()) > max_words:
            if current:
                chunks.append(" ".join(current))

            current = [sentence]
        else:
            current.append(sentence)

    if current:
        chunks.append(" ".join(current))

    return chunks


# -----------------------------------------
# 5. Recursive character chunking
# -----------------------------------------

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""]
)


# -----------------------------------------
# 6. Metadata and stable IDs
# -----------------------------------------

def create_chunk(text, source, page, index, doc_type):
    heading = "General"

    for line in text.splitlines():
        if line.strip().startswith("#"):
            heading = line.strip("# ").strip()
            break

    metadata = {
        "source": source,
        "page": page,
        "section_heading": heading,
        "created_date": str(date.today()),
        "chunk_index": index,
        "doc_type": doc_type
    }

    unique_text = (
        source + "|" + str(page) + "|" + str(index) + "|" + text
    )

    chunk_id = str(
        uuid.uuid5(uuid.NAMESPACE_URL, unique_text)
    )

    return {
        "id": chunk_id,
        "text": text,
        "metadata": metadata
    }


def describe_chunk(chunk):
    metadata = chunk["metadata"]

    return (
        f"Source: {metadata['source']}, "
        f"Page: {metadata['page']}, "
        f"Section: {metadata['section_heading']}, "
        f"Chunk: {metadata['chunk_index']}"
    )


# -----------------------------------------
# 7. Create chunks using three strategies
# -----------------------------------------

fixed_chunks = []
sentence_chunks = []
recursive_chunks = []

for document in documents:
    source = document["source"]
    page = document["page"]
    text = document["text"]
    doc_type = document["doc_type"]

    fixed = fixed_chunk(text, 512, 50)
    sentences = sentence_chunk(text)

    recursive = recursive_splitter.split_text(text)

    for index, chunk_text in enumerate(fixed):
        fixed_chunks.append(
            create_chunk(chunk_text, source, page, index, doc_type)
        )

    for index, chunk_text in enumerate(sentences):
        sentence_chunks.append(
            create_chunk(chunk_text, source, page, index, doc_type)
        )

    for index, chunk_text in enumerate(recursive):
        recursive_chunks.append(
            create_chunk(chunk_text, source, page, index, doc_type)
        )


# -----------------------------------------
# 8. Compare chunk counts
# -----------------------------------------

print("\n========== CHUNK COMPARISON ==========")

print("Fixed 512/50:", len(fixed_chunks))
print("Sentence based:", len(sentence_chunks))
print("Recursive 512/50:", len(recursive_chunks))


# -----------------------------------------
# 9. Demonstrate sentence cut in half
# -----------------------------------------

sample_text = (
    "Artificial intelligence is changing the world. "
    "Machine learning helps computers learn from data. "
    "Natural language processing helps computers understand text."
)

small_chunks = fixed_chunk(sample_text, size=8, overlap=0)

print("\n========== SENTENCE CUT DEMO ==========")

for index, chunk in enumerate(small_chunks):
    print(index + 1, ":", chunk)


# -----------------------------------------
# 10. Experiment with chunk sizes
# -----------------------------------------

questions = [
    "What is artificial intelligence?",
    "What is machine learning?",
    "What is deep learning?",
    "What is natural language processing?",
    "What is data science?",
    "What is computer vision?",
    "What is a neural network?",
    "What is cloud computing?",
    "What is cybersecurity?",
    "What is a database?"
]

sizes = [128, 256, 512, 1024]

print("\n========== CHUNK SIZE EXPERIMENT ==========")

for size in sizes:
    all_chunks = []

    for document in documents:
        chunks = fixed_chunk(document["text"], size, 50)

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": document["source"],
                "page": document["page"]
            })

    # Simple keyword retrieval baseline.
    hits = 0

    for question in questions:
        keywords = [
            word.lower().strip("?.")
            for word in question.split()
            if len(word) > 3
        ]

        if any(
            all(keyword in item["text"].lower() for keyword in keywords)
            for item in all_chunks
        ):
            hits += 1

    hit_rate = hits / len(questions) * 100

    print(
        f"Chunk size: {size} | "
        f"Hits: {hits}/10 | "
        f"Hit rate: {hit_rate:.1f}%"
    )


# -----------------------------------------
# 11. Citation example
# -----------------------------------------

print("\n========== CITATION EXAMPLE ==========")

if fixed_chunks:
    print(describe_chunk(fixed_chunks[0]))


# -----------------------------------------
# 12. Stable IDs and incremental indexing
# -----------------------------------------

vector_store = {}


def index_chunks(chunks):
    replaced = 0

    for chunk in chunks:
        chunk_id = chunk["id"]

        if chunk_id not in vector_store:
            vector_store[chunk_id] = chunk
            replaced += 1
        else:
            vector_store[chunk_id] = chunk

    return replaced


print("\n========== STABLE ID TEST ==========")

run1 = index_chunks(fixed_chunks)
print("Run 1:", len(vector_store), "points")

run2 = index_chunks(fixed_chunks)
print("Run 2:", len(vector_store), "points")
print("New points in Run 2:", run2)


# -----------------------------------------
# 13. Change one paragraph
# -----------------------------------------

edited_documents = [dict(d) for d in documents]

if edited_documents:
    edited_documents[0] = dict(edited_documents[0])

    edited_documents[0]["text"] += (
        "\n\nNew paragraph: Incremental indexing updates "
        "only chunks whose content has changed."
    )

edited_chunks = []

for document in edited_documents:
    chunks = fixed_chunk(document["text"], 512, 50)

    for index, chunk_text in enumerate(chunks):
        edited_chunks.append(
            create_chunk(
                chunk_text,
                document["source"],
                document["page"],
                index,
                document["doc_type"]
            )
        )

old_ids = set(vector_store.keys())
new_ids = {chunk["id"] for chunk in edited_chunks}

changed_ids = old_ids.symmetric_difference(new_ids)

run3 = index_chunks(edited_chunks)

print("\n========== INCREMENTAL RE-INDEXING ==========")
print("Run 3:", len(vector_store), "points")
print("Changed chunk IDs:", len(changed_ids))
print("Replaced or added chunks:", run3)
