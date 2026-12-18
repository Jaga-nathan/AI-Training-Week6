
import os
import uuid
from io import BytesIO
from contextlib import asynccontextmanager

import fitz
from docx import Document
from fastapi import FastAPI, UploadFile, File, Header, HTTPException, Depends
from pydantic import BaseModel, Field
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from langchain_text_splitters import RecursiveCharacterTextSplitter


API_KEY = os.getenv("SEARCH_API_KEY", "week6-secret-key")
COLLECTION = "week6_documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50
)


# ======================================
# APPLICATION SETUP
# ======================================

def create_app(model=None, client=None):

    @asynccontextmanager
    async def lifespan(application):

        if application.state.model is None:
            print("Loading embedding model...")
            application.state.model = TextEmbedding(MODEL_NAME)

        if application.state.client is None:
            print("Creating Qdrant database...")
            application.state.client = QdrantClient(":memory:")

        if not application.state.client.collection_exists(COLLECTION):
            application.state.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE
                )
            )

        print("Search API is ready!")

        yield

        application.state.client.close()

    application = FastAPI(
        title="Week 6 Search API",
        version="1.0",
        lifespan=lifespan
    )

    application.state.model = model
    application.state.client = client

    return application


app = create_app()


# ======================================
# API KEY AUTHENTICATION
# ======================================

def verify_api_key(x_api_key: str = Header(default=None)):

    if x_api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )


# ======================================
# SEARCH REQUEST VALIDATION
# ======================================

class SearchRequest(BaseModel):

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: str | None = None
    min_score: float | None = Field(default=None, ge=0, le=1)


# ======================================
# DOCUMENT EXTRACTION
# ======================================

def extract_document(filename, content):

    extension = filename.rsplit(".", 1)[-1].lower()
    pages = []

    if extension == "pdf":

        pdf = fitz.open(
            stream=content,
            filetype="pdf"
        )

        for page_number, page in enumerate(pdf, start=1):
            pages.append({
                "page": page_number,
                "text": page.get_text()
            })

    elif extension == "docx":

        document = Document(BytesIO(content))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

        pages.append({
            "page": 1,
            "text": text
        })

    elif extension == "txt":

        text = content.decode("utf-8")

        pages.append({
            "page": 1,
            "text": text
        })

    else:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are supported"
        )

    return pages


# ======================================
# DOCUMENT INDEXING
# ======================================

def index_document(application, filename, content):

    pages = extract_document(filename, content)

    # Remove old chunks for this source before re-indexing.
    application.state.client.delete(
        collection_name=COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=filename)
                    )
                ]
            )
        ),
        wait=True
    )

    points = []

    for page_data in pages:

        page_number = page_data["page"]
        text = page_data["text"]

        chunks = splitter.split_text(text)

        for index, chunk_text in enumerate(chunks):

            if not chunk_text.strip():
                continue

            vector = list(
                application.state.model.embed([chunk_text])
            )[0].tolist()

            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    filename + "|" +
                    str(page_number) + "|" +
                    str(index) + "|" +
                    chunk_text
                )
            )

            points.append(
                models.PointStruct(
                    id=chunk_id,
                    vector=vector,
                    payload={
                        "source": filename,
                        "page": page_number,
                        "section": "General",
                        "doc_type": filename.rsplit(
                            ".", 1
                        )[-1].upper(),
                        "chunk_index": index,
                        "text": chunk_text
                    }
                )
            )

    if points:

        application.state.client.upsert(
            collection_name=COLLECTION,
            points=points,
            wait=True
        )

    return len(points)


# ======================================
# HEALTH ENDPOINT
# ======================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "Document Search API"
    }


# ======================================
# DOCUMENT UPLOAD ENDPOINT
# ======================================

@app.post("/documents")
async def upload_documents(
    files: list[UploadFile] = File(...),
    api_key: None = Depends(verify_api_key)
):

    total_chunks = 0
    uploaded_files = []

    for file in files:

        content = await file.read()

        count = index_document(
            app,
            file.filename,
            content
        )

        total_chunks += count

        uploaded_files.append({
            "filename": file.filename,
            "chunks_indexed": count
        })

    return {
        "message": "Documents indexed successfully",
        "total_chunks": total_chunks,
        "files": uploaded_files
    }


# ======================================
# SEARCH ENDPOINT
# ======================================

@app.post("/search")
def search_documents(
    request: SearchRequest,
    api_key: None = Depends(verify_api_key)
):

    query_vector = list(
        app.state.model.embed([request.query])
    )[0].tolist()

    search_filter = None

    if request.doc_type:

        search_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchValue(
                        value=request.doc_type.upper()
                    )
                )
            ]
        )

    results = app.state.client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=search_filter,
        limit=request.top_k
    ).points

    response = []

    for result in results:

        if (
            request.min_score is not None
            and result.score < request.min_score
        ):
            continue

        response.append({
            "source": result.payload["source"],
            "page": result.payload["page"],
            "section": result.payload["section"],
            "score": round(result.score, 4),
            "text": result.payload["text"]
        })

    return {
        "query": request.query,
        "total_results": len(response),
        "results": response
    }
