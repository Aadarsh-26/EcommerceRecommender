from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi import UploadFile, File, HTTPException

from ragCore import (
    AppConfig,
    init_env,
    ingest_documents,
    build_qa_chain,
    web_fallback_answer,
    ingest_single_file
)

import os
import uuid
import shutil

app = FastAPI(title="RAG Q&A Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

config = AppConfig()
GOOGLE_API_KEY = None
vectordb = None
qa_chain = None

# STARTUP
@app.on_event("startup")
def startup_event():
    global GOOGLE_API_KEY, vectordb, qa_chain

    GOOGLE_API_KEY = init_env()
    os.makedirs(config.SEED_DATA_DIR, exist_ok=True)
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    ingest_documents(config)
    vectordb = ingest_documents(config)
    qa_chain = build_qa_chain(vectordb, config, GOOGLE_API_KEY)


# SCHEMAS
class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    source: str


# ENDPOINTS
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ingest", response_class=HTMLResponse)
def ingest_ui():
    with open("static/ingest.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    ext = file.filename.split(".")[-1].lower()
    if ext not in ["pdf", "txt", "docx"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, TXT, DOCX supported"
        )

    # unique filename (avoid overwrite)
    file_id = f"{uuid.uuid4()}_{file.filename}"
    file_path = os.path.join(config.UPLOAD_DIR, file_id)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # ingest the single file
    ingest_single_file(file_path)

    return {
        "status": "success",
        "filename": file.filename
    }

@app.post("/ask", response_model=AnswerResponse)
def ask_question(req: QuestionRequest):
    response = qa_chain.invoke({"query": req.question})
    answer = response["result"]

    if "Information not available in documents" in answer:
        answer = web_fallback_answer(req.question, GOOGLE_API_KEY)
        return {"answer": answer, "source": "web"}

    return {"answer": answer, "source": "documents"}


@app.post("/ingest")
def reingest():
    global vectordb, qa_chain
    vectordb = ingest_documents(config)
    qa_chain = build_qa_chain(vectordb, config, GOOGLE_API_KEY)
    return {"status": "re-ingestion completed"}
