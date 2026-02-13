import os
import time
import shutil
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredFileLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from ddgs import DDGS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# =================================================
# CONFIG
# =================================================
class AppConfig:
    SEED_DATA_DIR = os.path.join(BASE_DIR, "data", "seed")
    UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
    VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_store")
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "gemini-2.5-pro"
    RETRIEVAL_K = 5


# =================================================
# ENV
# =================================================
def init_env():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY not found")
    return api_key


# =================================================
# DOCUMENT LOADING
# =================================================
def load_txt_safely(file_path: str):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    return [Document(
        page_content=text,
        metadata={"source": os.path.basename(file_path)}
    )]


def get_documents_from_file(file_path: str):
    if file_path.lower().endswith(".pdf"):
        return PyPDFLoader(file_path).load()

    if file_path.lower().endswith(".txt"):
        return load_txt_safely(file_path)

    return UnstructuredFileLoader(file_path).load()


def clean_documents(documents):
    for doc in documents:
        doc.page_content = doc.page_content.replace("\x00", "")
    return documents


# =================================================
# INGESTION
# =================================================
def ingest_documents(config: AppConfig):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL
    )

    vectordb = Chroma(
        persist_directory=config.VECTOR_DB_DIR,
        embedding_function=embeddings
    )

    if not os.path.exists(config.SEED_DATA_DIR):
        print("⚠️ Seed data directory not found, skipping startup ingestion")
        return vectordb

    print("📥 Ingesting seed documents...\n")

    for file in os.listdir(config.SEED_DATA_DIR):
        file_path = os.path.join(config.SEED_DATA_DIR, file)

        # ✅ skip folders
        if os.path.isdir(file_path):
            continue

        # ✅ only supported formats
        if not file.lower().endswith((".pdf", ".txt", ".docx")):
            continue

        print(f"📄 Ingesting: {file}")

        docs = get_documents_from_file(file_path)
        docs = clean_documents(docs)

        chunks = splitter.split_documents(docs)
        vectordb.add_documents(chunks)

    print("✅ Seed ingestion complete\n")
    return vectordb


# =================================================
# QA CHAIN
# =================================================
def build_qa_chain(vectordb, config: AppConfig, api_key: str):
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=api_key,
        temperature=0
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
            You are a document-based assistant.
            Answer strictly using the provided context.
            If the answer is not present, say:
            "Information not available in documents."

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
                )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectordb.as_retriever(
            search_kwargs={"k": config.RETRIEVAL_K}
        ),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=False
    )


# =================================================
# WEB FALLBACK
# =================================================
def web_fallback_answer(query: str, api_key: str):
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)

    web_context = "\n".join(
        r.get("body", "") for r in results if r.get("body")
    )

    llm = ChatGoogleGenerativeAI(
        model=AppConfig.LLM_MODEL,
        google_api_key=api_key,
        temperature=0
    )

    prompt = f"""
Use the following web information to answer the question.

Web Information:
{web_context}

Question:
{query}

Answer:
"""
    return llm.invoke(prompt).content


def ingest_single_file(file_path: str):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=AppConfig.EMBEDDING_MODEL
    )

    vectordb = Chroma(
        persist_directory=AppConfig.VECTOR_DB_DIR,
        embedding_function=embeddings
    )

    documents = get_documents_from_file(file_path)
    documents = clean_documents(documents)

    chunks = splitter.split_documents(documents)
    vectordb.add_documents(chunks)

