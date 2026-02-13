E-Commerce Product Recommendation System using RAG
Brief Overview

A Retrieval-Augmented Generation (RAG) based e-commerce system that recommends products and answers user queries by retrieving relevant information from product documents and generating context-aware responses using an LLM.
Supports smartphones, laptops, and TVs with dynamic document ingestion.

✅ RESTful Task API

POST /ask
Accepts a natural language question and returns a product recommendation or answer.

POST /upload
Uploads and ingests new product documents (PDF, TXT, DOCX).

GET /health
Health check endpoint.

🖥️ Web Interface (Templates)

Chat Page (/)

Desktop-optimized chatbot UI

Ask product queries and view recommendations

Displays answer source (documents / web)

Ingestion Page (/ingest)

Upload new product documents

Incremental ingestion without restarting the app

Navigation to switch between pages

🗄️ Database (Vector)

Vector Store: Chroma

Embeddings: Sentence Transformers

Stores semantic embeddings of product catalogs, buying guides, and recommendation documents

Supports incremental updates without re-embedding existing data

⚙️ Installation & Setup
Prerequisites

Python 3.10+

Google Gemini API key

Setup
git clone <repository-url>
cd Rag_pipeline
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt


Create .env file:

GOOGLE_API_KEY=your_gemini_api_key_here


Run the app:

uvicorn app:app --reload

🚀 Future Enhancements

Category-based filtering (price, brand, use-case)

Top-N ranked recommendations

Metadata-aware retrieval (price range, category)

Background ingestion jobs

Caching frequent queries

Authentication for admin ingestion