# Multi-Document RAG System using Groq + FAISS + LangChain

A complete Retrieval-Augmented Generation (RAG) project using:

- PDFs
- TXT files
- CSV files
- FAISS Vector Database
- HuggingFace Embeddings
- Groq LLM
- LangChain
- Agentic RAG using LangGraph

---

# Features

✅ PDF Question Answering  
✅ TXT File Retrieval  
✅ CSV Review Analysis  
✅ FAISS Vector Search  
✅ HuggingFace Embeddings  
✅ Groq LLM Integration  
✅ Simple RAG Pipeline  
✅ Advanced RAG Pipeline  
✅ Agentic RAG Workflow  
✅ Source Citation  
✅ Streaming Responses  
✅ Query History  

---

# Project Structure

```text
RAG/
│
├── main.py
├── requirements.txt
├── pyproject.toml
├── README.md
├── .env
│
├── data/
│   │
│   ├── pdfs/
│   │   ├── About Me.pdf
│   │   └── remotesensing-18-00203_compressed.pdf
│   │
│   ├── text_files/
│   │   ├── machine_learning.txt
│   │   └── txt_file.txt
│   │
│   ├── csv_files/
│   │   └── amazon_vfl_reviews.csv
│   │
│   └── vector_store/
│
├── notebook/
│   │
│   ├── pdf_loader.ipynb
│   ├── csv_loader.ipynb
│   ├── document.ipynb
│   ├── rag1.ipynb
│   └── agentic_rag.ipynb
│
└── .venv/



# Technologies Used

| Technology | Purpose |
|---|---|
| LangChain | RAG Framework |
| FAISS | Vector Database |
| HuggingFace | Embedding Model |
| Groq | LLM Inference |
| Python | Backend |
| LangGraph | Agentic Workflow |
| ChromaDB | Optional Vector Store |

---

# Installation

## 1. Clone Repository

```bash
git clone <repository_url>
cd RAG
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux/Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

OR

```bash
pip install -e .
```

---

# Environment Variables

Create a `.env` file inside root directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Example:

```env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxx
```

---

# Dataset Files

Place your files inside:

## PDFs

```text
data/pdfs/
```

## TXT Files

```text
data/text_files/
```

## CSV Files

```text
data/csv_files/
```

---

# Run Main RAG Application

```bash
python main.py
```

---

# Example Queries

```text
What is remote sensing?
```

```text
Explain machine learning
```

```text
What are common customer complaints?
```

```text
Summarize customer review sentiment
```

---

# RAG Workflow

```text
User Query
    ↓
Document Retrieval
    ↓
Relevant Chunks
    ↓
LLM Context Injection
    ↓
Generated Response
```

---

# System Architecture

```text
PDF/TXT/CSV Files
        ↓
Document Loader
        ↓
Text Chunking
        ↓
Embeddings
        ↓
FAISS Vector Store
        ↓
Retriever
        ↓
Groq LLM
        ↓
Final Answer
```

---

# Embedding Model

```text
sentence-transformers/all-MiniLM-L6-v2
```

---

# LLM Used

```text
llama-3.1-8b-instant
```

Provided by:

```text
Groq API
```

---

# Notebooks

| Notebook | Purpose |
|---|---|
| pdf_loader.ipynb | PDF Processing |
| csv_loader.ipynb | CSV RAG |
| document.ipynb | Document Loading |
| rag1.ipynb | Complete RAG |
| agentic_rag.ipynb | Agentic Workflow |

---

# Agentic RAG Architecture

```text
User Question
      ↓
Decision Agent
      ↓
Need Retrieval?
   ↙             ↘
 YES              NO
  ↓                ↓
Retriever      Direct LLM
  ↓
Retrieve Docs
  ↓
Generate Answer
  ↓
Final Response
```

---

# Advanced Features

## Simple RAG

- Retrieval + Generation

## Advanced RAG

- Confidence Score
- Source Citation
- Streaming
- Query History

## Agentic RAG

- Retrieval Decision Agent
- Multi-step Workflow
- LangGraph Integration

---

# Requirements

Main dependencies:

```text
langchain
langchain-community
langchain-groq
langgraph
faiss-cpu
sentence-transformers
python-dotenv
pymupdf
pypdf
chromadb
```

---

# Troubleshooting

## API Key Error

Ensure:

```env
GROQ_API_KEY=your_key
```

exists inside `.env`

---

## FAISS Installation Error

```bash
pip install faiss-cpu --no-cache-dir
```

---

## Torch Error

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

# Future Improvements

- Streamlit UI
- Chat History Memory
- Multi-modal RAG
- Hybrid Search
- Pinecone Integration
- Deployment on HuggingFace Spaces

---

# Author

MOST YEASMINA KHATUN

---

# License

This project is for educational and research purposes.