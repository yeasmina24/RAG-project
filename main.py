import os
from pathlib import Path
from dotenv import load_dotenv

# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

# =========================
# DOCUMENT LOADERS
# =========================
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader
)

# =========================
# TEXT SPLITTER
# =========================
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =========================
# EMBEDDINGS
# =========================
from langchain_huggingface import HuggingFaceEmbeddings

# =========================
# VECTOR DATABASE
# =========================
from langchain_community.vectorstores import FAISS

# =========================
# LLM
# =========================
from langchain_groq import ChatGroq

# =========================
# LOAD ALL DOCUMENTS
# =========================
all_documents = []

# -------------------------
# LOAD PDF FILES
# -------------------------
pdf_dir = Path("data/pdfs")

pdf_files = list(pdf_dir.glob("*.pdf"))

print(f"\nFound {len(pdf_files)} PDF files")

for pdf_file in pdf_files:

    try:
        loader = PyPDFLoader(str(pdf_file))

        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = pdf_file.name
            doc.metadata["file_type"] = "pdf"

        all_documents.extend(docs)

        print(f"Loaded PDF: {pdf_file.name}")

    except Exception as e:
        print(f"Error loading PDF {pdf_file.name}: {e}")

# -------------------------
# LOAD TXT FILES
# -------------------------
text_dir = Path("data/text_files")

txt_files = list(text_dir.glob("*.txt"))

print(f"\nFound {len(txt_files)} TXT files")

for txt_file in txt_files:

    try:
        loader = TextLoader(
            str(txt_file),
            encoding="utf-8"
        )

        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = txt_file.name
            doc.metadata["file_type"] = "txt"

        all_documents.extend(docs)

        print(f"Loaded TXT: {txt_file.name}")

    except Exception as e:
        print(f"Error loading TXT {txt_file.name}: {e}")

# -------------------------
# LOAD CSV FILES
# -------------------------
csv_dir = Path("data/csv_files")

csv_files = list(csv_dir.glob("*.csv"))

print(f"\nFound {len(csv_files)} CSV files")

for csv_file in csv_files:

    try:
        loader = CSVLoader(
            str(csv_file),
            encoding="utf-8"
        )

        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = csv_file.name
            doc.metadata["file_type"] = "csv"

        all_documents.extend(docs)

        print(f"Loaded CSV: {csv_file.name}")

    except Exception as e:
        print(f"Error loading CSV {csv_file.name}: {e}")

print(f"\nTotal Documents Loaded: {len(all_documents)}")

# =========================
# SPLIT DOCUMENTS
# =========================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_documents(all_documents)

print(f"\nCreated {len(chunks)} chunks")

# =========================
# EMBEDDING MODEL
# =========================
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("\nEmbedding model loaded")

# =========================
# CREATE VECTOR STORE
# =========================
vectorstore = FAISS.from_documents(
    chunks,
    embedding_model
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

print("\nFAISS Vector Store Created")

# =========================
# INITIALIZE LLM
# =========================
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0.1,
    max_tokens=1024
)

print("\nGroq LLM Initialized")

# =========================
# RAG FUNCTION
# =========================
def ask_rag(question):

    print("\nSearching documents...")

    docs = retriever.invoke(question)

    if not docs:
        return "No relevant documents found."

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are an AI assistant.

Answer the question using the provided context.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content

# =========================
# CHAT LOOP
# =========================
print("\n==============================")
print("      RAG CHATBOT READY")
print("==============================")

while True:

    user_question = input("\nAsk Question (or type exit): ")

    if user_question.lower() == "exit":
        print("\nExiting RAG Chatbot...")
        break

    answer = ask_rag(user_question)

    print("\nAnswer:")
    print(answer)