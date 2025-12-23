import os
import json
from datetime import datetime
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from pypdf import PdfReader

DATA_DIR = Path(__file__).parent.parent / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma_db"
FEEDBACK_FILE = DATA_DIR / "feedback.json"

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

settings = {
    "chunk_size": 500,
    "chunk_overlap": 50,
    "top_k": 3,
    "model": "llama-3.1-8b-instant",
}

embeddings = None
vector_store = None
llm = None

def get_embeddings():
    global embeddings
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
    return embeddings

def get_vector_store():
    global vector_store
    if vector_store is None:
        vector_store = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=get_embeddings(),
            collection_name="rag_docs"
        )
    return vector_store

def get_llm():
    global llm
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in environment")
    llm = ChatGroq(
        api_key=api_key,
        model_name=settings["model"],
        temperature=0.1
    )
    return llm

def load_document(file_path: str) -> list[Document]:
    ext = Path(file_path).suffix.lower()
    docs = []
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append(Document(page_content=text, metadata={"source": file_path}))
    elif ext == ".pdf":
        reader = PdfReader(file_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(page_content=text, metadata={"source": file_path, "page": i + 1}))
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return docs

def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - chunk_overlap
    return chunks

def chunk_documents(documents: list[Document]) -> list[Document]:
    chunks = []
    for doc in documents:
        text_chunks = split_text(doc.page_content, settings["chunk_size"], settings["chunk_overlap"])
        for chunk_text in text_chunks:
            chunks.append(Document(page_content=chunk_text, metadata=doc.metadata.copy()))
    return chunks

def index_document(file_path: str, original_filename: str) -> dict:
    docs = load_document(file_path)
    for doc in docs:
        doc.metadata["source"] = original_filename
    
    chunks = chunk_documents(docs)
    
    vs = get_vector_store()
    vs.add_documents(chunks)
    
    return {
        "filename": original_filename,
        "num_chunks": len(chunks),
        "chunk_size": settings["chunk_size"],
        "chunk_overlap": settings["chunk_overlap"],
    }

def retrieve(query: str) -> list[tuple[Document, float]]:
    vs = get_vector_store()
    results = vs.similarity_search_with_score(query, k=settings["top_k"])
    return results

def generate_response(query: str, context_docs: list[tuple[Document, float]]) -> str:
    if not context_docs:
        return "No relevant documents found. Please upload some documents first."
    
    context = "\n\n---\n\n".join([doc.page_content for doc, score in context_docs])
    
    prompt = ChatPromptTemplate.from_template("""You are a helpful assistant. Answer the question based on the provided context.
If the context doesn't contain relevant information, say so.

Context:
{context}

Question: {question}

Answer:""")
    
    chain = prompt | get_llm()
    response = chain.invoke({"context": context, "question": query})
    return response.content

def query_rag(query: str) -> dict:
    retrieved = retrieve(query)
    
    chunks_info = []
    for doc, score in retrieved:
        chunks_info.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "score": float(score),
        })
    
    response = generate_response(query, retrieved)
    
    return {
        "query": query,
        "response": response,
        "retrieved_chunks": chunks_info,
        "settings_used": {
            "model": settings["model"],
            "top_k": settings["top_k"],
        }
    }

def get_indexed_documents() -> list[str]:
    vs = get_vector_store()
    try:
        all_docs = vs.get()
        if all_docs and "metadatas" in all_docs:
            sources = set()
            for meta in all_docs["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
            return list(sources)
    except:
        pass
    return []

def clear_vector_store():
    global vector_store
    vs = get_vector_store()
    try:
        all_docs = vs.get()
        if all_docs and "ids" in all_docs and all_docs["ids"]:
            vs.delete(ids=all_docs["ids"])
    except:
        pass
    vector_store = None

def get_settings() -> dict:
    return settings.copy()

def update_settings(new_settings: dict) -> dict:
    global llm
    for key in ["chunk_size", "chunk_overlap", "top_k", "model"]:
        if key in new_settings:
            settings[key] = new_settings[key]
    llm = None
    return settings.copy()

def log_feedback(query: str, response: str, chunks: list, rating: str) -> bool:
    try:
        feedback_data = []
        if FEEDBACK_FILE.exists():
            with open(FEEDBACK_FILE, "r") as f:
                feedback_data = json.load(f)
        
        feedback_data.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response": response,
            "chunks": chunks,
            "rating": rating,
        })
        
        with open(FEEDBACK_FILE, "w") as f:
            json.dump(feedback_data, f, indent=2)
        return True
    except:
        return False

def get_feedback_history() -> list:
    try:
        if FEEDBACK_FILE.exists():
            with open(FEEDBACK_FILE, "r") as f:
                return json.load(f)
    except:
        pass
    return []
