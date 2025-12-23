import os
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from . import rag

router = APIRouter(prefix="/api")

class QueryRequest(BaseModel):
    query: str

class SettingsRequest(BaseModel):
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    top_k: int | None = None
    model: str | None = None

class FeedbackRequest(BaseModel):
    query: str
    response: str
    chunks: list
    rating: str

@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".txt", ".pdf"]:
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")
    
    temp_path = rag.DOCUMENTS_DIR / file.filename
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        result = rag.index_document(str(temp_path), file.filename)
        return {"status": "success", "details": result}
    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/query")
async def query(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    try:
        result = rag.query_rag(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/documents")
async def list_documents():
    docs = rag.get_indexed_documents()
    return {"documents": docs, "count": len(docs)}

@router.delete("/documents")
async def clear_documents():
    rag.clear_vector_store()
    for f in rag.DOCUMENTS_DIR.glob("*"):
        if f.name != ".gitkeep":
            f.unlink()
    return {"status": "success", "message": "All documents cleared"}

@router.get("/settings")
async def get_settings():
    return rag.get_settings()

@router.post("/settings")
async def update_settings(request: SettingsRequest):
    updates = {}
    if request.chunk_size is not None:
        updates["chunk_size"] = request.chunk_size
    if request.chunk_overlap is not None:
        updates["chunk_overlap"] = request.chunk_overlap
    if request.top_k is not None:
        updates["top_k"] = request.top_k
    if request.model is not None:
        updates["model"] = request.model
    
    new_settings = rag.update_settings(updates)
    return {"status": "success", "settings": new_settings}

@router.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    success = rag.log_feedback(
        request.query,
        request.response,
        request.chunks,
        request.rating
    )
    if success:
        return {"status": "success"}
    raise HTTPException(status_code=500, detail="Failed to log feedback")

@router.get("/feedback")
async def get_feedback():
    history = rag.get_feedback_history()
    return {"feedback": history, "count": len(history)}
