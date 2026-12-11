import os
import shutil
from contextlib import asynccontextmanager
from typing import List

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.agent_graph import run_agent_pipeline
from app.config import settings
from app.database import (
    DocumentChunk,
    DocumentRecord,
    QueryAuditLog,
    TaskTicket,
    get_db,
    init_db,
)
from app.rag_engine import rag_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    init_db()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Plateforme Multi-Agents RAG Hybride (pgvector + BM25), LangGraph & Sécurité LLM",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)


class ChatResponse(BaseModel):
    answer: str
    route: str
    reasoning_steps: List[str]
    sources: List[dict]
    security_blocked: bool
    latency_ms: float


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model": settings.LLM_MODEL,
    }


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...), db: Session = Depends(get_db)
):
    allowed_ext = (".pdf", ".md", ".txt")
    if not file.filename or not file.filename.lower().endswith(allowed_ext):
        raise HTTPException(
            status_code=400,
            detail="Format non supporté. Formats acceptés : PDF, Markdown (.md), Texte (.txt).",
        )

    safe_name = os.path.basename(file.filename)
    dest_path = os.path.join(settings.UPLOAD_DIR, safe_name)

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    size_mb = os.path.getsize(dest_path) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        os.remove(dest_path)
        raise HTTPException(
            status_code=413,
            detail=f"Fichier trop volumineux ({size_mb:.1f} Mo > {settings.MAX_FILE_SIZE_MB} Mo).",
        )

    try:
        result = rag_engine.ingest_file(db, dest_path, safe_name)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur d'indexation : {exc}")


@app.get("/api/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(DocumentRecord).order_by(DocumentRecord.uploaded_at.desc()).all()
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "num_pages": d.num_pages,
            "num_chunks": d.num_chunks,
            "uploaded_at": d.uploaded_at.isoformat() if d.uploaded_at else None,
        }
        for d in docs
    ]


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(DocumentRecord).filter_by(id=doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document introuvable.")
    db.delete(doc)
    db.commit()
    return {"status": "deleted", "id": doc_id}


@app.get("/api/tickets")
def list_tickets(db: Session = Depends(get_db)):
    tickets = db.query(TaskTicket).order_by(TaskTicket.id.desc()).all()
    return [
        {
            "id": t.id,
            "title": t.title,
            "priority": t.priority,
            "status": t.status,
            "assignee": t.assignee,
            "notes": t.notes,
        }
        for t in tickets
    ]


@app.get("/api/metrics")
def get_metrics(db: Session = Depends(get_db)):
    total_docs = db.query(func.count(DocumentRecord.id)).scalar() or 0
    total_chunks = db.query(func.count(DocumentChunk.id)).scalar() or 0
    total_queries = db.query(func.count(QueryAuditLog.id)).scalar() or 0
    blocked_queries = (
        db.query(func.sum(QueryAuditLog.security_flagged)).scalar() or 0
    )
    avg_latency = db.query(func.avg(QueryAuditLog.latency_ms)).scalar() or 0.0

    return {
        "total_documents": total_docs,
        "total_chunks": total_chunks,
        "total_queries": total_queries,
        "blocked_queries": int(blocked_queries),
        "avg_latency_ms": round(float(avg_latency), 1),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest, db: Session = Depends(get_db)):
    result = run_agent_pipeline(db, payload.question)
    return ChatResponse(
        answer=result["answer"],
        route=result["route"],
        reasoning_steps=result["reasoning_steps"],
        sources=result["sources"],
        security_blocked=result["security_blocked"],
        latency_ms=result["latency_ms"],
    )


# Servir l'interface web frontend directement depuis FastAPI
FRONTEND_DIR = "/app/frontend" if os.path.exists("/app/frontend") else os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../frontend")
)

if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "DocuMind-Agent API opérationnelle. Accédez à /docs pour Swagger."}
