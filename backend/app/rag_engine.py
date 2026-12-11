import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import DocumentChunk, DocumentRecord
from app.llm_factory import DeterministicFallbackEmbeddings, get_embeddings_model
from app.security import prompt_guard

logger = logging.getLogger(__name__)


@dataclass
class RetrievedSource:
    chunk_id: int
    document_name: str
    page_number: int
    content: str
    vector_score: float
    bm25_score: float
    hybrid_score: float


def _tokenize_fr_en(text_str: str) -> List[str]:
    return re.findall(r"\w+", text_str.lower())


class HybridRAGEngine:
    """Moteur RAG Hybride combinant recherche vectorielle dense (pgvector)
    et recherche lexicale sparse (BM25) avec fusion pondérée des scores."""

    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._embedder = None
        self._fallback_embedder = DeterministicFallbackEmbeddings(dim=768)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embeddings_model()
        return self._embedder

    def _safe_embed_texts(self, texts: List[str]) -> List[List[float]]:
        try:
            vectors = self.embedder.embed_documents(texts)
            if vectors and len(vectors[0]) == 768:
                return vectors
            logger.warning(
                f"Dimension embedding ({len(vectors[0]) if vectors else 0}) != 768, bascule sur encodeur déterministe."
            )
            return self._fallback_embedder.embed_documents(texts)
        except Exception as exc:
            logger.warning(f"Ollama/API Embeddings indisponible ({exc}), utilisation du fallback local.")
            return self._fallback_embedder.embed_documents(texts)

    def _safe_embed_query(self, query: str) -> List[float]:
        try:
            vec = self.embedder.embed_query(query)
            if vec and len(vec) == 768:
                return vec
            return self._fallback_embedder.embed_query(query)
        except Exception:
            return self._fallback_embedder.embed_query(query)

    def extract_text_by_page(self, file_path: str, filename: str) -> List[Tuple[int, str]]:
        """Extrait le texte page par page depuis un PDF, Markdown ou fichier texte."""
        lower = filename.lower()
        pages: List[Tuple[int, str]] = []

        if lower.endswith(".pdf"):
            reader = PdfReader(file_path)
            for idx, page in enumerate(reader.pages, start=1):
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages.append((idx, extracted.strip()))
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().strip()
                if content:
                    pages.append((1, content))
        return pages

    def ingest_file(self, db: Session, file_path: str, filename: str) -> Dict:
        """Ingère, nettoie, découpe, vectorise et indexe un document dans PostgreSQL."""
        with open(file_path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        existing = db.query(DocumentRecord).filter_by(file_hash=file_hash).first()
        if existing:
            return {
                "status": "already_exists",
                "document_id": existing.id,
                "filename": existing.filename,
                "num_pages": existing.num_pages,
                "num_chunks": existing.num_chunks,
            }

        pages = self.extract_text_by_page(file_path, filename)
        if not pages:
            raise ValueError("Aucun texte exploitable n'a pu être extrait de ce document.")

        all_chunks: List[Tuple[int, str]] = []
        for page_num, page_text in pages:
            safe_text = prompt_guard.sanitize_document_chunk(page_text)
            splits = self.splitter.split_text(safe_text)
            for chunk_str in splits:
                if len(chunk_str.strip()) > 20:
                    all_chunks.append((page_num, chunk_str.strip()))

        texts_to_embed = [c[1] for c in all_chunks]
        embeddings = self._safe_embed_texts(texts_to_embed)

        doc_record = DocumentRecord(
            filename=filename,
            file_hash=file_hash,
            num_pages=len(pages),
            num_chunks=len(all_chunks),
        )
        db.add(doc_record)
        db.flush()

        chunk_records = [
            DocumentChunk(
                document_id=doc_record.id,
                chunk_index=idx,
                page_number=page_num,
                content=chunk_content,
                embedding=embeddings[idx],
            )
            for idx, (page_num, chunk_content) in enumerate(all_chunks)
        ]
        db.add_all(chunk_records)
        db.commit()

        return {
            "status": "indexed",
            "document_id": doc_record.id,
            "filename": doc_record.filename,
            "num_pages": doc_record.num_pages,
            "num_chunks": doc_record.num_chunks,
        }

    def hybrid_search(
        self, db: Session, query: str, top_k: int = settings.TOP_K_RETRIEVAL
    ) -> List[RetrievedSource]:
        """Exécute une recherche hybride (Cosinus pgvector + BM25 lexical)."""
        all_rows = (
            db.query(DocumentChunk, DocumentRecord.filename)
            .join(DocumentRecord, DocumentChunk.document_id == DocumentRecord.id)
            .all()
        )
        if not all_rows:
            return []

        query_vec = self._safe_embed_query(query)
        vec_str = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"

        # 1. Recherche dense via opérateur cosinus <=> de pgvector
        sql = text(
            """
            SELECT c.id, 1 - (c.embedding <=> CAST(:qvec AS vector)) AS vec_sim
            FROM document_chunks c
            ORDER BY c.embedding <=> CAST(:qvec AS vector)
            LIMIT :lim
            """
        )
        vec_results = db.execute(
            sql, {"qvec": vec_str, "lim": max(top_k * 3, 20)}
        ).fetchall()
        vec_score_map = {row[0]: max(0.0, float(row[1])) for row in vec_results}

        # 2. Recherche lexicale BM25 sur le corpus actif
        tokenized_corpus = [_tokenize_fr_en(chunk.content) for chunk, _ in all_rows]
        bm25 = BM25Okapi(tokenized_corpus)
        raw_bm25 = bm25.get_scores(_tokenize_fr_en(query))
        max_bm25 = float(np.max(raw_bm25)) if len(raw_bm25) > 0 else 0.0
        norm_bm25 = (raw_bm25 / max_bm25) if max_bm25 > 0 else np.zeros_like(raw_bm25)

        # 3. Fusion hybride pondérée
        scored: List[RetrievedSource] = []
        for idx, (chunk, doc_name) in enumerate(all_rows):
            v_score = vec_score_map.get(chunk.id, 0.0)
            b_score = float(norm_bm25[idx])
            h_score = (settings.VECTOR_WEIGHT * v_score) + (
                settings.BM25_WEIGHT * b_score
            )
            if h_score >= settings.SIMILARITY_THRESHOLD or b_score > 0.35:
                scored.append(
                    RetrievedSource(
                        chunk_id=chunk.id,
                        document_name=doc_name,
                        page_number=chunk.page_number,
                        content=chunk.content,
                        vector_score=round(v_score, 3),
                        bm25_score=round(b_score, 3),
                        hybrid_score=round(h_score, 3),
                    )
                )

        scored.sort(key=lambda s: s.hybrid_score, reverse=True)
        return scored[:top_k]


rag_engine = HybridRAGEngine()
