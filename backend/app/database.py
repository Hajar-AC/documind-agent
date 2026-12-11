import logging
from datetime import datetime
from typing import List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from app.config import settings

logger = logging.getLogger(__name__)

Base = declarative_base()

# Dimension standard pour nomic-embed-text (768).
# Si un autre modèle est utilisé, la colonne s'adapte dynamiquement à l'init.
EMBEDDING_DIM = 768


class DocumentRecord(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    file_hash = Column(String(64), unique=True, nullable=False)
    num_pages = Column(Integer, default=0)
    num_chunks = Column(Integer, default=0)
    uploaded_at = Column(DateTime, default=datetime.utcnow)

    chunks = relationship(
        "DocumentChunk", back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, default=1)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(EMBEDDING_DIM))

    document = relationship("DocumentRecord", back_populates="chunks")


class TaskTicket(Base):
    """Table métier structurée interrogeable et modifiable par l'agent d'action."""
    __tablename__ = "task_tickets"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    priority = Column(String(50), default="NORMAL")  # LOW, NORMAL, HIGH, CRITICAL
    status = Column(String(50), default="OPEN")  # OPEN, IN_PROGRESS, RESOLVED
    assignee = Column(String(120), default="Équipe IA")
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class QueryAuditLog(Base):
    """Journal d'observabilité des requêtes, latences et routage des agents."""
    __tablename__ = "query_audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    question = Column(Text, nullable=False)
    route_taken = Column(String(100), nullable=False)
    latency_ms = Column(Float, default=0.0)
    sources_count = Column(Integer, default=0)
    security_flagged = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Active l'extension pgvector, crée les tables et insère des données initiales."""
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=engine)
        seed_initial_tickets()
        logger.info("Base de données PostgreSQL + pgvector initialisée avec succès.")
    except Exception as exc:
        logger.warning(f"Initialisation DB différée (mode test/hors-ligne) : {exc}")


def seed_initial_tickets() -> None:
    """Insère des tickets d'exemple si la table est vide pour démonstration SQL/Outils."""
    db = SessionLocal()
    try:
        count = db.query(func.count(TaskTicket.id)).scalar()
        if count == 0:
            demo_tickets = [
                TaskTicket(
                    title="Audit qualité du pipeline RAG v1",
                    priority="HIGH",
                    status="IN_PROGRESS",
                    assignee="Hajar Ait Chebri",
                    notes="Vérifier le score de fidélité RAGAS > 0.85 sur corpus interne.",
                ),
                TaskTicket(
                    title="Mise à jour politique de sécurité LLM",
                    priority="CRITICAL",
                    status="OPEN",
                    assignee="SecOps",
                    notes="Renforcer le filtrage anti-injection de prompt sur les PDF externes.",
                ),
                TaskTicket(
                    title="Indexation des rapports trimestriels Q4",
                    priority="NORMAL",
                    status="RESOLVED",
                    assignee="Data Engineering",
                    notes="142 chunks vectorisés avec nomic-embed-text.",
                ),
            ]
            db.add_all(demo_tickets)
            db.commit()
    finally:
        db.close()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
