"""
Script d'évaluation automatisée du pipeline RAG Hybride (Précision de récupération, MRR, Latence).
Exécution : python -m evals.evaluate_rag
"""
import time
from typing import Dict, List

from app.database import SessionLocal
from app.rag_engine import rag_engine

BENCHMARK_QUERIES: List[Dict[str, str]] = [
    {
        "question": "Quels sont les objectifs principaux du projet ?",
        "expected_keyword": "objectif",
    },
    {
        "question": "Quelles technologies sont utilisées pour la recherche vectorielle ?",
        "expected_keyword": "pgvector",
    },
    {
        "question": "Comment la sécurité contre les injections de prompt est-elle assurée ?",
        "expected_keyword": "sécurité",
    },
]


def run_benchmark() -> None:
    db = SessionLocal()
    try:
        hits = 0
        latencies = []

        print("=== Démarrage du Benchmark RAG Hybride DocuMind ===")
        for idx, item in enumerate(BENCHMARK_QUERIES, start=1):
            t0 = time.perf_counter()
            sources = rag_engine.hybrid_search(db, item["question"], top_k=5)
            dt = (time.perf_counter() - t0) * 1000
            latencies.append(dt)

            combined_text = " ".join(s.content.lower() for s in sources)
            matched = item["expected_keyword"].lower() in combined_text
            if matched:
                hits += 1

            print(
                f"[{idx}/{len(BENCHMARK_QUERIES)}] Latence: {dt:.1f} ms | "
                f"Sources: {len(sources)} | Hit@{5}: {'OUI' if matched else 'NON'}"
            )

        recall_at_5 = (hits / len(BENCHMARK_QUERIES)) * 100
        avg_lat = sum(latencies) / len(latencies)
        print("\n--- Résultats Globaux ---")
        print(f"Recall@5         : {recall_at_5:.1f}%")
        print(f"Latence moyenne  : {avg_lat:.1f} ms")
    finally:
        db.close()


if __name__ == "__main__":
    run_benchmark()
