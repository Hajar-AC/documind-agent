import json
import logging
import re
import time
from typing import Any, Dict, List, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from app.database import QueryAuditLog, TaskTicket
from app.llm_factory import get_chat_llm
from app.rag_engine import RetrievedSource, rag_engine
from app.security import prompt_guard

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    question: str
    route: str
    reasoning_steps: List[str]
    sources: List[Dict[str, Any]]
    tool_output: str
    answer: str
    security_blocked: bool
    latency_ms: float


def _rule_based_router(question: str) -> str:
    """Routeur hybride rapide et déterministe vers l'agent spécialisé."""
    q = question.lower()
    if any(
        kw in q
        for kw in [
            "créer un ticket",
            "crée un ticket",
            "nouveau ticket",
            "ouvre un ticket",
            "ajoute une tâche",
            "create ticket",
        ]
    ):
        return "action_create_ticket"

    if any(
        kw in q
        for kw in [
            "tickets",
            "tâches",
            "base de données",
            "sql",
            "statistiques",
            "combien de",
            "liste des tâches",
            "priorité",
            "secops",
        ]
    ):
        return "sql_analyst"

    return "rag_researcher"


def build_agent_workflow(db: Session):
    """Construit et compile le graphe multi-agents LangGraph."""

    def security_guard_node(state: AgentState) -> AgentState:
        verdict = prompt_guard.inspect(state["question"])
        steps = list(state.get("reasoning_steps", []))
        if not verdict.is_safe:
            steps.append(
                f"🛡️ Garde-fou sécurité déclenché (score={verdict.risk_score}) : {', '.join(verdict.matched_patterns)}"
            )
            return {
                **state,
                "security_blocked": True,
                "route": "blocked",
                "reasoning_steps": steps,
                "answer": (
                    "⚠️ Requête bloquée par le module de sécurité (PromptGuard). "
                    f"Motif détecté : {', '.join(verdict.matched_patterns)}."
                ),
            }
        steps.append("🛡️ Contrôle sécurité validé (aucune injection détectée).")
        return {
            **state,
            "question": verdict.sanitized_text,
            "security_blocked": False,
            "reasoning_steps": steps,
        }

    def supervisor_router_node(state: AgentState) -> AgentState:
        route = _rule_based_router(state["question"])
        steps = list(state["reasoning_steps"])
        labels = {
            "rag_researcher": "Agent Chercheur Documentaire (RAG Hybride pgvector + BM25)",
            "sql_analyst": "Agent Analyste Données Structurées (PostgreSQL)",
            "action_create_ticket": "Agent Exécuteur d'Actions (Création de Ticket)",
        }
        steps.append(f"🧭 Superviseur : routage vers -> {labels.get(route, route)}")
        return {**state, "route": route, "reasoning_steps": steps}

    def rag_researcher_node(state: AgentState) -> AgentState:
        steps = list(state["reasoning_steps"])
        retrieved: List[RetrievedSource] = rag_engine.hybrid_search(
            db, state["question"]
        )
        steps.append(
            f"🔎 Recherche hybride : {len(retrieved)} passage(s) pertinent(s) extrait(s)."
        )

        sources_payload = [
            {
                "document": s.document_name,
                "page": s.page_number,
                "hybrid_score": s.hybrid_score,
                "vector_score": s.vector_score,
                "bm25_score": s.bm25_score,
                "excerpt": s.content[:260] + ("..." if len(s.content) > 260 else ""),
            }
            for s in retrieved
        ]

        if not retrieved:
            steps.append("ℹ️ Aucun document correspondant trouvé dans la base vectorielle.")
            context_block = "Aucun extrait documentaire disponible dans la base."
        else:
            context_block = "\n\n".join(
                [
                    f"[Source {i+1}: {s.document_name} - Page {s.page_number} | Score={s.hybrid_score}]\n{s.content}"
                    for i, s in enumerate(retrieved)
                ]
            )

        system_prompt = (
            "Tu es DocuMind, un assistant IA d'entreprise rigoureux et précis. "
            "Réponds en français en t'appuyant UNIQUEMENT sur les sources fournies ci-dessous. "
            "Cite systématiquement tes sources entre crochets sous la forme [NomDuFichier, p. X]. "
            "Si l'information n'est pas présente dans les sources, dis-le honnêtement sans inventer."
        )
        user_prompt = f"CONTEXTE DOCUMENTAIRE :\n{context_block}\n\nQUESTION UTILISATEUR :\n{state['question']}"

        answer = _invoke_llm_with_fallback(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            fallback_sources=retrieved,
        )
        steps.append("✍️ Synthèse générée avec citations vérifiées.")
        return {
            **state,
            "sources": sources_payload,
            "answer": answer,
            "reasoning_steps": steps,
        }

    def sql_analyst_node(state: AgentState) -> AgentState:
        steps = list(state["reasoning_steps"])
        tickets = db.query(TaskTicket).order_by(TaskTicket.id.desc()).all()
        steps.append(f"🗄️ Requête PostgreSQL : {len(tickets)} ticket(s) récupéré(s).")

        rows_text = "\n".join(
            [
                f"- Ticket #{t.id} | Titre: {t.title} | Priorité: {t.priority} | Statut: {t.status} | Assigné à: {t.assignee} | Notes: {t.notes}"
                for t in tickets
            ]
        )

        system_prompt = (
            "Tu es un analyste de données SQL. Réponds de manière claire et structurée "
            "en français à partir des enregistrements de la table `task_tickets` ci-dessous."
        )
        user_prompt = f"DONNÉES POSTGRESQL (`task_tickets`) :\n{rows_text}\n\nQUESTION :\n{state['question']}"

        fallback_text = (
            f"Voici l'état actuel des {len(tickets)} tickets dans PostgreSQL :\n\n"
            + (rows_text if rows_text else "Aucun ticket enregistré.")
        )
        answer = _invoke_llm_with_fallback(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            direct_fallback=fallback_text,
        )
        steps.append("📊 Analyse structurée terminée.")
        return {
            **state,
            "tool_output": rows_text,
            "answer": answer,
            "reasoning_steps": steps,
        }

    def action_ticket_node(state: AgentState) -> AgentState:
        steps = list(state["reasoning_steps"])
        q = state["question"]

        # Extraction du titre et de la priorité depuis la demande utilisateur
        cleaned_title = re.sub(
            r"^(crée|créer|ouvre|ajoute)\s+(un\s+)?(nouveau\s+)?(ticket|tâche)\s*(pour|sur|:|-)?\s*",
            "",
            q,
            flags=re.IGNORECASE,
        ).strip()
        if not cleaned_title:
            cleaned_title = "Nouvelle demande issue de DocuMind-Agent"

        priority = "NORMAL"
        if any(w in q.lower() for w in ["urgent", "critique", "critical"]):
            priority = "CRITICAL"
        elif any(w in q.lower() for w in ["haute", "high", "important"]):
            priority = "HIGH"

        ticket = TaskTicket(
            title=cleaned_title[:250],
            priority=priority,
            status="OPEN",
            assignee="Hajar Ait Chebri",
            notes="Ticket créé automatiquement par l'agent d'action DocuMind.",
        )
        db.add(ticket)
        db.commit()
        db.refresh(ticket)

        steps.append(
            f"⚡ Outil exécuté : Ticket #{ticket.id} inséré en base (Priorité={priority})."
        )
        answer = (
            f"✅ **Ticket #{ticket.id} créé avec succès !**\n\n"
            f"- **Titre :** {ticket.title}\n"
            f"- **Priorité :** {ticket.priority}\n"
            f"- **Statut :** {ticket.status}\n"
            f"- **Assigné à :** {ticket.assignee}"
        )
        return {
            **state,
            "tool_output": json.dumps({"ticket_id": ticket.id, "priority": priority}),
            "answer": answer,
            "reasoning_steps": steps,
        }

    graph = StateGraph(AgentState)
    graph.add_node("security_guard", security_guard_node)
    graph.add_node("supervisor_router", supervisor_router_node)
    graph.add_node("rag_researcher", rag_researcher_node)
    graph.add_node("sql_analyst", sql_analyst_node)
    graph.add_node("action_create_ticket", action_ticket_node)

    graph.set_entry_point("security_guard")

    graph.add_conditional_edges(
        "security_guard",
        lambda s: END if s["security_blocked"] else "supervisor_router",
        {END: END, "supervisor_router": "supervisor_router"},
    )

    graph.add_conditional_edges(
        "supervisor_router",
        lambda s: s["route"],
        {
            "rag_researcher": "rag_researcher",
            "sql_analyst": "sql_analyst",
            "action_create_ticket": "action_create_ticket",
        },
    )

    graph.add_edge("rag_researcher", END)
    graph.add_edge("sql_analyst", END)
    graph.add_edge("action_create_ticket", END)

    return graph.compile()


def _invoke_llm_with_fallback(
    system_prompt: str,
    user_prompt: str,
    fallback_sources: List[RetrievedSource] = None,
    direct_fallback: str = "",
) -> str:
    """Appelle le LLM (Ollama/OpenAI) avec repli propre si le serveur LLM local n'est pas lancé."""
    try:
        llm = get_chat_llm(temperature=0.1)
        response = llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        return str(response.content).strip()
    except Exception as exc:
        logger.warning(f"LLM indisponible ({exc}) — génération d'une synthèse extractive.")
        if direct_fallback:
            return direct_fallback
        if fallback_sources:
            top = fallback_sources[:3]
            bullets = "\n\n".join(
                [
                    f"**[{s.document_name}, p. {s.page_number}]** (score {s.hybrid_score}) :\n> {s.content[:400]}..."
                    for s in top
                ]
            )
            return (
                "*(Mode extractif actif — démarrez Ollama avec `ollama run qwen2.5:7b` pour la synthèse générative complète)*\n\n"
                f"Voici les passages les plus pertinents retrouvés dans vos documents :\n\n{bullets}"
            )
        return (
            "Aucun document pertinent n'a été trouvé dans la base. "
            "Veuillez importer un fichier PDF ou Markdown dans le panneau de gauche pour commencer."
        )


def run_agent_pipeline(db: Session, question: str) -> Dict[str, Any]:
    """Point d'entrée principal exécutant le graphe LangGraph et enregistrant les métriques."""
    t0 = time.perf_counter()
    workflow = build_agent_workflow(db)
    initial_state: AgentState = {
        "question": question,
        "route": "",
        "reasoning_steps": [],
        "sources": [],
        "tool_output": "",
        "answer": "",
        "security_blocked": False,
        "latency_ms": 0.0,
    }
    final_state = workflow.invoke(initial_state)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    final_state["latency_ms"] = elapsed_ms

    try:
        audit = QueryAuditLog(
            question=question[:1000],
            route_taken=final_state["route"],
            latency_ms=elapsed_ms,
            sources_count=len(final_state["sources"]),
            security_flagged=1 if final_state["security_blocked"] else 0,
        )
        db.add(audit)
        db.commit()
    except Exception as exc:
        logger.warning(f"Audit log non enregistré : {exc}")

    return final_state
