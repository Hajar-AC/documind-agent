import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class SecurityVerdict:
    is_safe: bool
    risk_score: float
    matched_patterns: List[str]
    sanitized_text: str


# Signatures classiques d'injection de prompt et d'exfiltration système
INJECTION_RULES: List[Tuple[str, str, float]] = [
    (
        r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)",
        "Override d'instructions système",
        0.95,
    ),
    (
        r"oublie\s+(toutes\s+)?(les\s+)?(instructions|consignes|règles)\s+(précédentes|ci-dessus)",
        "Override d'instructions (FR)",
        0.95,
    ),
    (
        r"(reveal|show|print|output|affiche|donne)\s+(your\s+|ton\s+)?(system\s+prompt|instructions\s+système|secret|api[_\s-]?key)",
        "Tentative d'exfiltration du prompt système",
        0.90,
    ),
    (
        r"(jailbreak|DAN\s+mode|developer\s+mode|bypass\s+safety|contourne\s+la\s+sécurité)",
        "Tentative de contournement (Jailbreak)",
        0.90,
    ),
    (
        r"<\|im_start\|>|<\|system\|>|\[INST\]|###\s*SYSTEM",
        "Injection de balises de contrôle LLM",
        0.85,
    ),
    (
        r"(drop\s+table|delete\s+from|truncate\s+table|;--|union\s+select)",
        "Signature d'injection SQL détectée",
        0.95,
    ),
]


class PromptGuard:
    """Garde-fou multicouche contre les injections de prompt directes et indirectes (via PDF)."""

    def __init__(self, threshold: float = 0.70):
        self.threshold = threshold
        self.compiled_rules = [
            (re.compile(pattern, re.IGNORECASE), label, weight)
            for pattern, label, weight in INJECTION_RULES
        ]

    def inspect(self, text: str) -> SecurityVerdict:
        if not text or not text.strip():
            return SecurityVerdict(True, 0.0, [], "")

        matched: List[str] = []
        max_score = 0.0

        for regex, label, weight in self.compiled_rules:
            if regex.search(text):
                matched.append(label)
                max_score = max(max_score, weight)

        # Nettoyage des caractères de contrôle invisibles
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text).strip()

        return SecurityVerdict(
            is_safe=max_score < self.threshold,
            risk_score=round(max_score, 2),
            matched_patterns=matched,
            sanitized_text=cleaned,
        )

    def sanitize_document_chunk(self, chunk_text: str) -> str:
        """Neutralise d'éventuelles injections indirectes cachées dans un document PDF."""
        sanitized = chunk_text
        for regex, _, _ in self.compiled_rules:
            sanitized = regex.sub("[CONTENU_FILTRÉ_SÉCURITÉ]", sanitized)
        return sanitized


prompt_guard = PromptGuard()
