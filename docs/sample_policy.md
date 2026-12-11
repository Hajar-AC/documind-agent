# Politique Interne IA & Télétravail — Guide Entreprise 2027

## 1. Modalités de Télétravail
Les collaborateurs en CDI et les stagiaires PFE bénéficient de **2 jours de télétravail par semaine** après validation de leur tuteur technique. Les jours fixes recommandés sont le mercredi et le vendredi.

## 2. Sécurité des Données et Modèles IA
- Il est strictement interdit de transmettre des données clients nominatives ou des clés API vers des LLM publics externes.
- Tout traitement documentaire sensible doit être exécuté sur l'infrastructure souveraine **DocuMind-Agent** hébergée sur nos serveurs PostgreSQL + pgvector avec modèles locaux Ollama (`qwen2.5:7b` et `nomic-embed-text`).

## 3. Procédure d'Escalade des Incidents
En cas d'anomalie sur un pipeline de données ou d'alerte de sécurité, un ticket de priorité **CRITICAL** doit être créé immédiatement et assigné à l'équipe **SecOps**.
