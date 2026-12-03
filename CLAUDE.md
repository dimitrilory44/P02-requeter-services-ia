# Contexte pour Claude

Projet de la formation AI Engineer : **P02 – Requêtez des services IA**.

Projet d'entraînement : pas de soutenance, mais une session de bilan avec le mentor à la fin.

## Énoncé (résumé)

- Découvrir ou renforcer les bases de Python et du notebook Jupyter (code, commentaires et visualisations dans un même document).
- Utiliser un premier modèle pré-entraîné hébergé sur Hugging Face : un modèle de **segmentation d'images** qui identifie et isole chaque pièce vestimentaire d'une photo.
- Le projet se fait en 2 activités : deux cours sur les bases de l'analyse de données en Python, puis un exercice guidé pas à pas avec le modèle Hugging Face.

## Compétences travaillées

- Python et Jupyter : structurer une analyse lisible par tout type de public
- Appeler un modèle via l'API Hugging Face
- Gérer les tokens API et sécuriser les informations sensibles
- Optimiser les images avant de les envoyer à l'API (taille, format, poids)
- Gérer les erreurs possibles (token invalide, modèle en cours de chargement, limite de requêtes, image invalide…)
- Visualiser les masques de segmentation produits par le modèle

## Façon de travailler

- Je suis en formation et je débute en Python : explique-moi tes choix avant de coder, et propose plutôt que d'imposer.
- Pour l'exercice guidé, ne fais pas le travail à ma place : aide-moi à comprendre, donne des indices, relis mon code.
- Python 3.12, environnement géré avec `uv` (`uv add <paquet>`, `uv run ...`).
- Le token Hugging Face est dans `.env` (`HF_TOKEN`) : ne jamais l'afficher ni l'écrire dans le code.
- L'exploration va dans `notebooks/`, le code réutilisable dans `src/`, les images dans `data/` (non versionnées).
- Les documents pour la session de bilan vont dans `livrables/`.

## Points d'attention

- Le modèle à utiliser est celui indiqué dans l'exercice : se référer à l'énoncé de l'exercice, ne pas en choisir un autre.
- L'API d'inférence de Hugging Face est devenue payante (aucun crédit inclus pour un compte gratuit) : **le modèle tourne en local** avec `transformers` et `torch` (version CPU, pas de GPU sur ce PC). Le mentor en a été ou doit en être informé.
- En local, le modèle est téléchargé une fois dans le cache Hugging Face (`~/.cache/huggingface`), puis réutilisé.
- Les objectifs de l'énoncé restent valables en local : optimiser les images (la taille joue sur le temps de calcul), gérer les erreurs (image invalide, modèle introuvable…), garder le token hors du code.
