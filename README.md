# Requêtez des services IA

> Segmenter automatiquement les vêtements d'une photo avec un modèle pré-entraîné de Hugging Face, appelé via son API.

## Contexte

Projet d'entraînement de la formation AI Engineer : prise en main de Python, de Jupyter et des API de modèles d'IA. Le modèle de segmentation identifie et isole chaque pièce vestimentaire dans une image.

## Approche

- Les étapes principales (exploration, modélisation, déploiement…)
- Les choix techniques et pourquoi
- Un schéma d'architecture si possible

## Résultats

Les métriques obtenues, une comparaison avec une baseline, des captures d'écran ou une démo.

## Stack technique

Python · Jupyter · Hugging Face · Pillow · Matplotlib

## Lancer le projet

```powershell
## Remplir analyse étape par étape
## Si le jeton n'est pas généré
## copy .env.example .env   # puis remplir les clés
uv run jupyter lab
```

```powershell
uv sync
uv run python -m src.main
```

## Structure

```
livrables/   documents de soutenance
notebooks/   exploration
src/         code source
tests/       tests
data/        données (non versionnées)
```

## Ce que j'ai appris

Les compétences travaillées, les difficultés rencontrées et comment je les ai résolues.
