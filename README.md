# Requêtez des services IA
 
> Segmenter automatiquement les vêtements d'une photo avec un modèle pré-entraîné de Hugging Face, exécuté en local.
 
## Contexte
 
Projet d'entraînement de la formation AI Engineer (OpenClassrooms) : prise en main de Python, de Jupyter et des modèles d'IA hébergés sur Hugging Face.
 
Le modèle [`sayeed99/segformer_b3_clothes`](https://huggingface.co/sayeed99/segformer_b3_clothes) attribue à chaque pixel d'une photo une classe parmi 18 (cheveux, haut, pantalon, sac, fond…), ce qui permet d'isoler chaque pièce vestimentaire.
 
L'énoncé prévoyait d'appeler le modèle via l'API d'inférence de Hugging Face. Cette API étant devenue payante, le modèle est téléchargé une fois depuis le Hub, puis exécuté **en local** sur le CPU avec `transformers` et `torch`.
 
## Approche
 
> À compléter : les étapes principales, les choix techniques et pourquoi.
 
## Résultats
 
> À compléter : captures des masques obtenus, comparaison avec les masques annotés, observations.
 
## Stack technique
 
Python 3.12 · uv · Jupyter · Hugging Face (`transformers`, `huggingface_hub`) · PyTorch (CPU) · Pillow · NumPy · Matplotlib
 
## Lancer le projet
 
### Prérequis
 
- Python 3.12
- [uv](https://docs.astral.sh/uv/) pour gérer l'environnement
- Un compte [Hugging Face](https://huggingface.co/)
### Installation (une seule fois)
 
Toutes les commandes se lancent depuis la racine du projet (le dossier qui contient `pyproject.toml`).
 
1. Installer les dépendances :
```powershell
uv sync
```
 
2. Créer le fichier `.env` à partir du modèle fourni :
```powershell
copy .env.example .env
```
 
3. Générer un jeton Hugging Face de type **Read** (Settings → Access Tokens sur huggingface.co), puis le coller dans `.env` sur la ligne `HF_TOKEN=`.
   Le fichier `.env` est ignoré par Git : le jeton ne doit jamais être commité.
4. Placer les données de test (fournies avec l'énoncé, non versionnées) :
   - les photos dans `data/images/` (`image_0.png`, `image_1.png`…) ;
   - les masques annotés dans `data/masques/` (`mask_0.png`, `mask_1.png`…).
### Utilisation
 
Lancer JupyterLab :
 
```powershell
uv run jupyter lab
```
 
Puis ouvrir `notebooks/segmentation_vetements.ipynb` et exécuter les cellules dans l'ordre.
Au premier lancement, le modèle est téléchargé (quelques centaines de Mo) dans le cache Hugging Face ; les lancements suivants le réutilisent.
 
Traitement en lot en ligne de commande *(en cours de développement)* :
 
```powershell
uv run python -m src.main
```
 
## Structure
 
```
_resources/   exercices des cours de l'activité 1
data/
  images/     photos à segmenter (non versionnées)
  masques/    masques annotés de référence (non versionnés)
livrables/    documents pour la session de bilan (non versionnés)
notebooks/    analyse pas à pas
src/          code réutilisable (config, images, modèle, visualisation, script)
tests/        tests
```
 
## Ce que j'ai appris
 
> À compléter : les compétences travaillées, les difficultés rencontrées et comment je les ai résolues.
 