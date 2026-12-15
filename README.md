# Requêtez des services IA
 
> Segmenter automatiquement les vêtements d'une photo avec un modèle pré-entraîné de Hugging Face, exécuté en local. Il s'agit d'un modèle de deep learning, entraîné de manière supervisée par ses auteurs sur des images dont chaque pixel est étiqueté.
 
## Contexte
 
Projet d'entraînement de la formation AI Engineer (OpenClassrooms) : prise en main de Python, de Jupyter et des modèles d'IA hébergés sur Hugging Face.
 
Le modèle [`sayeed99/segformer_b3_clothes`](https://huggingface.co/sayeed99/segformer_b3_clothes) attribue à chaque pixel d'une photo une classe parmi 18 (cheveux, haut, pantalon, sac, fond…), ce qui permet d'isoler chaque pièce vestimentaire.
 
L'énoncé prévoyait d'appeler le modèle via l'API d'inférence de Hugging Face. Cette API étant devenue payante, le modèle est téléchargé une fois depuis le Hub, puis exécuté **en local** sur le CPU avec `transformers` et `torch`.
 
## Approche
 
1. **Exécution en local** : l'API d'inférence de Hugging Face étant devenue payante, le modèle est téléchargé une seule fois depuis le Hub (jeton lu dans `.env`, jamais écrit dans le code), puis exécuté sur le CPU avec `transformers` et `torch`.
2. **Segmentation** : le `processor` redimensionne chaque image en 512 × 512, le modèle produit un score (logit) par classe et par pixel sur une grille réduite, ces scores sont remis à la taille de l'image d'origine (`interpolate`), puis on garde la classe la plus probable pour chaque pixel (`argmax`). On obtient un masque : un numéro de classe (0 à 17) par pixel.
3. **Traitement en lot** : les 50 images sont segmentées une par une, avec une barre de progression. Une image en erreur est remplacée par `None` et ne bloque pas le reste du lot.
4. **Évaluation** : chaque masque prédit est comparé au masque annoté correspondant avec l'**IoU** (intersection ÷ union) par classe, puis la moyenne de chaque classe est comparée aux IoU annoncées sur la fiche du modèle. L'IoU a été retenue car c'est la métrique publiée par l'auteur, ce qui permet une comparaison directe.
5. **Méthode de validation** : en vue d'une mise en production, la méthode proposée combine une métrique (l'IoU), trois jeux de données séparés (entraînement, validation, test) et un seuil de décision. Le modèle étant déjà entraîné, nos 50 images annotées jouent le rôle de jeu de test.
6. **Estimation du coût** : le coût de traitement de 500 000 images sur 30 jours est estimé à partir du temps par image mesuré sur CPU et des tarifs horaires des Inference Endpoints de Hugging Face.

**Organisation du code** : la logique est rangée dans `src/` (un module par responsabilité : configuration, images, modèle, évaluation, visualisation) et partagée par le notebook et par `main.py`, qui reprend le même traitement en ligne de commande.
 
## Résultats
 
![Comparaison masques prédits / masques annotés](docs/evaluation_iou.png)

Sur les 50 images de test :

| Classe | IoU obtenue | IoU de référence |
|---|---|---|
| `Upper-clothes` | 0,88 | 0,78 |
| `Pants` | 0,86 | 0,84 |
| `Skirt` | 0,92 | 0,65 |
| `Dress` | 0,78 | 0,55 |
| `Right-leg` | 0,20 | 0,81 |
| `Right-shoe` | 0,19 | 0,60 |

- **Les grandes pièces d'une tenue** (haut, pantalon, jupe, robe) sont bien segmentées, au niveau ou au-dessus de la référence.
- **Les classes gauche/droite** (bras, jambes, chaussures) sont les plus éloignées de la référence : le modèle trouve bien la zone mais confond régulièrement les deux côtés.
- **Les petites zones** (chaussures, accessoires) sont moins précises, car elles couvrent peu de cases de la grille réduite du modèle.
- **Limites** : quelques masques annotés contiennent des erreurs, et certaines classes (`Scarf`, `Belt`) sont trop rares dans le lot pour une moyenne fiable.
- **Coût estimé** : environ 131 heures de calcul par mois sur CPU (0,94 s par image en moyenne). Sur un serveur GPU dédié Hugging Face utilisé par lots, le coût est estimé entre 10 et 20 $ par mois, contre environ 360 $ pour un serveur allumé en permanence.

Le détail de l'analyse se trouve dans les parties 8 (évaluation) et 9 (coût) du notebook.
 
## Stack technique
 
Python 3.12 · uv · Jupyter · Hugging Face (`transformers`, `huggingface_hub`) · PyTorch (CPU) · Pillow · NumPy · pandas · Matplotlib
 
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
 
Traitement en lot en ligne de commande :
 
```powershell
uv run python -m src.main
```
 
## Structure
 
```
docs/         captures utilisées dans le README
data/
  images/     photos à segmenter (non versionnées)
  masques/    masques annotés de référence (non versionnés)
livrables/    documents pour la session de bilan (non versionnés)
notebooks/    analyse pas à pas
src/          code réutilisable (config, images, modèle, visualisation, script)
```
 
## Ce que j'ai appris
 
**Python et son écosystème data**
- Structurer un projet Python avec `uv` (dépendances, environnement, installation éditable du dossier `src/`).
- Manipuler des images et des tableaux avec Pillow et NumPy (`shape`, `unique`, opérations pixel par pixel).
- Produire des visualisations lisibles avec Matplotlib et des tableaux mis en forme avec pandas.
- Rédiger un notebook Jupyter qui mêle code, explications et résultats, lisible par un public non technique.

**Utiliser un modèle pré-entraîné**
- Charger un modèle de segmentation d'images depuis Hugging Face avec `transformers` et l'exécuter en local.
- Comprendre ce que produit le modèle : des scores par classe et par pixel (logits), à remettre à la taille de l'image puis à convertir en masque.
- Gérer un jeton d'API sans jamais l'écrire dans le code (`.env`).

**Évaluer un modèle**
- Mesurer la qualité d'une segmentation avec l'IoU et comparer les résultats à une référence publiée.
- Interpréter les chiffres avec prudence : un mauvais score peut venir du modèle (confusion gauche/droite), de la petite taille des zones, ou d'une annotation imparfaite, et une moyenne calculée sur peu d'images reste fragile.

**Difficultés rencontrées**
- L'API d'inférence de Hugging Face est devenue payante : j'ai adapté le projet pour exécuter le modèle en local, tout en gardant les objectifs de l'énoncé.
- Le temps de calcul sur CPU : j'ai d'abord travaillé sur 3 images, puis étendu l'évaluation aux 50 une fois le code validé.
 