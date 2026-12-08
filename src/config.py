import os
import pathlib
from dotenv import load_dotenv

# Paramètres globaux
MODELE = "sayeed99/segformer_b3_clothes"
RACINE_PROJET = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = RACINE_PROJET / "data"
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masques"

MAX_IMAGES = 3

CLASS_MAPPING = {
    "Background": 0, # Arrière-plan
    "Hat": 1, # Chapeau
    "Hair": 2, # Cheveux
    "Sunglasses": 3, # Lunettes de soleil
    "Upper-clothes": 4, # Haut
    "Skirt": 5, # Jupe
    "Pants": 6, # Pantalon
    "Dress": 7, # Robe
    "Belt": 8, # Ceinture
    "Left-shoe": 9, # Chaussure gauche
    "Right-shoe": 10, # Chaussure droite
    "Face": 11, # Visage
    "Left-leg": 12, # Jambe gauche
    "Right-leg": 13, # Jambe droite
    "Left-arm": 14, # Bras gauche
    "Right-arm": 15, # Bras droit
    "Bag": 16, # Sac
    "Scarf": 17 # Écharpe
}

LEGEND_CLASS_MAPPING = {numero: nom for nom, numero in CLASS_MAPPING.items()}

def verifier_jeton():
    load_dotenv()  # cherche le fichier .env dans le dossier courant et ses parents
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Le jeton HF_TOKEN doit être généré et placé dans le .env pour utiliser Hugging Face")
    return None
