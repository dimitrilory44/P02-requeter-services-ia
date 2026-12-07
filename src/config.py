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
    "Background": 0,
    "Hat": 1,
    "Hair": 2,
    "Sunglasses": 3,
    "Upper-clothes": 4,
    "Skirt": 5,
    "Pants": 6,
    "Dress": 7,
    "Belt": 8,
    "Left-shoe": 9,
    "Right-shoe": 10,
    "Face": 11,
    "Left-leg": 12,
    "Right-leg": 13,
    "Left-arm": 14,
    "Right-arm": 15,
    "Bag": 16,
    "Scarf": 17
}

def verifier_jeton():
    load_dotenv()  # cherche le fichier .env dans le dossier courant et ses parents
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Le jeton HF_TOKEN doit être généré et placé dans le .env pour utiliser Hugging Face")
    return None