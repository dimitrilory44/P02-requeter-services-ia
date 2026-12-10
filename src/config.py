import os
import pathlib
from dotenv import load_dotenv

# Paramètres globaux
MODELE = "sayeed99/segformer_b3_clothes"
RACINE_PROJET = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = RACINE_PROJET / "data"
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masques"

MAX_IMAGES = 50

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

# IoU par classe annoncées sur la fiche du modèle (page Hugging Face)
# https://huggingface.co/sayeed99/segformer_b3_clothes
IOU_REFERENCE = {
    0: 0.99,   # Background
    1: 0.68,   # Hat
    2: 0.82,   # Hair
    3: 0.63,   # Sunglasses
    4: 0.78,   # Upper-clothes
    5: 0.65,   # Skirt
    6: 0.84,   # Pants
    7: 0.55,   # Dress
    8: 0.30,   # Belt
    9: 0.58,   # Left-shoe
    10: 0.60,  # Right-shoe
    11: 0.85,  # Face
    12: 0.82,  # Left-leg
    13: 0.81,  # Right-leg
    14: 0.74,  # Left-arm
    15: 0.73,  # Right-arm
    16: 0.84,  # Bag
    17: 0.29,  # Scarf
}

CATEGORIES = {
    0: "Fond",
    1: "Vêtements & accessoires",   # Hat
    2: "Corps",      # Hair
    3: "Vêtements & accessoires", # Lunettes de soleil
    4: "Vêtements & accessoires", # Haut
    5: "Vêtements & accessoires", # Jupe
    6: "Vêtements & accessoires", # Pantalon
    7: "Vêtements & accessoires", # Robe
    8: "Vêtements & accessoires", # Ceinture
    9: "Vêtements & accessoires", # Chaussure gauche
    10: "Vêtements & accessoires", # Chaussure droite
    11: "Corps", # Visage
    12: "Corps", # Jambe gauche
    13: "Corps", # Jambe droite
    14: "Corps", # Bras gauche
    15: "Corps", # Bras droit
    16: "Vêtements & accessoires", # Sac
    17: "Vêtements & accessoires" # Écharpe
}

LEGEND_CLASS_MAPPING = {numero: nom for nom, numero in CLASS_MAPPING.items()}

def verifier_jeton():
    """
    Vérifie que le jeton Hugging Face est présent dans le fichier .env, sans jamais l'afficher.

    Raises:
        RuntimeError: Si HF_TOKEN est absent ou vide.
    """
    load_dotenv()  # cherche le fichier .env dans le dossier courant et ses parents
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Le jeton HF_TOKEN doit être généré et placé dans le .env pour utiliser Hugging Face")
    return None
