from PIL import Image
import numpy as np
from src.config import MASK_DIR

def ouvrir_image(chemin):
    """Ouvre une image et la convertit en RGB (3 canaux), comme l'attend le modèle."""
    return Image.open(chemin).convert("RGB")

def ouvrir_masque(chemin):
    return np.array(Image.open(chemin))

def ouvrir_masques(chemins_images):
    """Ouvre les masques associés à chaque image, dans le même ordre."""
    masques_vrais = []
    for chemin_image in chemins_images:
        masques_vrais.append(ouvrir_masque(chemin_masque(chemin_image)))
    return masques_vrais

def tri_numero(chemin):
    return int(chemin.stem.split("_")[1])

def chemin_masque(chemin):
    """Renvoie le chemin du masque associé à une image."""
    return MASK_DIR / f"mask_{tri_numero(chemin)}.png"

def lister_images(dossier, max_images):
    chemins = dossier.glob("*.png")
    chemins_tries = sorted(chemins, key=tri_numero)

    return chemins_tries[:max_images]

def get_image_dimensions(img_path):
    """
    Get the dimensions of an image.

    Args:
        img_path (str): Path to the image.

    Returns:
        tuple: (width, height) of the image.
    """
    original_image = Image.open(img_path)
    return original_image.size
