from PIL import Image

def ouvrir_image(chemin):
    """Ouvre une image et la convertit en RGB (3 canaux), comme l'attend le modèle."""
    return Image.open(chemin).convert("RGB")

def tri_numero(chemin):
    return int(chemin.stem.split("_")[1])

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
