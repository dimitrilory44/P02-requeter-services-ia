from src.config import modele
from transformers import SegformerImageProcessor, AutoModelForSemanticSegmentation

def charger_modele():
    """Télécharge (1re fois) ou lit depuis le cache le processor et le modèle."""
    processor = SegformerImageProcessor.from_pretrained(modele)
    model = AutoModelForSemanticSegmentation.from_pretrained(modele)
    return processor, model

def segmenter_image(image, processor, model):
    """Renvoie un masque H × W (NumPy) avec un id de classe 0–17 par pixel."""
    # 1. préparer l'image pour le modèle         -> processor
    ...
    # 2. obtenir les logits                       -> model
    ...
    # 3. remettre les logits à la taille de l'image -> interpolate
    ...
    # 4. garder la classe au meilleur score       -> argmax
    ...
    # 5. convertir en tableau NumPy et le renvoyer
    ...

def segment_images_batch(list_of_image_paths):
    """
    Segmente une liste d'images en utilisant l'API Hugging Face.

    Args:
        list_of_image_paths (list): Liste des chemins vers les images.

    Returns:
        list: Liste des masques de segmentation (tableaux NumPy).
              Contient None si une image n'a pas pu être traitée.
    """
    batch_segmentations = []

    # N'oubliez pas de mettre une pause entre chaque appel API !


    return batch_segmentations