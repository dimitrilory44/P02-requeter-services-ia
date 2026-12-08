from src.config import MODELE
from src.images import ouvrir_image
from tqdm.auto import tqdm
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessorPil
import torch.nn as nn

def charger_modele():
    """Télécharge (1re fois) ou lit depuis le cache le processor et le modèle."""
    processor = SegformerImageProcessorPil.from_pretrained(MODELE)
    model = AutoModelForSemanticSegmentation.from_pretrained(MODELE)
    return processor, model

def segmenter_image(image, processor, model):
    """Renvoie un masque H × W (NumPy) avec un id de classe 0–17 par pixel."""
    # 1. préparer l'image pour le modèle
    inputs = processor(images=image, return_tensors="pt")
    # 2. obtenir les logits
    outputs = model(**inputs)
    logits = outputs.logits
    # 3. remettre les logits à la taille de l'image
    upsampled_logits = nn.functional.interpolate(
        logits,
        size=image.size[::-1],
        mode="bilinear",
        align_corners=False,
    )
    # 4. garder la classe au meilleur score
    pred_seg = upsampled_logits.argmax(dim=1)[0]
    # 5. convertir en tableau NumPy et le renvoyer
    return pred_seg.detach().numpy()

def segment_images_batch(list_of_image_paths, processor, model):
    """
    Segmente une liste d'images en utilisant le processor et le modèle.

    Args:
        list_of_image_paths (list): Liste des chemins vers les images.
        processor (SegformerImageProcessorPil): prépare les images pour le modèle
        model (SegformerForSemanticSegmentation): modèle de segmentation qui produit les logits

    Returns:
        list: Liste des masques de segmentation (tableaux NumPy).
              Contient None si une image n'a pas pu être traitée.
    """

    # On ajoute volontairement un chemin qui n'existe pas (tester le None)
    # test_paths = image_paths + [IMAGE_DIR / "image_inexistante.png"]
    batch_segmentations = []
    for image_path in tqdm(list_of_image_paths):
        try:
            image = ouvrir_image(image_path)
            batch_segmentations.append(segmenter_image(image, processor, model))
        except Exception as e:
            print(f"Une erreur est survenue sur {image_path.name} : {e}")
            batch_segmentations.append(None)

    return batch_segmentations
