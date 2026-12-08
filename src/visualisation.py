import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.config import LEGEND_CLASS_MAPPING
from src.images import ouvrir_image
import numpy as np

def display_segmented_image(original_image_path, segmentation_mask):
    elements_legende = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    axes[0].imshow(original_image_path)
    axes[0].set_title("Image d'origine")
    im = axes[1].imshow(segmentation_mask, cmap="tab20", vmin=0, vmax=17)
    axes[1].set_title("Masque prédit")
    for numero in np.unique(segmentation_mask):
        nom = LEGEND_CLASS_MAPPING[numero]
        couleur = im.cmap(im.norm(numero))
        elements_legende.append(Patch(color=couleur, label=nom))
    axes[1].legend(handles=elements_legende, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.show()

def display_segmented_images_batch(original_image_paths, segmentation_masks):
    """
    Affiche les images originales et leurs masques segmentés.

    Args:
        original_image_paths (list): Liste des chemins des images originales.
        segmentation_masks (list): Liste des masques segmentés (NumPy arrays).
    """
    nb_images = len(original_image_paths)
    fig, axes = plt.subplots(nb_images, 2, figsize=(10, 5 * nb_images), squeeze=False)
    for index, (image_path, mask) in enumerate(zip(original_image_paths, segmentation_masks)):
        if mask is None:
            axes[index, 0].set_title(f"{image_path.name}")
            axes[index, 0].axis("off")
            axes[index, 1].set_title("Segmentation impossible")
            axes[index, 1].axis("off")
            continue
        elements_legende = []
        image = ouvrir_image(image_path)
        axes[index, 0].imshow(image)
        axes[index, 0].set_title(f"{image_path.name}")
        im = axes[index, 1].imshow(mask, cmap="tab20", vmin=0, vmax=17)
        axes[index, 1].set_title(f"Masque prédit {image_path.name}")
        for numero in np.unique(mask):
            nom = LEGEND_CLASS_MAPPING[numero]
            couleur = im.cmap(im.norm(numero))
            elements_legende.append(Patch(color=couleur, label=nom))
        axes[index, 1].legend(handles=elements_legende, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.show()