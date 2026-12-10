import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.config import LEGEND_CLASS_MAPPING, IOU_REFERENCE, CATEGORIES
from src.images import ouvrir_image, ouvrir_masque, chemin_masque
import numpy as np
import pandas as pd

def display_segmented_image(original_image_path, segmentation_mask):
    """
    Affiche une image et son masque prédit côte à côte, avec la légende des classes présentes.

    Args:
        original_image_path (PIL.Image): Image d'origine, déjà ouverte.
        segmentation_mask (np.ndarray): Masque prédit par le modèle.
    """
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

def display_evaluation_iou(original_image_path, masque_predit, masque_vrai, ious):
    """
    Affiche une image, son masque prédit et son masque annoté, avec l'IoU de chaque classe en légende.

    Args:
        original_image_path (PIL.Image): Image d'origine, déjà ouverte.
        masque_predit (np.ndarray): Masque prédit par le modèle.
        masque_vrai (np.ndarray): Masque annoté (la référence).
        ious (dict): {numéro de classe: IoU}, résultat de iou_par_classe.
    """
    elements_legende = []
    fig, axes = plt.subplots(1, 3, figsize=(10, 6))
    axes[0].imshow(original_image_path)
    axes[0].set_title("Image d'origine")
    axes[1].imshow(masque_predit, cmap="tab20", vmin=0, vmax=17)
    axes[1].set_title("Masque prédit")
    im = axes[2].imshow(masque_vrai, cmap="tab20", vmin=0, vmax=17)
    axes[2].set_title("Masque annoté")
    for classe, iou in ious.items():
        couleur = im.cmap(im.norm(classe))
        elements_legende.append(
            Patch(color=couleur, label=f"{LEGEND_CLASS_MAPPING[classe]} : {iou:.2f}")
        )
    axes[2].legend(handles=elements_legende, title="IoU par classe", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.show()

def display_evaluation_lot_iou(original_image_paths, masks_predit, lot_ious):
    """
    Affiche une grille : pour chaque image, la photo, le masque prédit et le masque annoté,
    avec l'IoU de chaque classe en légende. Une image en échec affiche « Segmentation impossible ».

    Args:
        original_image_paths (list): Chemins des images d'origine.
        masks_predit (list): Masques prédits (None si la segmentation a échoué).
        lot_ious (list): IoU par image, résultat de evaluer_lot.
    """
    nb_images = len(original_image_paths)
    fig, axes = plt.subplots(nb_images, 3, figsize=(10, 5 * nb_images), squeeze=False)
    for index, (image_path, mask, ious) in enumerate(zip(original_image_paths, masks_predit, lot_ious)):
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
        axes[index, 1].imshow(mask, cmap="tab20", vmin=0, vmax=17)
        axes[index, 1].set_title(f"Masque prédit {image_path.name}")
        masque_vrai = ouvrir_masque(chemin_masque(image_path))
        im = axes[index, 2].imshow(masque_vrai, cmap="tab20", vmin=0, vmax=17)
        axes[index, 2].set_title("Masque annoté")
        for classe, iou in ious.items():
            couleur = im.cmap(im.norm(classe))
            elements_legende.append(
                Patch(color=couleur, label=f"{LEGEND_CLASS_MAPPING[classe]} : {iou:.2f}")
            )
        axes[index, 2].legend(handles=elements_legende, title="IoU par classe", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.savefig("../docs/evaluation_iou.png", bbox_inches="tight")
    plt.show()

def tableau_moyennes(moyennes):
    """Met les IoU moyennes sous forme de tableau, triées par sa categorie et sa classe."""
    tableau = pd.DataFrame({
        "Catégorie": [CATEGORIES[numero] for numero in moyennes],
        "Classe" : [LEGEND_CLASS_MAPPING[numero] for numero in moyennes],
        "IoU calculée" : list(moyennes.values()),
        "IoU reference" : [IOU_REFERENCE[numero] for numero in moyennes],
    })
    tableau["Ecart"] = tableau["IoU calculée"] - tableau["IoU reference"]
    return tableau.sort_values(["Catégorie", "Classe"])

def display_galerie(original_image_paths, segmentation_masks, nb_colonnes=5):
    """
    Affiche une galerie compacte : une vignette par image, avec le masque prédit
    superposé en transparence, et une légende commune à toute la figure.

    Args:
        original_image_paths (list): Chemins des images d'origine.
        segmentation_masks (list): Masques prédits (None si la segmentation a échoué).
        nb_colonnes (int): Nombre de vignettes par ligne.
    """
    nb_images = len(original_image_paths)
    nb_lignes = -(-nb_images // nb_colonnes)  # division arrondie au-dessus
    hauteur = 3 * nb_lignes + 0.9  # 0,9 pouce réservé en haut pour la légende
    fig, axes = plt.subplots(nb_lignes, nb_colonnes, figsize=(2 * nb_colonnes, hauteur), squeeze=False)
    classes_presentes = set()
    for index, ax in enumerate(axes.flat):
        ax.axis("off")
        if index >= nb_images:
            continue  # cases vides en fin de grille
        image_path = original_image_paths[index]
        mask = segmentation_masks[index]
        ax.set_title(image_path.name, fontsize=8)
        if mask is None:
            ax.text(0.5, 0.5, "Segmentation\nimpossible", ha="center", va="center", fontsize=8, transform=ax.transAxes)
            continue
        ax.imshow(ouvrir_image(image_path))
        # le fond (classe 0) reste transparent pour laisser voir la photo
        ax.imshow(np.ma.masked_equal(mask, 0), cmap="tab20", vmin=0, vmax=17, alpha=0.6, interpolation="nearest")
        classes_presentes.update(int(c) for c in np.unique(mask) if c != 0)
    cmap = plt.get_cmap("tab20")
    elements_legende = [Patch(color=cmap(c / 17), label=LEGEND_CLASS_MAPPING[c]) for c in sorted(classes_presentes)]
    haut_grille = 1 - 0.9 / hauteur
    fig.tight_layout(rect=(0, 0, 1, haut_grille))
    fig.legend(handles=elements_legende, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, haut_grille))
    plt.show()
