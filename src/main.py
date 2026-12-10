from src.model import charger_modele, segment_images_batch
from src.images import lister_images, ouvrir_masques
from src.config import IMAGE_DIR, MAX_IMAGES
from src.evaluation import evaluer_lot, moyenne_par_iou
from src.visualisation import display_segmented_images_batch, tableau_moyennes

def main():
    # 1. Lister les images
    image_paths = lister_images(IMAGE_DIR, MAX_IMAGES)

    # 2. Clause de garde : s'il n'y a rien à traiter, on s'arrête tout de suite
    if not image_paths:
        print("Aucune image à traiter en batch.")
        return

    # 3. Charger le modèle (lent) : seulement si on sait qu'il y a des images
    print("Chargement du modèle en local...")
    processor, model = charger_modele()

    # 4. Segmenter en lot
    print(f"\nTraitement de {len(image_paths)} image(s) en batch...")
    batch_seg_results = segment_images_batch(image_paths, processor, model)

    # 5. Évaluer et afficher les IoU moyennes par classe (partie 8)
    masques_vrais = ouvrir_masques(image_paths)
    lot_iou = evaluer_lot(batch_seg_results, masques_vrais)
    print(tableau_moyennes(moyenne_par_iou(lot_iou)))

    # 6. Afficher les 3 premiers résultats (partie 7)
    display_segmented_images_batch(image_paths[:3], batch_seg_results[:3])

if __name__ == "__main__":
    main()
