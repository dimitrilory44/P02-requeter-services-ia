from src.model import charger_modele, segment_images_batch
from src.images import lister_images
from src.config import IMAGE_DIR, MAX_IMAGES
from src.visualisation import display_segmented_images_batch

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

    # 5. Afficher les résultats (partie 7)
    display_segmented_images_batch(image_paths, batch_seg_results)

if __name__ == "__main__":
    main()
