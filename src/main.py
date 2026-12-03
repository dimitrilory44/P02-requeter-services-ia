from src.model import *
from src.images import image_paths
from src.visualisation import display_segmented_images_batch

def main():
    # Tester le modèle pour la segmentation d'image
    print(f"\nChargement du modèle en local...")
    processor, model = charger_modele()
    print("Chargement du modèle terminé.")
    # Appeler la fonction pour segmenter les images listées dans image_paths
    if image_paths:
        print(f"\nTraitement de {len(image_paths)} image(s) en batch...")
        batch_seg_results = segment_images_batch(image_paths)
        print("Traitement en batch terminé.")
    else:
        batch_seg_results = []
        print("Aucune image à traiter en batch.")

    # Afficher les résultats du batch
    if batch_seg_results:
        display_segmented_images_batch(image_paths, batch_seg_results)
    else:
        print("Aucun résultat de segmentation à afficher.")

if __name__ == "__main__":
    main()