import numpy as np

def iou_par_classe(masque_predit, masque_vrai):
    """
    Calcule l'IoU de chaque classe entre un masque prédit et un masque annoté.

    Seules les classes présentes dans au moins un des deux masques sont évaluées.
    Une classe présente d'un seul côté obtient donc une IoU de 0.

    Args:
        masque_predit (np.ndarray): Masque produit par le modèle.
        masque_vrai (np.ndarray): Masque annoté à la main (la référence).

    Returns:
        dict: {numéro de classe: IoU}
    """
    # 1. les classes présentes dans au moins un des deux masques
    classes = np.union1d(np.unique(masque_predit), np.unique(masque_vrai))
    # 2. pour chaque classe :
    resultats = {}
    for classe in classes:
        zone_predite = masque_predit == classe
        zone_vrai = masque_vrai == classe
        intersection = (zone_predite & zone_vrai).sum()
        union = (zone_predite | zone_vrai).sum()
        resultats[int(classe)] = float(intersection / union)
    # 3. renvoyer le dictionnaire
    return resultats

def evaluer_lot(masques_predits, masques_vrais):
    """
    Calcule l'IoU par classe pour chaque paire (masque prédit, masque annoté).

    Args:
        masques_predits (list): Masques prédits par le modèle (None si la segmentation a échoué).
        masques_vrais (list): Masques annotés (la référence).
        Les deux listes doivent être dans le même ordre (masque prédit 0 ↔ masque annoté 0).

    Returns:
        list: Un dictionnaire {classe: IoU} par image, ou None pour une image en échec.
    """
    resultats = []
    for masque_predit, masque_vrai in zip(masques_predits, masques_vrais):
        if masque_predit is None:
            resultats.append(None)
            continue
        resultats.append(iou_par_classe(masque_predit, masque_vrai))
    return resultats

def moyenne_par_iou(lot_ious):
    """
    Calcule l'IoU moyenne de chaque classe sur l'ensemble du lot.

    La moyenne d'une classe ne porte que sur les images où elle apparaît.
    Les images en échec (None) sont ignorées.

    Args:
        lot_ious (list): Résultat de evaluer_lot.

    Returns:
        dict: {numéro de classe: IoU moyenne}
    """
    ious_regroupes = {}
    for ious in lot_ious:
        if ious is None: continue
        for classe, iou in ious.items():
            if classe not in ious_regroupes:
                ious_regroupes[classe] = []
            ious_regroupes[classe].append(iou)
    moyennes = {}
    for classe, iou in ious_regroupes.items():
        moyennes[classe] = float(np.mean(iou))
    return moyennes
