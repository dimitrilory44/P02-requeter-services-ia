import numpy as np

def iou_par_classe(masque_predit, masque_vrai):
    """Renvoie un dictionnaire {numéro de classe: IoU}"""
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
    Permet de calculer l'IoU entre une liste de masques prédits et vraies

    Args:
        masques_predits (list): Masques prédits à partir du modèle
        masques_vrais (list): masques annotés (la référence)
        Les deux listes doivent être dans le même ordre (masque prédit 0 ↔ masque vrai 0)
    Returns:
        list: Les calculs d'IoU par image
    """
    resultats = []
    for masque_predit, masque_vrai in zip(masques_predits, masques_vrais):
        if masque_predit is None:
            resultats.append(None)
            continue
        resultats.append(iou_par_classe(masque_predit, masque_vrai))
    return resultats

def moyenne_par_iou(lot_ious):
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
