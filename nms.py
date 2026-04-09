import numpy as np
from metrics import compute_iou

def nms(boxes, iou_threshold=0.5):
    """
    boxes: list of [class, score, x, y, w, h]
    """
    if not boxes:
        return []

    # Sort by score
    boxes = sorted(boxes, key=lambda x: x[1], reverse=True)
    keep = []

    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        
        boxes = [
            b for b in boxes
            if b[0] != best[0] or compute_iou(best[2:], b[2:]) < iou_threshold
        ]

    return keep

def decode_prediction(pred, obj_threshold=0.5):
    """
    pred: (grid, grid, 5 + NUM_CLASSES)
    Returns: list of [class, score, x, y, w, h]
    """
    grid_size = pred.shape[0]
    boxes = []
    
    for y in range(grid_size):
        for x in range(grid_size):
            obj_score = pred[y, x, 4]
            if obj_score > obj_threshold:
                cls_probs = pred[y, x, 5:]
                cls_id = np.argmax(cls_probs)
                cls_score = cls_probs[cls_id]
                
                # Score final = probabilité objet * probabilité classe
                final_score = obj_score * cls_score
                
                tx, ty, w_raw, h_raw = pred[y, x, 0:4]
                
                # Reconversion en coordonnées globales image [0, 1]
                # x_global = (x_cellule + offset_dans_cellule) / taille_grille
                bx = (x + tx) / grid_size
                by = (y + ty) / grid_size
                
                # Power Scaling : on met au carré pour prédire plus finement les petites tailles
                bw = w_raw ** 2
                bh = h_raw ** 2
                
                boxes.append([cls_id, final_score, bx, by, bw, bh])
                
    return boxes
