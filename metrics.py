import numpy as np

def compute_iou(box1, box2):
    """
    box1, box2: [x, y, w, h] normalized to [0, 1]
    Returns IoU.
    """
    # Convert [x, y, w, h] to [x1, y1, x2, y2]
    b1_x1, b1_y1 = box1[0] - box1[2] / 2, box1[1] - box1[3] / 2
    b1_x2, b1_y2 = box1[0] + box1[2] / 2, box1[1] + box1[3] / 2
    
    b2_x1, b2_y1 = box2[0] - box2[2] / 2, box2[1] - box2[3] / 2
    b2_x2, b2_y2 = box2[0] + box2[2] / 2, box2[1] + box2[3] / 2

    # Intersection
    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # Union
    b1_area = box1[2] * box1[3]
    b2_area = box2[2] * box2[3]
    union_area = b1_area + b2_area - inter_area + 1e-7

    return inter_area / union_area

def calculate_map(all_predictions, all_targets, num_classes=30, iou_threshold=0.5):
    """
    all_predictions: list of lists of predictions per image: [ [ [class, score, x, y, w, h], ... ], ... ]
    all_targets: list of lists of targets per image: [ [ [class, x, y, w, h], ... ], ... ]
    """
    aps = []
    
    for c in range(num_classes):
        # Extract all predictions and targets for class c across all images, 
        # but KEEPING their image index to avoid cross-image matching.
        class_preds = [] # list of [score, image_idx, box]
        class_gts = {}   # dict {image_idx: [boxes]}
        
        n_gts = 0
        for img_idx, targets in enumerate(all_targets):
            gts_c = [t[1:] for t in targets if int(t[0]) == c]
            if gts_c:
                class_gts[img_idx] = gts_c
                n_gts += len(gts_c)
        
        for img_idx, preds in enumerate(all_predictions):
            for p in preds:
                if int(p[0]) == c:
                    class_preds.append([p[1], img_idx, p[2:]])
        
        if n_gts == 0:
            continue
            
        if not class_preds:
            aps.append(0.0)
            continue
            
        # Sort predictions by score descending
        class_preds.sort(key=lambda x: x[0], reverse=True)
        
        tp = np.zeros(len(class_preds))
        fp = np.zeros(len(class_preds))
        
        # To track detected ground truths per image
        gt_detected = {img_idx: [False] * len(gts) for img_idx, gts in class_gts.items()}
        
        for i, (score, img_idx, pred_box) in enumerate(class_preds):
            if img_idx not in class_gts:
                fp[i] = 1
                continue
                
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt_box in enumerate(class_gts[img_idx]):
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_iou >= iou_threshold:
                if not gt_detected[img_idx][best_gt_idx]:
                    tp[i] = 1
                    gt_detected[img_idx][best_gt_idx] = True
                else:
                    fp[i] = 1 # Duplicate detection
            else:
                fp[i] = 1
        
        # Cumulative sum
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / (n_gts + 1e-7)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-7)
        
        # VOC AP calculation (area under PR curve)
        precisions = np.concatenate(([1], precisions, [0]))
        recalls = np.concatenate(([0], recalls, [1]))
        
        for i in range(len(precisions) - 2, -1, -1):
            precisions[i] = max(precisions[i], precisions[i+1])
            
        indices = np.where(recalls[1:] != recalls[:-1])[0]
        ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
        aps.append(ap)
        
    return np.mean(aps) if aps else 0.0

def calculate_map_50_95(all_predictions, all_targets, num_classes=20):
    """
    Calcule la moyenne du mAP sur 10 seuils d'IoU (0.50, 0.55, ..., 0.95)
    """
    iou_thresholds = np.linspace(0.5, 0.95, 10)
    maps = []
    
    for iou_th in iou_thresholds:
        mAP = calculate_map(all_predictions, all_targets, num_classes=num_classes, iou_threshold=iou_th)
        maps.append(mAP)
        
    return np.mean(maps)

def calculate_recall(all_predictions, all_targets, iou_threshold=0.5):
    """
    all_predictions: list of lists of predictions per image
    all_targets: list of lists of targets per image
    """
    total_gt = 0
    hits = 0
    
    for preds, targets in zip(all_predictions, all_targets):
        total_gt += len(targets)
        if not targets: continue
        
        gt_detected = [False] * len(targets)
        for pred in preds:
            for j, gt in enumerate(targets):
                if not gt_detected[j] and int(pred[0]) == int(gt[0]):
                    if compute_iou(pred[2:], gt[1:]) >= iou_threshold:
                        hits += 1
                        gt_detected[j] = True
                        break
    
    return hits / (total_gt + 1e-7)
