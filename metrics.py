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
    all_predictions: list of lists [class, score, x, y, w, h]
    all_targets: list of lists [class, x, y, w, h]
    """
    aps = []
    
    for c in range(num_classes):
        # Get all predictions and targets for class c
        class_preds = [p for p in all_predictions if int(p[0]) == c]
        class_gts = [g for g in all_targets if int(g[0]) == c]
        
        if len(class_gts) == 0:
            continue
            
        # Sort predictions by score descending
        class_preds.sort(key=lambda x: x[1], reverse=True)
        
        tp = np.zeros(len(class_preds))
        fp = np.zeros(len(class_preds))
        gt_detected = [False] * len(class_gts)
        
        for i, pred in enumerate(class_preds):
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt in enumerate(class_gts):
                iou = compute_iou(pred[2:], gt[1:])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_iou >= iou_threshold:
                if not gt_detected[best_gt_idx]:
                    tp[i] = 1
                    gt_detected[best_gt_idx] = True
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
        
        # Cumulative sum
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / (len(class_gts) + 1e-7)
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

def calculate_recall(all_predictions, all_targets, iou_threshold=0.5):
    total_gt = len(all_targets)
    if total_gt == 0: return 1.0
    
    hits = 0
    gt_detected = [False] * total_gt
    
    for pred in all_predictions:
        for j, gt in enumerate(all_targets):
            if not gt_detected[j] and int(pred[0]) == int(gt[0]):
                if compute_iou(pred[2:], gt[1:]) >= iou_threshold:
                    hits += 1
                    gt_detected[j] = True
                    break
    
    return hits / total_gt
