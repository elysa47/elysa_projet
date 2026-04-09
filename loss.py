import tensorflow as tf
import numpy as np
from config import NUM_CLASSES

def yolo_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    grid_size = tf.shape(y_true)[1]
    mask_obj = y_true[..., 4]
    mask_noobj = 1.0 - mask_obj
    num_obj = tf.reduce_sum(mask_obj) + 1e-7

    # --- 1. Reconstruction des boîtes globales ---
    grid_y, grid_x = tf.meshgrid(tf.range(grid_size), tf.range(grid_size), indexing='ij')
    grid_x = tf.cast(grid_x, tf.float32)
    grid_y = tf.cast(grid_y, tf.float32)

    def get_global_boxes(boxes):
        gx = (grid_x + boxes[..., 0]) / tf.cast(grid_size, tf.float32)
        gy = (grid_y + boxes[..., 1]) / tf.cast(grid_size, tf.float32)
        # On met w et h au carré pour le décodage Power Scaling
        bw = tf.square(boxes[..., 2])
        bh = tf.square(boxes[..., 3])
        return tf.stack([gx, gy, bw, bh], axis=-1)

    # Pour les cibles (y_true), on applique aussi le carré 
    # car elles ont été stockées en sqrt(w) dans dataset.py
    true_boxes_glob = get_global_boxes(y_true[..., 0:4])
    pred_boxes_glob = get_global_boxes(y_pred[..., 0:4])

    # --- 2. WIou Loss (Wise-IoU v1) ---
    def calculate_wiou_loss(b1, b2, mask):
        # b1, b2 format: [x_center, y_center, w, h]
        # IoU classique
        b1_x1, b1_y1 = b1[..., 0] - b1[..., 2]/2, b1[..., 1] - b1[..., 3]/2
        b1_x2, b1_y2 = b1[..., 0] + b1[..., 2]/2, b1[..., 1] + b1[..., 3]/2
        b2_x1, b2_y1 = b2[..., 0] - b2[..., 2]/2, b2[..., 1] - b2[..., 3]/2
        b2_x2, b2_y2 = b2[..., 0] + b2[..., 2]/2, b2[..., 1] + b2[..., 3]/2
        
        inter_x = tf.maximum(0.0, tf.minimum(b1_x2, b2_x2) - tf.maximum(b1_x1, b2_x1))
        inter_y = tf.maximum(0.0, tf.minimum(b1_y2, b2_y2) - tf.maximum(b1_y1, b2_y1))
        inter = inter_x * inter_y
        union = b1[..., 2] * b1[..., 3] + b2[..., 2] * b2[..., 3] - inter + 1e-7
        iou = inter / union

        # Terme de distance (R_WIoU)
        dist_sq = tf.square(b1[..., 0] - b2[..., 0]) + tf.square(b1[..., 1] - b2[..., 1])
        cw = tf.maximum(b1_x2, b2_x2) - tf.minimum(b1_x1, b2_x1)
        ch = tf.maximum(b1_y2, b2_y2) - tf.minimum(b1_y1, b2_y1)
        c_diag_sq = tf.square(cw) + tf.square(ch) + 1e-7
        
        # WIoU v1 : L_wiou = R_wiou * (1 - IoU)
        # On limite l'exponentielle pour la stabilité numérique
        r_wiou = tf.exp(tf.minimum(dist_sq / c_diag_sq, 10.0))
        return r_wiou * (1.0 - iou)

    # --- 3. Objectness Loss (Weighted BCE) ---
    obj_t = y_true[..., 4]
    obj_p = tf.clip_by_value(y_pred[..., 4], 1e-7, 1.0 - 1e-7)
    
    bce = - (obj_t * tf.math.log(obj_p) + (1.0 - obj_t) * tf.math.log(1.0 - obj_p))
    
    # On met le paquet sur la présence d'objet (Obj=5) 
    # et on ignore le bruit de fond (NoObj=0.1)
    loss_obj = 5.0 * (tf.reduce_sum(bce * mask_obj) / num_obj)
    loss_noobj = 0.1 * tf.reduce_mean(bce * mask_noobj)

    # --- 4. Class Loss ---
    cls_t = y_true[..., 5:]
    cls_p = tf.clip_by_value(y_pred[..., 5:], 1e-7, 1.0 - 1e-7)
    bce_cls = - (cls_t * tf.math.log(cls_p) + (1.0 - cls_t) * tf.math.log(1.0 - cls_p))
    # On normalise par le nombre de classes
    loss_cls = 1.0 * (tf.reduce_sum(bce_cls * mask_obj[..., tf.newaxis]) / (num_obj * tf.cast(NUM_CLASSES, tf.float32)))

    # --- 5. Box Loss (Réduite pour le début) ---
    # On baisse à 2.0 pour laisser le modèle "respirer" et trouver les objets
    loss_wiou = 2.0 * (tf.reduce_sum(calculate_wiou_loss(true_boxes_glob, pred_boxes_glob, mask_obj) * mask_obj) / num_obj)

    return loss_wiou + loss_obj + loss_noobj + loss_cls
