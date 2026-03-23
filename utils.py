# ==========================================
# utils.py (loss simple)
# ==========================================

import tensorflow as tf

class YOLOLoss(tf.keras.losses.Loss):
    def call(self, y_true, y_pred):
        return tf.reduce_mean(tf.abs(y_true - y_pred))  # placeholder simple loss




#import tensorflow as tf

# =====================================================
# 1. IoU FUNCTIONS
# =====================================================

def bbox_iou(box1, box2):
    """
    box format: [x, y, w, h] (center format)
    """

    b1_x1 = box1[..., 0] - box1[..., 2] / 2
    b1_y1 = box1[..., 1] - box1[..., 3] / 2
    b1_x2 = box1[..., 0] + box1[..., 2] / 2
    b1_y2 = box1[..., 1] + box1[..., 3] / 2

    b2_x1 = box2[..., 0] - box2[..., 2] / 2
    b2_y1 = box2[..., 1] - box2[..., 3] / 2
    b2_x2 = box2[..., 0] + box2[..., 2] / 2
    b2_y2 = box2[..., 1] + box2[..., 3] / 2

    inter_x1 = tf.maximum(b1_x1, b2_x1)
    inter_y1 = tf.maximum(b1_y1, b2_y1)
    inter_x2 = tf.minimum(b1_x2, b2_x2)
    inter_y2 = tf.minimum(b1_y2, b2_y2)

    inter_area = tf.maximum(inter_x2 - inter_x1, 0) * tf.maximum(inter_y2 - inter_y1, 0)

    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

    union = b1_area + b2_area - inter_area + 1e-7

    return inter_area / union


# =====================================================
# 2. CIOU LOSS
# =====================================================

def ciou_loss(y_true, y_pred):
    """
    Simplified CIoU
    """

    iou = bbox_iou(y_true, y_pred)

    center_dist = tf.reduce_sum(tf.square(y_true[..., :2] - y_pred[..., :2]), axis=-1)

    return 1 - iou + 0.1 * center_dist


# =====================================================
# 3. YOLO LOSS CLASS
# =====================================================

class YOLOv8Loss(tf.keras.losses.Loss):

    def __init__(self, num_classes=20, lambda_box=7.5, lambda_obj=1.0, lambda_cls=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls

        self.bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def call(self, y_true, y_pred):

        # =================================================
        # split predictions
        # =================================================
        pred_box = y_pred[..., :4]
        pred_obj = y_pred[..., 4:5]
        pred_cls = y_pred[..., 5:]

        true_box = y_true[..., :4]
        true_obj = y_true[..., 4:5]
        true_cls = y_true[..., 5:]

        # =================================================
        # BOX LOSS (CIoU)
        # =================================================
        box_loss = tf.reduce_mean(ciou_loss(true_box, pred_box))

        # =================================================
        # OBJECTNESS LOSS
        # =================================================
        obj_loss = self.bce(true_obj, pred_obj)

        # =================================================
        # CLASS LOSS
        # =================================================
        cls_loss = self.bce(true_cls, pred_cls)

        # =================================================
        # TOTAL LOSS
        # =================================================
        total_loss = (
            self.lambda_box * box_loss +
            self.lambda_obj * obj_loss +
            self.lambda_cls * cls_loss
        )

        return total_loss