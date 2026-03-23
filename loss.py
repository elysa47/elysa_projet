import tensorflow as tf


def yolo_loss(y_true, y_pred):
    # sécurité shape
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Objectness loss
    # Use 4:5 to keep trailing dimension (B, 20, 20, 1) 
    # so binary_crossentropy returns (B, 20, 20)
    obj_t = y_true[..., 4:5]
    obj_p = y_pred[..., 4:5]
    obj_loss = tf.keras.losses.binary_crossentropy(obj_t, obj_p)

    # Mask for grid cells with an object (B, 20, 20)
    mask = tf.cast(y_true[..., 4] > 0.5, tf.float32)

    # Box loss (only where there is an object)
    box_t = y_true[..., 0:4]
    box_p = y_pred[..., 0:4]
    # L2 loss: [B, 20, 20, 4] -> [B, 20, 20]
    box_loss = tf.reduce_mean(tf.square(box_t - box_p), axis=-1)
    box_loss = box_loss * mask

    # Classification loss (only where there is an object)
    cls_t = y_true[..., 5:]
    cls_p = y_pred[..., 5:]
    # binary_crossentropy on [B, 20, 20, 30] -> [B, 20, 20]
    cls_loss = tf.keras.losses.binary_crossentropy(cls_t, cls_p)
    cls_loss = cls_loss * mask

    # Total loss: Mean of the sum of losses at each grid cell
    return tf.reduce_mean(obj_loss + box_loss + cls_loss)