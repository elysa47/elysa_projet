from dataset import create_dataset
from model import build_model
from loss import yolo_loss
import tensorflow as tf
import numpy as np
from metrics import calculate_map, calculate_recall
from nms import decode_prediction, nms

class YOLOEvalCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data, interval=1):
        super().__init__()
        self.validation_data = validation_data
        self.interval = interval

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.interval != 0:
            return

        all_preds = []
        all_targets = []

        print("\n🔍 Evaluating mAP & Recall...")
        for batch_imgs, batch_targets in self.validation_data:
            preds = self.model.predict(batch_imgs, verbose=0)
            
            # For each image in batch
            for i in range(preds.shape[0]):
                # Decode prediction
                decoded_preds = decode_prediction(preds[i], obj_threshold=0.3)
                final_preds = nms(decoded_preds, iou_threshold=0.5)
                
                # Decode ground truth
                decoded_targets = []
                target_grid = batch_targets[i].numpy()
                for y in range(target_grid.shape[0]):
                    for x in range(target_grid.shape[1]):
                        if target_grid[y, x, 4] > 0.5:
                            cls_id = np.argmax(target_grid[y, x, 5:])
                            box = target_grid[y, x, 0:4]
                            decoded_targets.append([cls_id, box[0], box[1], box[2], box[3]])
                
                all_preds.extend(final_preds)
                all_targets.extend(decoded_targets)

        mAP = calculate_map(all_preds, all_targets)
        recall = calculate_recall(all_preds, all_targets)
        
        print(f"📊 Epoch {epoch+1} - mAP: {mAP:.4f} - Recall: {recall:.4f}")
        logs["mAP"] = mAP
        logs["recall"] = recall

# ---------------- DATA ----------------
train_ds = create_dataset("train")
val_ds = create_dataset("valid")

# ---------------- MODEL ----------------
model = build_model()

# ---------------- COMPILE ----------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=yolo_loss,
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="obj_acc", threshold=0.5),
        tf.keras.metrics.Precision(name="obj_prec", thresholds=0.5),
        tf.keras.metrics.Recall(name="obj_recall", thresholds=0.5)
    ]
)

# ---------------- CALLBACKS ----------------
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "best_model.h5",
        save_best_only=True,
        monitor="val_loss",
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=3,
        factor=0.5,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    YOLOEvalCallback(val_ds, interval=1)
]

# ---------------- TRAIN ----------------
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=callbacks,
    verbose=1
)