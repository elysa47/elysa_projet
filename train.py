import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from dataset import create_dataset
from model import build_model
from loss import yolo_loss
import numpy as np
from metrics import calculate_map, calculate_map_50_95, calculate_recall
from nms import decode_prediction, nms
from config import BATCH_SIZE, EPOCHS, LEARNING_RATE, NUM_CLASSES

# --- CALLBACK : Warmup LR Scheduler ---
class WarmupLRScheduler(tf.keras.callbacks.Callback):
    def __init__(self, warmup_epochs, target_lr):
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.target_lr = target_lr

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = (epoch + 1) * (self.target_lr / self.warmup_epochs)
            tf.keras.backend.set_value(self.model.optimizer.lr, lr)
            print(f"\nWarmup: LR set to {lr:.6f}")

class SaveEpochCallback(tf.keras.callbacks.Callback):
    def __init__(self, filename="last_epoch.txt"):
        super().__init__()
        self.filename = filename

    def on_epoch_end(self, epoch, logs=None):
        with open(self.filename, "w") as f:
            f.write(str(epoch + 1))

class YOLOEvalCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data, interval=1):
        super().__init__()
        self.validation_data = validation_data
        self.interval = interval

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.interval != 0: return

        all_preds = []
        all_targets = []

        print("\nEvaluating mAP and Recall...")
        for batch_imgs, batch_targets in self.validation_data:
            preds = self.model(batch_imgs, training=False).numpy()
            for i in range(preds.shape[0]):
                decoded_preds = decode_prediction(preds[i], obj_threshold=0.3)
                final_preds = nms(decoded_preds, iou_threshold=0.5)
                
                img_targets = []
                target_grid = batch_targets[i].numpy()
                grid_h, grid_w = target_grid.shape[0], target_grid.shape[1]
                
                for y in range(grid_h):
                    for x in range(grid_w):
                        if target_grid[y, x, 4] > 0.5:
                            cls_id = np.argmax(target_grid[y, x, 5:])
                            tx, ty, w, h = target_grid[y, x, 0:4]
                            bx = (x + tx) / grid_w
                            by = (y + ty) / grid_h
                            img_targets.append([cls_id, bx, by, w, h])
                
                all_preds.append(final_preds)
                all_targets.append(img_targets)

        mAP50 = calculate_map(all_preds, all_targets, num_classes=NUM_CLASSES, iou_threshold=0.5)
        mAP50_95 = calculate_map_50_95(all_preds, all_targets, num_classes=NUM_CLASSES)
        recall = calculate_recall(all_preds, all_targets)
        
        print(f"Epoch {epoch+1} - mAP50: {mAP50:.4f} - mAP50-95: {mAP50_95:.4f} - Recall: {recall:.4f}")

# ---------------- DATA ----------------
train_ds = create_dataset("train", batch=BATCH_SIZE)
val_ds = create_dataset("valid", batch=BATCH_SIZE)

# ---------------- MODEL ----------------
model = build_model()
checkpoint_to_load = "last_model.h5"
initial_epoch = 0

if os.path.exists(checkpoint_to_load):
    print(f"\nRecuperation de l'entrainement depuis {checkpoint_to_load}...")
    try:
        # expect_partial car l'architecture a changé (C2f, SPPF)
        model.load_weights(checkpoint_to_load).expect_partial()
        
        if os.path.exists("last_epoch.txt"):
            with open("last_epoch.txt", "r") as f:
                initial_epoch = int(f.read().strip())
        
        print(f"Etat restaure. Reprise a l'epoque {initial_epoch + 1}")
    except Exception as e:
        print(f"Erreur lors de la recuperation : {e}. On repart de zero.")

# ---------------- COMPILE ----------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss=yolo_loss
)

# ---------------- CALLBACKS ----------------
callbacks = [
    WarmupLRScheduler(warmup_epochs=3, target_lr=LEARNING_RATE),
    SaveEpochCallback(),
    tf.keras.callbacks.ModelCheckpoint(
        "best_model.h5", save_best_only=True, monitor="val_loss", mode="min", verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint("last_model.h5", save_best_only=False, verbose=0),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, verbose=1),
    YOLOEvalCallback(val_ds, interval=1)
]

# ---------------- TRAIN ----------------
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    initial_epoch=initial_epoch,
    callbacks=callbacks,
    verbose=1
)
