import tensorflow as tf
import numpy as np
from dataset import create_dataset
from model import build_model
from nms import decode_prediction, nms
from metrics import calculate_map, calculate_recall
from config import BATCH_SIZE
import os

print("🔄 Chargement de 'last_model.h5'...")
model = build_model()
if os.path.exists("last_model.h5"):
    model.load_weights("last_model.h5")
    print("✅ Modèle chargé.")
else:
    print("❌ Fichier 'last_model.h5' non trouvé.")
    exit()

print("📂 Préparation du jeu de validation...")
val_ds = create_dataset("valid", batch=BATCH_SIZE)

all_preds = []
all_targets = []

print("🔍 Évaluation en cours (mAP & Recall)...")
for batch_imgs, batch_targets in val_ds:
    preds = model(batch_imgs, training=False).numpy()
    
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

mAP = calculate_map(all_preds, all_targets)
recall = calculate_recall(all_preds, all_targets)

print(f"\n📊 --- RÉSULTATS ACTUELS ---")
print(f"mAP (Mean Average Precision) : {mAP:.4f}")
print(f"Recall                       : {recall:.4f}")
print(f"----------------------------")
