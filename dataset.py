import tensorflow as tf
import os
import numpy as np

from config import IMG_SIZE, NUM_CLASSES, BATCH_SIZE
GRID_SIZE = 26 # 416 // 16

def load_and_preprocess_image(path):
    # Lecture rapide native TensorFlow
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return tf.cast(img, tf.float32) / 255.0

# Liste des 5 meilleures classes identifiées
ELITE_CLASSES = [0, 1, 2, 3, 4]
# On utilise directement l'ID du fichier car le nettoyage physique a été fait
CLASS_MAPPING = {i: i for i in range(5)}

def get_label_data(split):
    # split sera "train", "val" ou "test"
    if split == "valid": split = "val"
    
    img_dir = f"Data_yolov8/images/{split}"
    lbl_dir = f"Data_yolov8/labels/{split}"
    
    img_paths = []
    labels = []
    
    if not os.path.exists(img_dir):
        return [], []

    files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"Loading labels for {split}...")
    for f in files:
        img_path = os.path.join(img_dir, f)
        lbl_path = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
        
        target = np.zeros((GRID_SIZE, GRID_SIZE, 5 + NUM_CLASSES), dtype=np.float32)
        
        # On ne charge l'image que si elle a un fichier label (puisqu'on a supprimé les vides)
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f_lbl:
                has_obj = False
                for line in f_lbl:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, x, y, w, h = map(float, parts)
                        cls_id = int(cls)
                        if cls_id in CLASS_MAPPING:
                            has_obj = True
                            gx = int(x * GRID_SIZE)
                            gy = int(y * GRID_SIZE)
                            if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
                                tx = x * GRID_SIZE - gx
                                ty = y * GRID_SIZE - gy
                                target[gy, gx, 0:4] = [tx, ty, np.sqrt(w), np.sqrt(h)]
                                target[gy, gx, 4] = 1.0 # Objectness
                                target[gy, gx, 5 + cls_id] = 1.0
                
                if has_obj:
                    img_paths.append(img_path)
                    labels.append(target)
        
    return img_paths, labels

def augment(image, target):
    # 1. Random Horizontal Flip
    if tf.random.uniform([]) > 0.5:
        image = tf.image.flip_left_right(image)
        # On inverse la grille sur l'axe x (axis 1)
        # target format: [GRID_H, GRID_W, 5+NUM_CLASSES]
        target = tf.reverse(target, axis=[1])
        
        # Le tx (index 0) doit être inversé : flipped_tx = 1.0 - tx
        tx = target[..., 0]
        obj_mask = target[..., 4]
        # On ne change tx que là où il y a un objet
        new_tx = (1.0 - tx) * obj_mask
        
        # Reconstruction avec le nouveau tx
        other_parts = target[..., 1:]
        target = tf.concat([new_tx[..., tf.newaxis], other_parts], axis=-1)
    
    # 2. Augmentations de couleur sécurisées
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.image.random_saturation(image, lower=0.9, upper=1.1)
    
    return image, target

def create_dataset(split="train", batch=BATCH_SIZE):
    img_paths, labels = get_label_data(split)
    
    if not img_paths:
        return tf.data.Dataset.from_tensor_slices(([], []))

    path_ds = tf.data.Dataset.from_tensor_slices(img_paths)
    label_ds = tf.data.Dataset.from_tensor_slices(labels)
    
    image_ds = path_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = tf.data.Dataset.zip((image_ds, label_ds))
    
    if split == "train":
        ds = ds.shuffle(100)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds
