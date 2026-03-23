import tensorflow as tf
import cv2
import numpy as np
import glob
import os

IMG_SIZE = 640
NUM_CLASSES = 30


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img / 255.0


def load_label(path):
    boxes = []

    if not os.path.exists(path):
        return np.empty((0, 5), dtype=np.float32)

    with open(path, "r") as f:
        lines = f.readlines()

    if len(lines) == 0:
        return np.empty((0, 5), dtype=np.float32)

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        try:
            cls, x, y, w, h = map(float, parts)
            boxes.append([cls, x, y, w, h])
        except:
            continue

    if len(boxes) == 0:
        return np.empty((0, 5), dtype=np.float32)

    return np.array(boxes, dtype=np.float32)


def generator(split="train"):
    imgs = sorted(glob.glob(f"data/{split}/images/*.*"))
    grid_size = IMG_SIZE // 16

    for img_path in imgs:
        lbl_path = img_path.replace("images", "labels").rsplit(".", 1)[0] + ".txt"

        img = load_image(img_path)
        if img is None:
            continue

        boxes = load_label(lbl_path)
        
        # Grid encoded target: (grid, grid, 5 + NUM_CLASSES)
        # Format: [x, y, w, h, objectness, cls0, cls1, ...]
        target = np.zeros((grid_size, grid_size, 5 + NUM_CLASSES), dtype=np.float32)

        for box in boxes:
            cls, x, y, w, h = box
            
            # YOLO labels are typically [class, x_center, y_center, width, height]
            # all normalized to [0, 1]
            grid_x = int(x * grid_size)
            grid_y = int(y * grid_size)

            if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                # We use the first 4 for [x, y, w, h]
                target[grid_y, grid_x, 0:4] = [x, y, w, h]
                # Index 4 is objectness
                target[grid_y, grid_x, 4] = 1.0
                # Index 5+ are classes (one-hot)
                if 0 <= int(cls) < NUM_CLASSES:
                    target[grid_y, grid_x, 5 + int(cls)] = 1.0

        yield img.astype(np.float32), target


def create_dataset(split="train", batch=8):
    grid_size = IMG_SIZE // 16
    ds = tf.data.Dataset.from_generator(
        lambda: generator(split),
        output_signature=(
            tf.TensorSpec((IMG_SIZE, IMG_SIZE, 3), tf.float32),
            tf.TensorSpec((grid_size, grid_size, 5 + NUM_CLASSES), tf.float32)
        )
    )

    return ds.shuffle(100).batch(batch).prefetch(tf.data.AUTOTUNE)