import glob
from dataset import create_dataset

# =========================
# AUTO LOAD DATASET
# =========================
image_paths = sorted(glob.glob("data/train/images/*.jpg"))

label_paths = [
    p.replace("images", "labels").replace(".jpg", ".txt")
    for p in image_paths
]

# =========================
# CREATE DATASET
# =========================
train_ds = create_dataset(image_paths, label_paths, batch_size=8)

# =========================
# TEST
# =========================
for batch_img, batch_label in train_ds.take(1):
    print("Image batch:", batch_img.shape)
    print("Label batch:", batch_label.shape)