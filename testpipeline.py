import tensorflow as tf
import numpy as np

from model import build_model
from dataset import YOLODataset

# =====================================================
# CONFIG
# =====================================================

BATCH_SIZE = 2

# =====================================================
# LOAD DATASET
# =====================================================

print("🔄 Loading dataset...")

train_ds = YOLODataset(
    "data/train/images",
    "data/train/labels",
    batch_size=BATCH_SIZE
).get_dataset()

# take only 1 batch for testing
batch = next(iter(train_ds))

images, targets = batch

print("✅ Images shape:", images.shape)

# =====================================================
# BUILD MODEL
# =====================================================

print("🔄 Building model...")

model = build_model()

model.summary()

# =====================================================
# FORWARD PASS TEST
# =====================================================

print("🔄 Running forward pass...")

outputs = model(images)

# =====================================================
# CHECK OUTPUTS (P2–P5)
# =====================================================

for i, out in enumerate(outputs):
    print(f"\n📦 Output P{i+2}")
    print("Shape:", out.shape)

# =====================================================
# CHECK TARGETS (P2–P5)
# =====================================================

print("\n🎯 Targets keys:")
for k, v in targets.items():
    print(k, "->", v.shape)

print("\n✅ PIPELINE TEST COMPLETED SUCCESSFULLY")