# =========================================================
# MobileNetV3 Small + YOLOv8-like Detection (with P2, P3, P4, P5)
# Works offline in VS Code (TensorFlow/Keras)
# =========================================================

import tensorflow as tf
from tensorflow.keras import layers, Model

# ---------------------------------------------------------
# 1. Backbone: MobileNetV3 Small (Feature Extraction)
# ---------------------------------------------------------

def build_backbone(input_shape=(640, 640, 3)):
    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights=None  # offline
    )

    # Inspect layers with: base_model.summary()

    # Extract features by spatial size
    P2 = base_model.get_layer("expanded_conv_2/Add").output   # ~160x160
    P3 = base_model.get_layer("expanded_conv_3/Add").output   # ~80x80
    P4 = base_model.get_layer("expanded_conv_8/Add").output   # ~40x40
    P5 = base_model.get_layer("expanded_conv_12/Add").output  # ~20x20

    return Model(inputs=base_model.input, outputs=[P2, P3, P4, P5])

# ---------------------------------------------------------
# 2. Conv Block
# ---------------------------------------------------------

def conv_block(x, filters, k=1, s=1):
    x = layers.Conv2D(filters, k, s, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    return x

# ---------------------------------------------------------
# 3. Neck (FPN + PAN simplified)
# ---------------------------------------------------------

def build_neck(P2, P3, P4, P5):
    # Channel alignment
    P2 = conv_block(P2, 128, 1)
    P3 = conv_block(P3, 256, 1)
    P4 = conv_block(P4, 512, 1)
    P5 = conv_block(P5, 1024, 1)

    # Top-down (FPN)
    P5_up = layers.UpSampling2D()(P5)
    P4 = layers.Concatenate()([P4, P5_up])
    P4 = conv_block(P4, 512, 3)

    P4_up = layers.UpSampling2D()(P4)
    P3 = layers.Concatenate()([P3, P4_up])
    P3 = conv_block(P3, 256, 3)

    P3_up = layers.UpSampling2D()(P3)
    P2 = layers.Concatenate()([P2, P3_up])
    P2 = conv_block(P2, 128, 3)

    # Bottom-up (PAN)
    P2_down = conv_block(P2, 256, 3, 2)
    P3 = layers.Concatenate()([P3, P2_down])
    P3 = conv_block(P3, 256, 3)

    P3_down = conv_block(P3, 512, 3, 2)
    P4 = layers.Concatenate()([P4, P3_down])
    P4 = conv_block(P4, 512, 3)

    P4_down = conv_block(P4, 1024, 3, 2)
    P5 = layers.Concatenate()([P5, P4_down])
    P5 = conv_block(P5, 1024, 3)

    return P2, P3, P4, P5

# ---------------------------------------------------------
# 4. Detection Head (YOLO-like simplified)
# ---------------------------------------------------------

def detection_head(x, num_classes):
    x = conv_block(x, 256, 3)
    output = layers.Conv2D(num_classes + 5, 1)(x)
    return output

# ---------------------------------------------------------
# 5. Full Model
# ---------------------------------------------------------

def build_model(num_classes, input_shape=(640, 640, 3)):
    backbone = build_backbone(input_shape)
    P2, P3, P4, P5 = backbone.output

    P2, P3, P4, P5 = build_neck(P2, P3, P4, P5)

    out_P2 = detection_head(P2, num_classes)
    out_P3 = detection_head(P3, num_classes)
    out_P4 = detection_head(P4, num_classes)
    out_P5 = detection_head(P5, num_classes)

    return Model(inputs=backbone.input, outputs=[out_P2, out_P3, out_P4, out_P5])

# ---------------------------------------------------------
# 6. Test run
# ---------------------------------------------------------

if __name__ == "__main__":
    model = build_model(num_classes=20)
    model.summary()

    dummy = tf.random.normal((1, 640, 640, 3))
    outputs = model(dummy)

    for i, out in enumerate(outputs):
        print(f"Output P{i+2} shape:", out.shape)
