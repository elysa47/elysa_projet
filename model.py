import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = 640
NUM_CLASSES = 30

def build_model():
    # MobileNetV3Large is much stronger for 30 classes
    base = tf.keras.applications.MobileNetV3Large(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Base output is typically 20x20 for 640 input (stride 32)
    x = base.output

    # Adding an UpSampling layer to reach 40x40 grid
    # This helps detecting small leaf spots
    x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
    
    x = layers.Conv2D(256, 3, padding="same", activation="swish")(x)
    x = layers.Conv2D(256, 3, padding="same", activation="swish")(x)

    # Output grid: 40x40x35
    out = layers.Conv2D(
        5 + NUM_CLASSES,
        1,
        padding="same",
        activation="sigmoid"
    )(x)

    return tf.keras.Model(base.input, out)
