import tensorflow as tf
from tensorflow.keras import layers

from config import IMG_SIZE, NUM_CLASSES

def conv_block(x, filters, kernel_size=3, strides=1, act=True):
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if act:
        x = layers.Activation("swish")(x)
    return x

def bottleneck(x, filters, shortcut=True):
    y = conv_block(x, filters, kernel_size=3)
    y = conv_block(y, filters, kernel_size=3)
    return layers.Add()([x, y]) if shortcut else y

def c2f(x, filters, n=1):
    """Cross Stage Partial Bottleneck with 2 convolutions (YOLOv8 style)"""
    c = filters // 2
    x1 = conv_block(x, c, kernel_size=1)
    x2 = conv_block(x, c, kernel_size=1)
    
    for _ in range(n):
        x2 = bottleneck(x2, c, shortcut=True)
        
    return conv_block(layers.Concatenate()([x1, x2]), filters, kernel_size=1)

def sppf(x, filters, k=5):
    """Spatial Pyramid Pooling - Fast"""
    c_ = filters // 2
    x = conv_block(x, c_, kernel_size=1)
    m = layers.MaxPooling2D(pool_size=k, strides=1, padding="same")(x)
    m2 = layers.MaxPooling2D(pool_size=k, strides=1, padding="same")(m)
    m3 = layers.MaxPooling2D(pool_size=k, strides=1, padding="same")(m2)
    return conv_block(layers.Concatenate()([x, m, m2, m3]), filters, kernel_size=1)

def cbam_block(x, filters, kernel_size=7):
    """CBAM (Convolutional Block Attention Module) implementation in Keras"""
    # 1. CHANNEL ATTENTION
    # Utilisation du Max et de l'Average Pooling
    avg_pool = layers.GlobalAveragePooling2D()(x)
    max_pool = layers.GlobalMaxPooling2D()(x)
    
    # Reshape pour le traitement partagé (Shared MLP)
    avg_pool = layers.Reshape((1, 1, filters))(avg_pool)
    max_pool = layers.Reshape((1, 1, filters))(max_pool)
    
    # MLP partagé (Shared Layers)
    shared_layer_1 = layers.Dense(filters // 8, activation='relu', kernel_initializer='he_normal', use_bias=True)
    shared_layer_2 = layers.Dense(filters, kernel_initializer='he_normal', use_bias=True)
    
    avg_out = shared_layer_2(shared_layer_1(avg_pool))
    max_out = shared_layer_2(shared_layer_1(max_pool))
    
    # Fusion et activation
    channel_attn = layers.Add()([avg_out, max_out])
    channel_attn = layers.Activation('sigmoid')(channel_attn)
    x = layers.Multiply()([x, channel_attn])
    
    # 2. SPATIAL ATTENTION
    avg_spatial = tf.reduce_mean(x, axis=-1, keepdims=True)
    max_spatial = tf.reduce_max(x, axis=-1, keepdims=True)
    
    spatial_feat = layers.Concatenate()([avg_spatial, max_spatial])
    # Une seule convolution 7x7 pour localiser l'attention spatiale
    spatial_attn = layers.Conv2D(1, kernel_size, padding='same', activation='sigmoid', use_bias=False)(spatial_feat)
    
    return layers.Multiply()([x, spatial_attn])

def build_model():
    base = tf.keras.applications.MobileNetV3Small(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Couches pour MobileNetV3Small (416x416)
    p3 = base.get_layer("expanded_conv_2/Add").output  # 52x52
    p4 = base.get_layer("expanded_conv_7/Add").output  # 26x26
    p5 = base.get_layer("expanded_conv_10/Add").output # 13x13

    # SPPF au sommet du Backbone
    p5 = sppf(p5, 256)

    # --- Neck (PANet avec blocs C2f) ---
    # Top-Down
    p5_up = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(p5)
    p4_td = layers.Concatenate()([p4, p5_up])
    p4_td = c2f(p4_td, 128, n=1)
    
    p4_up = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(p4_td)
    p3_td = layers.Concatenate()([p3, p4_up])
    p3_td = c2f(p3_td, 64, n=1)

    # Bottom-Up
    p3_down = layers.Conv2D(64, 3, strides=2, padding="same", activation="swish")(p3_td)
    p4_out = layers.Concatenate()([p4_td, p3_down])
    p4_out = c2f(p4_out, 128, n=1)
    
    p4_down = layers.Conv2D(128, 3, strides=2, padding="same", activation="swish")(p4_out)
    p5_out = layers.Concatenate()([p5, p4_down])
    p5_out = c2f(p5_out, 256, n=1)

    # Head de prédiction (GRID_SIZE=40)
    # On ramène tout sur la grille 40x40
    p5_up_final = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(p5_out)
    merged = layers.Concatenate()([p4_out, p5_up_final])
    
    x = c2f(merged, 256, n=2)
    x = cbam_block(x, 256)
    
    x = conv_block(x, 128, kernel_size=3)
    
    # Couche de sortie avec initialisation spécifique
    # On initialise le biais de l'objectness (index 4) à une valeur négative
    # pour que le modèle commence par prédire "pas d'objet" partout.
    output_layer = layers.Conv2D(
        5 + NUM_CLASSES,
        1,
        padding="same",
        activation="sigmoid",
        bias_initializer=tf.constant_initializer(-4.0) # Le "secret" pour stabiliser YOLO
    )(x)

    return tf.keras.Model(base.input, output_layer)
