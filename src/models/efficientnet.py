import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, RandomFlip, RandomRotation, RandomZoom, RandomContrast
from tensorflow.keras import Model, Sequential

def build_efficientnet(num_classes, image_size=(224,224), freeze_base=True, augment=True, lr=1e-4):
    inputs = Input(shape=(image_size[0], image_size[1], 3))
    x = inputs
    if augment:
        x = Sequential([
            RandomFlip("horizontal"),
            RandomRotation(0.1),
            RandomZoom(0.1),
            RandomContrast(0.1)
        ])(x)

    base = EfficientNetB0(weights="imagenet", include_top=False, input_tensor=x)
    base.trainable = not freeze_base

    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.2)(x)
    outputs = Dense(num_classes, activation=None)(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")]
    )
    return model
