# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
# import matplotlib.pyplot as plt

# # -------- DATASET PATHS --------
# train_dir  = "dataset/train"
# val_dir    = "dataset/val"
# IMG_SIZE   = (224, 224)
# BATCH_SIZE = 32

# # -------- DATA AUGMENTATION --------
# train_datagen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=20,
#     zoom_range=0.15,
#     width_shift_range=0.15,
#     height_shift_range=0.15,
#     horizontal_flip=True,
#     fill_mode="nearest"
# )

# val_datagen = ImageDataGenerator(rescale=1./255)

# train_gen = train_datagen.flow_from_directory(
#     train_dir,
#     target_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     class_mode="categorical"
# )

# val_gen = val_datagen.flow_from_directory(
#     val_dir,
#     target_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     class_mode="categorical"
# )

# # -------- MODEL --------
# base_model = tf.keras.applications.EfficientNetB0(
#     include_top=False,
#     input_shape=(224,224,3),
#     weights="imagenet"
# )

# base_model.trainable = False

# model = tf.keras.models.Sequential([
#     base_model,
#     tf.keras.layers.GlobalAveragePooling2D(),
#     tf.keras.layers.Dropout(0.4),
#     tf.keras.layers.Dense(train_gen.num_classes, activation='softmax')
# ])

# model.compile(
#     optimizer="adam",
#     loss="categorical_crossentropy",
#     metrics=["accuracy"]
# )

# model.summary()

# # -------- CALLBACKS --------
# checkpoint = ModelCheckpoint(
#     "skin_model.h5",
#     monitor="val_accuracy",
#     save_best_only=True,
#     verbose=1
# )

# early_stop = EarlyStopping(
#     monitor="val_accuracy",
#     patience=8,
#     restore_best_weights=True
# )

# # -------- TRAIN --------
# history = model.fit(
#     train_gen,
#     validation_data=val_gen,
#     epochs=40,
#     callbacks=[checkpoint, early_stop]
# )

# # -------- SAVE CLASS LABELS --------
# import json
# with open("labels.json","w") as f:
#     json.dump(train_gen.class_indices, f)

# print("Training complete!")


import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json

DATASET_PATH = "train"
IMG_SIZE = (224,224)
BATCH_SIZE = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    input_shape=(224,224,3),
    weights="imagenet"
)

base_model.trainable = False

model = tf.keras.models.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(train_gen.num_classes, activation='softmax')
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(train_gen, validation_data=val_gen, epochs=20)

model.save("skin_model.h5")

with open("labels.json","w") as f:
    json.dump(train_gen.class_indices,f)

print("Model training complete!")
