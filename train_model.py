from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

project_root = Path(__file__).resolve().parent.parent

# --- SETTINGS ---
DATA_DIR = project_root/"cell_rc"   # change this
IMG_SIZE = (1024, 768)
BATCH_SIZE = 32
NUM_CLASSES = 3              # change if you have more classes
AUTOTUNE = tf.data.AUTOTUNE
EPOCHS = 25

# --- Create tf.data datasets from directories ---
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR / "data/train",
    labels="inferred",
    label_mode="int",   # "int" if you want sparse categorical
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR / "data/val",
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- Build model: Transfer learning (EfficientNetB0) ---
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=IMG_SIZE + (3,),
)
base_model.trainable = False  # freeze for initial training

inputs = keras.Input(shape=IMG_SIZE + (3,))

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
])


x = data_augmentation(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = keras.Model(inputs, outputs)


model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

model.save("model/blood_cell_classifier")


# --- Callbacks ---
checkpoint_cb = keras.callbacks.ModelCheckpoint("best_model.h5", save_best_only=True, monitor="val_accuracy")
reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)

# --- Train (stage 1: head training) ---
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb, reduce_lr, early_stop],
)

# --- Fine-tuning stage (unfreeze some layers) ---
base_model.trainable = True
# optionally only unfreeze top layers:
for layer in base_model.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

fine_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[checkpoint_cb, reduce_lr, early_stop],
)

model.save("model/blood_cell_classifier")

# --- Evaluate on validation set and print classification report ---
val_images = []
val_labels = []
for images, labels in val_ds.unbatch().batch(256):
    preds = model.predict(images)
    val_images.append(preds)
    val_labels.append(labels.numpy())