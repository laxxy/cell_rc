'''from pathlib import Path

import tensorflow as tf
from tensorflow import keras

modelkeras.models.load_model("models/blood_cell_classifier")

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
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)

fine_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[checkpoint_cb, reduce_lr, early_stop],
)

# --- Evaluate on validation set and print classification report ---
val_images = []
val_labels = []
for images, labels in val_ds.unbatch().batch(256):
    preds = model.predict(images)
    val_images.append(preds)
    val_labels.append(labels.numpy())'''