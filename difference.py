from tensorflow import keras
import tensorflow as tf
import pandas as pd
import pathlib
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

project_root = pathlib.Path(__file__).resolve().parent.parent

DATA_DIR = project_root/"cell_rc"

# load your trained model
model = keras.models.load_model("best_model.h5")

NEW_DATA_DIR = "/path/to/new_dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

new_ds = tf.keras.preprocessing.image_dataset_from_directory(
    NEW_DATA_DIR,
    labels=None,              # ⚠️ No labels
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

predictions = model.predict(new_ds)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.concatenate([y.numpy() for x, y in new_ds], axis=0)

matches = predicted_classes == true_classes
mismatches = ~matches

print(f"✅ Correct predictions: {matches.sum()} / {len(matches)}")
print(f"❌ Incorrect predictions: {mismatches.sum()} / {len(matches)}")

file_paths = new_ds.file_paths

results = []
for path, true, pred, is_match in zip(file_paths, true_classes, predicted_classes, matches):
    results.append({
        "image": path,
        #"true_label": class_names[true],
        #"pred_label": class_names[pred],
        "match": bool(is_match)
    })

df = pd.DataFrame(results)
df.to_csv("blood_cell_test_results.csv", index=False)
print(df.head())

# get first 10 mismatches
wrong = df[df["match"] == False].head(10)

for i, row in wrong.iterrows():
    img = tf.keras.utils.load_img(row["image"], target_size=IMG_SIZE)
    plt.imshow(img)
    plt.title(f"True: {row['true_label']}  |  Predicted: {row['pred_label']}")
    plt.axis("off")
    plt.show()

print(classification_report(true_classes, pred_classes, target_names=class_names))

cm = confusion_matrix(true_classes, pred_classes)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()