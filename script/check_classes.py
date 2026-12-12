
import tensorflow as tf
import os

dataset_path = r"C:\Users\HP\.vscode\PlantHealth_AI\dataset\plantvillage dataset\color"

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(96, 96),
    batch_size=32
)

print("\n===== TRAINING CLASS NAMES =====")

for index, name in enumerate(train_ds.class_names):
    print(index, ":", name)

print("\nTotal classes:", len(train_ds.class_names))
