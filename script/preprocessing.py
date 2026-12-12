
import tensorflow as tf
import os

dataset_path = r"C:\Users\HP\.vscode\PlantHealth_AI\dataset\Plantvillage dataset\color"

# Load images from dataset
dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    image_size=(128, 128),
    batch_size=32,
    label_mode="int",
    shuffle=True
)

print("Dataset loaded successfully!")

print("Total classes:", len(dataset.class_names))
print("Class names:", dataset.class_names)

# Normalize images
normalization_layer = tf.keras.layers.Rescaling(1./255)

dataset = dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

print("Image normalization completed!")

# Check one batch
for images, labels in dataset.take(1):
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())
