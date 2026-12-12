
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset path
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "Plantvillage dataset" / "color"
)

# Load one image
image_path = next(DATASET_PATH.glob("*/*.JPG"), None)

if image_path is None:
    image_path = next(DATASET_PATH.glob("*/*.jpg"), None)

if image_path is None:
    raise FileNotFoundError("No JPG image found in dataset!")

image = tf.keras.utils.load_img(
    image_path,
    target_size=(224, 224)
)

image = tf.keras.utils.img_to_array(image)
image = tf.expand_dims(image, axis=0)

# Augmentation layers
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
])

# Generate augmented images
augmented_images = augmentation(image, training=True)

# Display original and augmented images
plt.figure(figsize=(12, 6))

plt.subplot(2, 3, 1)
plt.imshow(image[0].numpy().astype("uint8"))
plt.title("Original Image")
plt.axis("off")

for i in range(5):
    plt.subplot(2, 3, i + 2)
    plt.imshow(
        tf.clip_by_value(
            augmented_images[0], 0, 255
        ).numpy().astype("uint8")
    )
    plt.title(f"Augmented Image {i + 1}")
    plt.axis("off")

plt.tight_layout()

# Save visualization
OUTPUT_DIR = BASE_DIR / "outputs" / "augmentation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(
    OUTPUT_DIR / "augmentation_samples.png",
    dpi=300
)

plt.show()

print("Augmentation visualization saved successfully!")
