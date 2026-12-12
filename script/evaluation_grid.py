
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split


# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "plantvillage dataset" / "color"
)

MODEL_PATH = BASE_DIR / "best_mobilenet_plant.keras"
CLASS_FILE = BASE_DIR / "class_names.txt"

IMAGE_SIZE = 128
NUMBER_OF_IMAGES = 10

print("Starting PlantHealth AI Evaluation...")


# ==========================================
# 2. CHECK FILES
# ==========================================

if not DATASET_PATH.exists():
    raise FileNotFoundError("Dataset folder not found!")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained model not found!")

if not CLASS_FILE.exists():
    raise FileNotFoundError("class_names.txt not found!")


# ==========================================
# 3. LOAD CLASS NAMES
# ==========================================

with open(CLASS_FILE, "r", encoding="utf-8") as file:
    class_names = [
        line.strip()
        for line in file
        if line.strip()
    ]

if len(class_names) != 38:
    raise ValueError("Expected 38 classes!")

print("Classes loaded:", len(class_names))


# ==========================================
# 4. LOAD IMAGE PATHS AND LABELS
# ==========================================

folder_names = sorted([
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

if folder_names != class_names:
    raise ValueError(
        "Dataset folders do not match class_names.txt"
    )

image_paths = []
labels = []

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for class_index, class_name in enumerate(class_names):

    class_folder = DATASET_PATH / class_name

    images = [
    file for file in class_folder.rglob("*")
    if file.is_file()
    and file.suffix.lower() in extensions
]

    for image_path in images:
        image_paths.append(str(image_path))
        labels.append(class_index)

image_paths = np.array(image_paths)
labels = np.array(labels)

print("Total images:", len(image_paths))


# ==========================================
# 5. RECREATE ORIGINAL DATASET SPLIT
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))


# ==========================================
# 6. LOAD EXISTING TRAINED MODEL
# ==========================================

print("\nLoading trained MobileNetV2 model...")

model = tf.keras.models.load_model(
    str(MODEL_PATH)
)

print("Model loaded successfully!")


# ==========================================
# 7. SELECT 10 RANDOM TEST IMAGES
# ==========================================

random.seed(42)

selected_indices = random.sample(
    range(len(X_test)),
    NUMBER_OF_IMAGES
)

selected_paths = X_test[selected_indices]
actual_labels = y_test[selected_indices]


# ==========================================
# 8. PREDICT IMAGES
# ==========================================

images = []
predicted_labels = []
confidences = []

for image_path in selected_paths:

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    image_array = np.array(
        image
    ).astype("float32")

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    prediction = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = np.argmax(prediction)

    confidence = float(
        prediction[predicted_index]
    ) * 100

    images.append(np.array(image))

    predicted_labels.append(predicted_index)

    confidences.append(confidence)


# ==========================================
# 9. CREATE EVALUATION GRID
# ==========================================

fig, axes = plt.subplots(
    2,
    5,
    figsize=(22, 12)
)

fig.suptitle(
    "PlantHealth AI - Evaluation of 10 Test Images",
    fontsize=18,
    fontweight="bold"
)

axes = axes.flatten()

correct_count = 0

for i, ax in enumerate(axes):

    ax.imshow(images[i])

    actual_name = class_names[
        int(actual_labels[i])
    ]

    predicted_name = class_names[
        int(predicted_labels[i])
    ]

    if actual_labels[i] == predicted_labels[i]:
        status = "CORRECT"
        correct_count += 1
    else:
        status = "INCORRECT"

    ax.set_title(
        f"Actual: {actual_name}\n"
        f"Predicted: {predicted_name}\n"
        f"Confidence: {confidences[i]:.2f}%\n"
        f"Result: {status}",
        fontsize=8
    )

    ax.axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.94])


# ==========================================
# 10. SAVE EVALUATION GRID
# ==========================================

OUTPUT_PATH = BASE_DIR / "evaluation_10_images.png"

plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

print("\nEvaluation grid saved!")
print("Location:", OUTPUT_PATH)


# ==========================================
# 11. DISPLAY FINAL RESULTS
# ==========================================

print("\n10 IMAGE EVALUATION REPORT")

for i in range(NUMBER_OF_IMAGES):

    actual_name = class_names[
        int(actual_labels[i])
    ]

    predicted_name = class_names[
        int(predicted_labels[i])
    ]

    print(f"\nImage {i + 1}")
    print("Actual:", actual_name)
    print("Predicted:", predicted_name)
    print("Confidence:", round(confidences[i], 2), "%")

print("\nCorrect predictions:", correct_count, "/ 10")

print("Evaluation completed successfully!")

plt.show()
