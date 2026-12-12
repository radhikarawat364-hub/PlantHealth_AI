
import tensorflow as tf
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# ==================================
# 1. DATASET PATH
# ==================================

dataset_path = r"C:\Users\HP\.vscode\PlantHealth_AI\dataset\Plantvillage dataset\color"

model_path = r"C:\Users\HP\.vscode\plant_disease_model_fast.keras"

# ==================================
# 2. CHECK DATASET
# ==================================

if not os.path.exists(dataset_path):
    raise FileNotFoundError("Dataset folder not found!")

class_names = sorted([
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
])

print("Total classes:", len(class_names))

if len(class_names) != 38:
    raise ValueError("Expected 38 disease classes!")

# ==================================
# 3. LOAD EVALUATION DATA
# ==================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(96, 96),
    batch_size=32,
    shuffle=True
)

# ==================================
# 4. NORMALIZATION
# ==================================

normalization = tf.keras.layers.Rescaling(1./255)

test_ds = test_ds.map(
    lambda images, labels:
    (normalization(images), labels)
)

# ==================================
# 5. LOAD TRAINED MODEL
# ==================================

if not os.path.exists(model_path):
    raise FileNotFoundError("Trained model not found!")

model = tf.keras.models.load_model(model_path)

print("\nBest model loaded successfully!")

# ==================================
# 6. MODEL EVALUATION
# ==================================

test_loss, test_accuracy = model.evaluate(test_ds)

print("\n========== TEST RESULTS ==========")

print("Test Accuracy:",
      round(test_accuracy * 100, 2), "%")

print("Test Loss:",
      round(test_loss, 4))

# ==================================
# 7. PREDICTIONS
# ==================================

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)

# ==================================
# 8. CHECK CLASS DISTRIBUTION
# ==================================

present_classes = np.unique(y_true)

print("\nTotal expected classes:", len(class_names))
print("Actual classes present:", len(present_classes))

if len(present_classes) != 38:
    print("\nWARNING: Some classes are missing from evaluation data.")

# ==================================
# 9. CLASSIFICATION REPORT
# ==================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(38)),
    target_names=class_names,
    zero_division=0
)

print(report)

with open("classification_report.txt", "w") as file:
    file.write(report)

# ==================================
# 10. CONFUSION MATRIX
# ==================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(38))
)

plt.figure(figsize=(22, 18))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Plant Disease Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)

plt.tight_layout()

plt.savefig("plant_confusion_matrix.png", dpi=300)

plt.show()

print("\nConfusion matrix saved successfully!")

print("\n========== EVALUATION COMPLETED ==========")
