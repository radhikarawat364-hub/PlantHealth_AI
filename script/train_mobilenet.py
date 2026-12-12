
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "Plantvillage dataset" / "color"
)

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "mobilenet_training"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save as a NEW model to protect the existing model
MODEL_PATH = MODEL_DIR / "best_mobilenet_plant_with_history.keras"

CLASS_FILE = BASE_DIR / "documentation" / "class_names.txt"
CLASS_FILE.parent.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS_HEAD = 8
EPOCHS_FINE = 5

print("TensorFlow version:", tf.__version__)
print("Dataset path:", DATASET_PATH)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

# ==========================================
# 2. LOAD IMAGE PATHS AND CLASS NAMES
# ==========================================

class_names = sorted([
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

if len(class_names) != 38:
    raise ValueError(
        f"Expected 38 classes, found {len(class_names)}"
    )

image_paths = []
labels = []

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for class_index, class_name in enumerate(class_names):

    class_folder = DATASET_PATH / class_name

    images = [
        file for file in class_folder.rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    ]

    print(class_name, ":", len(images), "images")

    if len(images) < 3:
        raise ValueError(
            f"Not enough images in {class_name}"
        )

    for image_path in images:
        image_paths.append(str(image_path))
        labels.append(class_index)

image_paths = np.array(image_paths)
labels = np.array(labels)

print("\nTotal images:", len(image_paths))
print("Total classes:", len(class_names))

with open(CLASS_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(class_names))

# ==========================================
# 3. SPLIT DATASET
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

print("\nTraining images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))

# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE]
    )

    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            2000,
            seed=42
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset(
    X_train, y_train, training=True
)

val_ds = create_dataset(
    X_val, y_val
)

test_ds = create_dataset(
    X_test, y_test
)

# ==========================================
# 5. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.08),

    tf.keras.layers.RandomZoom(0.10),

    tf.keras.layers.RandomContrast(0.10)

], name="data_augmentation")

# ==========================================
# 6. LOAD MOBILENETV2
# ==========================================

base_model = tf.keras.applications.MobileNetV2(

    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),

    include_top=False,

    weights="imagenet"

)

base_model.trainable = False

# ==========================================
# 7. BUILD MODEL
# ==========================================

inputs = tf.keras.Input(
    shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

x = augmentation(inputs)

x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.30)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# ==========================================
# 8. CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.000001
    )

]

# ==========================================
# 9. TRAIN CLASSIFICATION LAYERS
# ==========================================

print("\nPHASE 1: Training classification layers")

history_head = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS_HEAD,

    callbacks=callbacks

)

# ==========================================
# 10. FINE-TUNE MOBILENETV2
# ==========================================

print("\nPHASE 2: Fine-tuning MobileNetV2")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

history_fine = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS_FINE,

    callbacks=callbacks

)

# ==========================================
# 11. COMBINE TRAINING HISTORIES
# ==========================================

history = {}

for key in history_head.history:

    history[key] = (
        history_head.history[key]
        + history_fine.history[key]
    )

# Save training history
np.save(
    OUTPUT_DIR / "mobilenet_training_history.npy",
    history
)

# ==========================================
# 12. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("MobileNetV2 Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mobilenet_accuracy_graph.png",
    dpi=300
)

plt.show()

# ==========================================
# 13. LOSS GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history["loss"],
    label="Training Loss"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss"
)

plt.title("MobileNetV2 Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mobilenet_loss_graph.png",
    dpi=300
)

plt.show()

# ==========================================
# 14. LOAD BEST SAVED MODEL
# ==========================================

print("\nLoading best saved model...")

best_model = tf.keras.models.load_model(
    str(MODEL_PATH)
)

print("Best model loaded successfully!")

# ==========================================
# 15. FINAL TESTING
# ==========================================

print("\nEvaluating on unseen test images...")

test_loss, test_accuracy = best_model.evaluate(
    test_ds
)

print("\nFINAL TEST RESULTS")

print("Test Loss:", test_loss)

print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)

# ==========================================
# 16. CLASSIFICATION REPORT
# ==========================================

y_pred_prob = best_model.predict(test_ds)

y_pred = np.argmax(
    y_pred_prob,
    axis=1
)

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT\n")
print(report)

with open(
    OUTPUT_DIR / "mobilenet_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# ==========================================
# 17. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(class_names))
)

np.savetxt(
    OUTPUT_DIR / "mobilenet_confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("\nConfusion matrix saved!")

print("\nTRAINING COMPLETED SUCCESSFULLY!")
print("New model saved at:", MODEL_PATH)
print("Graphs and reports saved at:", OUTPUT_DIR)
