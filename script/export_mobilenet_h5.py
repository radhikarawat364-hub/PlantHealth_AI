
import tensorflow as tf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

SOURCE_MODEL = MODEL_DIR / "best_mobilenet_plant.keras"
OUTPUT_MODEL = MODEL_DIR / "best_mobilenet_plant_fixed.h5"

print("Loading original MobileNetV2 model...")

model = tf.keras.models.load_model(
    SOURCE_MODEL,
    compile=False
)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

print("\nSaving model in H5 format...")

model.save(
    str(OUTPUT_MODEL),
    include_optimizer=False
)

print("\nH5 export completed!")
print("Saved at:", OUTPUT_MODEL)
