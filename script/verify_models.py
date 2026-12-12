
import tensorflow as tf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model_files = [
    "best_plant_model.h5",
    "best_mobilenet_plant.keras"
]

for filename in model_files:

    model_path = MODEL_DIR / filename

    print("\nChecking:", filename)

    try:
        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        print("SUCCESS: Model loaded correctly!")
        print("Input shape:", model.input_shape)
        print("Output shape:", model.output_shape)

    except Exception as error:
        print("FAILED:", error)

print("\nVerification finished!")
