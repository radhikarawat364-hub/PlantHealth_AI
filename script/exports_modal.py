
import tensorflow as tf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

models = {
    "Custom CNN": MODEL_DIR / "best_plant_model.keras",
    "MobileNetV2": MODEL_DIR / "best_mobilenet_plant.keras"
}

for name, model_path in models.items():

    print(f"\nProcessing {name}...")

    if not model_path.exists():
        print("Model not found:", model_path)
        continue

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        safe_mode=False
    )

    output_path = MODEL_DIR / (
        model_path.stem + ".h5"
    )

    try:
        model.save(
            output_path,
            save_format="h5"
        )

        print("Export successful:", output_path)

    except Exception as error:
        print("Export failed:", error)

print("\nExport process finished.")
