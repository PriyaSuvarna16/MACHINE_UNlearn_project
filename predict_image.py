from pathlib import Path
from PIL import Image

from predict_backend import (
    predict_face,
    MODEL_PATH,
    class_names
)


# ============================================================
# IMAGE LOCATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

image_path = (
    BASE_DIR
    / "dataset"
    / "lfw_subset"
    / "Renee_Zellweger"
    / "Renee_Zellweger_0008.jpg"
)


# ============================================================
# CHECK IMAGE
# ============================================================

if not image_path.exists():

    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )


# ============================================================
# LOAD IMAGE
# ============================================================

with Image.open(image_path) as image:

    image = image.convert("RGB")


# ============================================================
# DISPLAY MODEL INFORMATION
# ============================================================

print("\n" + "=" * 50)

print("FACE RECOGNITION TEST")

print("=" * 50)

print("Model:", MODEL_PATH)

print("Total classes:", len(class_names))

# Folder name used only for evaluation

actual_person = image_path.parent.name

print("Actual Person:", actual_person)


# ============================================================
# PREDICT
# ============================================================

try:

    predicted_person, confidence = (
        predict_face(image)
    )

    print("Predicted Person:", predicted_person)

    print(f"Confidence: {confidence:.2f}%")

    if predicted_person == "Not Recognizable":

        print("Result: FACIAL STATUS BLOCKED")

    elif actual_person == predicted_person:

        print("Result: CORRECT")

    else:

        print("Result: WRONG")

except ValueError as error:

    print("Result: UNCERTAIN")

    print("Reason:", error)

print("=" * 50)