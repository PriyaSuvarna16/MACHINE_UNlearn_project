import torch
import json

from pathlib import Path
from torchvision import transforms
from torchvision.models import resnet50


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "final_model_20261224_170938"
    / "candidate.pth"
)

UNLEARNING_FILE = (
    BASE_DIR
    / "models"
    / "unlearning_status.json"
)


# ============================================================
# DEVICE AND SETTINGS
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONFIDENCE_THRESHOLD = 0.90


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor()

])


# ============================================================
# LOAD UPDATED CHECKPOINT
# ============================================================

print("=" * 60)

print("LOADING UPDATED FACE RECOGNITION MODEL")

print("=" * 60)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

checkpoint = torch.load(

    MODEL_PATH,

    map_location="cpu",

    weights_only=True

)

class_names = checkpoint["labels"]

if len(class_names) != 100:

    raise RuntimeError(
        "Expected 100 facial classes."
    )

print("Model Path:", MODEL_PATH)

print("Total Classes:", len(class_names))

print("Device:", DEVICE)

if "accuracy" in checkpoint:

    print(
        f"Testing Accuracy: "
        f"{checkpoint['accuracy']:.2f}%"
    )


# ============================================================
# CREATE RESNET-50 MODEL
# ============================================================

def create_model():

    network = resnet50(

        weights=None,

        num_classes=len(class_names)

    )

    network.load_state_dict(

        checkpoint["state"],

        strict=True

    )

    network = network.to(DEVICE)

    network.eval()

    return network


# ============================================================
# REFERENCE MODEL
# ============================================================

reference_model = create_model()


# ============================================================
# ACTIVE MODEL
# ============================================================

model = create_model()

print("Both models loaded successfully.")

print("=" * 60)


# ============================================================
# FORGOTTEN PEOPLE
# ============================================================

forgotten_people = set()


def get_forgotten_people():

    people = forgotten_people.copy()

    if not UNLEARNING_FILE.exists():

        return people

    with open(

        UNLEARNING_FILE,

        "r",

        encoding="utf-8-sig"

    ) as file:

        data = json.load(file)

    if isinstance(data, dict):

        people.update(
            data.get("facial", [])
        )

    elif isinstance(data, list):

        people.update(data)

    else:

        raise ValueError(
            "Invalid unlearning status file."
        )

    return people


def is_forgotten(person_name):

    return person_name in get_forgotten_people()


# ============================================================
# MODEL PREDICTION
# ============================================================

@torch.inference_mode()
def run_prediction(network, image_tensor):

    network.eval()

    outputs = network(image_tensor)

    probabilities = torch.softmax(

        outputs,

        dim=1

    )

    confidence, predicted = torch.max(

        probabilities,

        dim=1

    )

    confidence_value = confidence.item()

    predicted_index = predicted.item()

    person = class_names[predicted_index]

    return person, confidence_value


# ============================================================
# RAW FACE PREDICTION FOR FLASK
# ============================================================

@torch.inference_mode()
def predict_person(image):

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    person, confidence = run_prediction(

        model,

        image_tensor

    )

    print("=" * 50)

    print("Active model:", MODEL_PATH.name)

    print(
        f"Confidence: {confidence * 100:.2f}%"
    )

    print("=" * 50)

    if not 0 <= confidence <= 1:

        raise ValueError(
            "Invalid prediction confidence."
        )

    if confidence < CONFIDENCE_THRESHOLD:

        raise ValueError(
            "Unable to confirm identity. "
            "Please upload another clear image."
        )

    return person, confidence * 100


# ============================================================
# FACE PREDICTION WITH FORGOTTEN STATUS CHECK
# ============================================================

@torch.inference_mode()
def predict_face(image):

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    # Check reference model

    reference_person, reference_confidence = (
        run_prediction(

            reference_model,

            image_tensor

        )
    )

    if not (
        CONFIDENCE_THRESHOLD
        <= reference_confidence
        <= 1
    ):

        raise ValueError(
            "Unable to confirm identity."
        )

    # Check facial unlearning status

    if is_forgotten(reference_person):

        return "Not Recognizable", 0.0

    # Check active model

    person, confidence = run_prediction(

        model,

        image_tensor

    )

    if not CONFIDENCE_THRESHOLD <= confidence <= 1:

        raise ValueError(
            "Unable to confirm identity."
        )

    if is_forgotten(person):

        return "Not Recognizable", 0.0

    if person != reference_person:

        raise ValueError(
            "Conflicting model predictions."
        )

    return person, confidence * 100