from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    redirect,
    url_for,
    session
)

from pathlib import Path
from PIL import Image

import torch
import json
import csv
import io
import os
import secrets

from torchvision import transforms
from torchvision.models import resnet50


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static")
)

app.secret_key = (
    os.environ.get("FLASK_SECRET_KEY")
    or secrets.token_hex(32)
)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ============================================================
# PROJECT PATHS
# ============================================================

DATASET_DIR = (
    BASE_DIR
    / "dataset"
    / "lfw_subset"
)

# Latest fine-tuned ResNet-50 model

MODEL_PATH = (
    BASE_DIR
    / "final_model_20261224_170938"
    / "candidate.pth"
)

# Independent facial and personal status

UNLEARNING_FILE = (
    BASE_DIR
    / "models"
    / "unlearning_status.json"
)


# ============================================================
# DEVICE CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONFIDENCE_THRESHOLD = 0.


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

# Same preprocessing used during model evaluation

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor()

])


# ============================================================
# LOAD UPDATED MODEL CHECKPOINT
# ============================================================

print("=" * 60)

print("MACHINE UNLEARNING FRAMEWORK")

print("=" * 60)

print("Loading trained ResNet-50 model...")

print("Model location:", MODEL_PATH)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


checkpoint = torch.load(

    MODEL_PATH,

    map_location="cpu",

    weights_only=True

)


# ============================================================
# VALIDATE CHECKPOINT
# ============================================================

if not isinstance(checkpoint, dict):

    raise RuntimeError(
        "Invalid model checkpoint."
    )

if "state" not in checkpoint:

    raise RuntimeError(
        "Trained model weights are missing."
    )

if "labels" not in checkpoint:

    raise RuntimeError(
        "Class names are missing."
    )


# ============================================================
# LOAD CORRECT TRAINING CLASS ORDER
# ============================================================

CLASS_NAMES = checkpoint["labels"]

if len(CLASS_NAMES) != 100:

    raise RuntimeError(
        "Expected exactly 100 facial classes."
    )

if len(set(CLASS_NAMES)) != len(CLASS_NAMES):

    raise RuntimeError(
        "Duplicate class names detected."
    )


# ============================================================
# CREATE RESNET-50 MODEL
# ============================================================

model = resnet50(

    weights=None,

    num_classes=len(CLASS_NAMES)

)


# ============================================================
# LOAD ACTUAL TRAINED WEIGHTS
# ============================================================

model.load_state_dict(

    checkpoint["state"],

    strict=True

)

model = model.to(DEVICE)

model.eval()


# ============================================================
# MODEL INFORMATION
# ============================================================

print("\n" + "=" * 60)

print("MODEL LOADED SUCCESSFULLY")

print("=" * 60)

print("Architecture: ResNet-50")

print("Device:", DEVICE)

print("Total Classes:", len(CLASS_NAMES))

if "accuracy" in checkpoint:

    print(
        f"Testing Accuracy: "
        f"{checkpoint['accuracy']:.2f}%"
    )

if "epochs" in checkpoint:

    print(
        "Best Epoch:",
        checkpoint["epochs"]
    )

if "validation_accuracy" in checkpoint:

    print(
        f"Validation Accuracy: "
        f"{checkpoint['validation_accuracy']:.2f}%"
    )

print(
    "Confidence Threshold:",
    CONFIDENCE_THRESHOLD * 100,
    "%"
)

print("=" * 60)

del checkpoint


# ============================================================
# UNLEARNING STATUS
#
# Facial and personal data are independently controlled.
#
# {
#     "facial": [],
#     "personal": []
# }
# ============================================================

def load_unlearning_status():

    default_status = {

        "facial": [],

        "personal": []

    }

    if not UNLEARNING_FILE.exists():

        return default_status

    with open(

        UNLEARNING_FILE,

        "r",

        encoding="utf-8-sig"

    ) as file:

        data = json.load(file)

    # Current JSON format

    if isinstance(data, dict):

        facial = data.get("facial", [])

        personal = data.get("personal", [])

        if not isinstance(facial, list):

            raise ValueError(
                "Invalid facial status format."
            )

        if not isinstance(personal, list):

            raise ValueError(
                "Invalid personal status format."
            )

        return {

            "facial": facial,

            "personal": personal

        }

    # Compatibility with old JSON format

    if isinstance(data, list):

        return {

            "facial": data,

            "personal": []

        }

    raise ValueError(
        "Invalid unlearning status file."
    )


# ============================================================
# SAVE UNLEARNING STATUS
# ============================================================

def save_unlearning_status(status):

    UNLEARNING_FILE.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    temporary_file = UNLEARNING_FILE.with_suffix(

        ".tmp"

    )

    with open(

        temporary_file,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            status,

            file,

            indent=4

        )

    temporary_file.replace(

        UNLEARNING_FILE

    )


# ============================================================
# CHECK FACIAL UNLEARNING STATUS
# ============================================================

def is_facial_unlearned(person):

    status = load_unlearning_status()

    return person in status["facial"]


# ============================================================
# CHECK PERSONAL DATA STATUS
# ============================================================

def is_personal_unlearned(person):

    status = load_unlearning_status()

    return person in status["personal"]


# ============================================================
# LOCATE PERSONAL INFORMATION CSV
# ============================================================

def find_personal_csv():

    possible_paths = [

        BASE_DIR
        / "dataset"
        / "bert_data"
        / "personal_details.csv",

        BASE_DIR
        / "bert_unlearning_model"
        / "data"
        / "personal_details.csv",

        BASE_DIR
        / "data"
        / "personal_details.csv",

        BASE_DIR
        / "personal_details.csv"

    ]

    for path in possible_paths:

        if path.is_file():

            return path

    try:

        matches = list(

            BASE_DIR.rglob(
                "personal_details.csv"
            )

        )

        if matches:

            return matches[0]

    except OSError as error:

        print("CSV search error:", error)

    return None


# ============================================================
# NORMALIZE PERSON NAME
# ============================================================

def normalize_name(name):

    return " ".join(

        str(name)

        .strip()

        .replace("_", " ")

        .casefold()

        .split()

    )


# ============================================================
# FETCH PERSONAL INFORMATION
# ============================================================

def get_personal_information(person):

    csv_path = find_personal_csv()

    if csv_path is None:

        print("Personal information CSV not found.")

        return None

    target = normalize_name(person)

    try:

        with open(

            csv_path,

            "r",

            encoding="utf-8-sig",

            newline=""

        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                name_values = [

                    value

                    for key, value in row.items()

                    if key is not None

                    and key.strip().casefold() in {

                        "person",

                        "name",

                        "person_name",

                        "full_name"

                    }

                    and value is not None

                ]

                # Compatibility with older CSV formats

                if not name_values:

                    name_values = [

                        value

                        for value in row.values()

                        if value is not None

                    ]

                if any(

                    normalize_name(value) == target

                    for value in name_values

                ):

                    return row

    except (OSError, csv.Error, UnicodeError) as error:

        print("CSV reading error:", error)

        raise RuntimeError(
            "Unable to read personal information."
        ) from error

    return None


# ============================================================
# CUSTOM RECOGNITION EXCEPTION
# ============================================================

class UncertainPrediction(Exception):

    pass


# ============================================================
# FACE RECOGNITION
# ============================================================

@torch.inference_mode()
def predict_person(image):

    model.eval()

    # Convert image to RGB

    image = image.convert("RGB")

    # Apply preprocessing

    image_tensor = transform(image)

    # Add batch dimension

    image_tensor = image_tensor.unsqueeze(0)

    # Move input to device

    image_tensor = image_tensor.to(DEVICE)

    # Forward propagation

    outputs = model(image_tensor)

    # Verify output dimensions

    if outputs.shape[1] != len(CLASS_NAMES):

        raise RuntimeError(
            "Model output and class labels do not match."
        )

    # Reject invalid values

    if not torch.isfinite(outputs).all():

        raise RuntimeError(
            "Invalid model output detected."
        )

    # Convert output to probabilities

    probabilities = torch.softmax(

        outputs,

        dim=1

    )

    # Highest two predictions

    scores, indices = torch.topk(

        probabilities,

        k=2,

        dim=1

    )

    confidence = scores[0][0].item()

    second_confidence = scores[0][1].item()

    predicted_index = indices[0][0].item()

    person = CLASS_NAMES[predicted_index]


    # --------------------------------------------------------
    # TERMINAL DIAGNOSTICS
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("FACE RECOGNITION RESULT")

    print("=" * 60)

    print(
        f"Highest Confidence: "
        f"{confidence * 100:.2f}%"
    )

    print(
        f"Second Confidence: "
        f"{second_confidence * 100:.2f}%"
    )

    print(
        f"Confidence Difference: "
        f"{(confidence - second_confidence) * 100:.2f}%"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # CONFIDENCE VALIDATION
    # --------------------------------------------------------

    if confidence < CONFIDENCE_THRESHOLD:

        raise UncertainPrediction(

            "Unable to confirm identity. "
            "Please upload another clear photograph."

        )

    return person, confidence * 100


# ============================================================
# READ UPLOADED IMAGE
# ============================================================

def read_uploaded_image():

    if "image" not in request.files:

        raise ValueError(
            "Please upload an image."
        )

    file = request.files["image"]

    if not file.filename:

        raise ValueError(
            "No image selected."
        )

    try:

        image_bytes = file.read()

        with Image.open(

            io.BytesIO(image_bytes)

        ) as image:

            return image.convert("RGB")

    except (OSError, ValueError):

        raise ValueError(
            "Invalid image. Please upload a valid photograph."
        )


# ============================================================
# HANDLE LARGE IMAGE UPLOADS
# ============================================================

@app.errorhandler(413)
def image_too_large(error):

    return jsonify({

        "success": False,

        "message": "Please upload an image smaller than 10 MB."

    }), 413


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(

        "home.html"

    )


# ============================================================
# STEP 1 - RECOGNITION PAGE
# ============================================================

@app.route("/recognize-page")
def recognize_page():

    return render_template(

        "page1.html"

    )


# ============================================================
# STEP 1 - RECOGNIZE PERSON
# ============================================================

@app.route(
    "/recognize",
    methods=["POST"]
)
def recognize():

    # Remove previous recognition session

    session.clear()

    try:

        image = read_uploaded_image()

        predicted_person, confidence = (

            predict_person(image)

        )


        # ----------------------------------------------------
        # CHECK FACIAL STATUS
        # ----------------------------------------------------

        facial_removed = (

            is_facial_unlearned(

                predicted_person

            )

        )

        personal_removed = (

            is_personal_unlearned(

                predicted_person

            )

        )


        # ----------------------------------------------------
        # PERSON ALREADY FACIALLY SUPPRESSED
        # ----------------------------------------------------

        if facial_removed:

            return jsonify({

                "success": True,

                "person": "Not Recognizable",

                "prediction": "Not Recognizable",

                "confidence": 0.0,

                "forgotten": True,

                "facial_data": "Suppressed",

                "personal_data": (

                    "Restricted"

                    if personal_removed

                    else "Available"

                ),

                "message": (

                    "Facial recognition for this "
                    "identity has been disabled."

                )

            })


        # ----------------------------------------------------
        # SUCCESSFUL RECOGNITION
        # ----------------------------------------------------

        session["person"] = predicted_person

        session["confidence"] = confidence

        session["forgotten"] = False

        session["facial_unlearned"] = False

        session["personal_unlearned"] = personal_removed

        return jsonify({

            "success": True,

            "person": predicted_person,

            "prediction": predicted_person,

            "confidence": round(confidence, 2),

            "forgotten": False,

            "facial_data": "Available",

            "personal_data": (

                "Restricted"

                if personal_removed

                else "Available"

            ),

            "message": "Person recognized successfully."

        })


    # --------------------------------------------------------
    # UNCERTAIN PREDICTION
    # --------------------------------------------------------

    except UncertainPrediction as error:

        session.clear()

        return jsonify({

            "success": False,

            "forgotten": False,

            "uncertain": True,

            "message": str(error)

        })


    # --------------------------------------------------------
    # INVALID IMAGE
    # --------------------------------------------------------

    except ValueError as error:

        session.clear()

        return jsonify({

            "success": False,

            "message": str(error)

        })


    # --------------------------------------------------------
    # OTHER ERRORS
    # --------------------------------------------------------

    except Exception as error:

        session.clear()

        print("Recognition error:", error)

        return jsonify({

            "success": False,

            "message": (

                "Recognition could not be completed. "
                "Please check the terminal."

            )

        })


# ============================================================
# STEP 2 - PERSONAL INFORMATION PAGE
# ============================================================

@app.route("/fetch")
def fetch_page():

    person = session.get("person")

    if not person:

        return redirect(

            url_for("recognize_page")

        )

    return render_template(

        "page2.html",

        person=person

    )


# ============================================================
# STEP 2 - FETCH PERSONAL INFORMATION
# ============================================================

@app.route("/fetch-person")
def fetch_person():

    person = session.get("person")

    if not person:

        return jsonify({

            "success": False,

            "message": "Please recognize a person first."

        })

    try:

        # ----------------------------------------------------
        # CHECK PERSONAL DATA STATUS ONLY
        # ----------------------------------------------------

        if is_personal_unlearned(person):

            return jsonify({

                "success": True,

                "found": False,

                "person": person,

                "message": (

                    "Personal information is no longer "
                    "available through this application."

                )

            })


        # ----------------------------------------------------
        # FETCH CSV RECORD
        # ----------------------------------------------------

        data = get_personal_information(person)

        if data is None:

            return jsonify({

                "success": True,

                "found": False,

                "person": person,

                "message": "No personal record found."

            })

        return jsonify({

            "success": True,

            "found": True,

            "person": person,

            "data": data

        })

    except Exception as error:

        print("Personal information error:", error)

        return jsonify({

            "success": False,

            "message": (

                "Unable to retrieve personal information."

            )

        })


# ============================================================
# STEP 3 - UNLEARNING PAGE
# ============================================================

@app.route("/unlearning")
def unlearning_page():

    person = session.get("person")

    if not person:

        return redirect(

            url_for("recognize_page")

        )

    return render_template(

        "page3.html",

        person=person,

        facial_unlearned=is_facial_unlearned(person),

        personal_unlearned=is_personal_unlearned(person)

    )


# ============================================================
# CHECK CHECKBOX SELECTION
# ============================================================

def option_selected(option):

    value = request.form.get(option)

    if value is None:

        return False

    return value.strip().lower() not in {

        "",

        "false",

        "0",

        "no",

        "off"

    }


# ============================================================
# STEP 3 - PROCESS UNLEARNING REQUEST
# ============================================================

@app.route(
    "/unlearn",
    methods=["POST"]
)
def unlearn():

    person = session.get("person")

    if not person:

        return jsonify({

            "success": False,

            "message": "No person selected."

        })

    facial = option_selected("facial")

    personal = option_selected("personal")


    # --------------------------------------------------------
    # AT LEAST ONE OPTION REQUIRED
    # --------------------------------------------------------

    if not facial and not personal:

        return jsonify({

            "success": False,

            "message": (

                "Please select Facial Data, "
                "Personal Data, or Both."

            )

        })

    try:

        status = load_unlearning_status()


        # ----------------------------------------------------
        # FACIAL ONLY
        # ----------------------------------------------------

        if facial:

            if person not in status["facial"]:

                status["facial"].append(person)


        # ----------------------------------------------------
        # PERSONAL ONLY
        # ----------------------------------------------------

        if personal:

            if person not in status["personal"]:

                status["personal"].append(person)


        # ----------------------------------------------------
        # SAVE UPDATED STATUS
        # ----------------------------------------------------

        save_unlearning_status(status)


        # ----------------------------------------------------
        # UPDATE SESSION
        # ----------------------------------------------------

        session["facial_unlearned"] = (

            person in status["facial"]

        )

        session["personal_unlearned"] = (

            person in status["personal"]

        )

        session["forgotten"] = (

            person in status["facial"]

        )

        session["requested_facial"] = facial

        session["requested_personal"] = personal


        # ----------------------------------------------------
        # RESPONSE BASED ON SELECTED OPTIONS
        # ----------------------------------------------------

        if facial and personal:

            message = (

                "Facial recognition and personal "
                "information access have been disabled."

            )

        elif facial:

            message = (

                "Facial recognition has been disabled."

            )

        else:

            message = (

                "Personal information access "
                "has been disabled."

            )

        return jsonify({

            "success": True,

            "person": person,

            "facial": facial,

            "personal": personal,

            "facial_data": (

                "Suppressed Successfully"

                if facial

                else "Not Selected"

            ),

            "personal_data": (

                "Access Restricted Successfully"

                if personal

                else "Not Selected"

            ),

            "message": message

        })

    except Exception as error:

        print("Unlearning request error:", error)

        return jsonify({

            "success": False,

            "message": (

                "Unable to save the unlearning request."

            )

        })


# ============================================================
# STEP 4 - VERIFICATION PAGE
# ============================================================

@app.route("/verify")
def verify_page():

    person = session.get("person")

    if not person:

        return redirect(

            url_for("recognize_page")

        )

    return render_template(

        "page4.html",

        person=person

    )


# ============================================================
# STEP 4 - VERIFY FORGETTING
# ============================================================

@app.route(
    "/verify-forgetting",
    methods=["POST"]
)
def verify_forgetting():

    target_person = session.get("person")

    if not target_person:

        return jsonify({

            "success": False,

            "message": "No person selected."

        })

    try:

        image = read_uploaded_image()


        # ----------------------------------------------------
        # PREDICT THE PERSON IN THE NEWLY UPLOADED IMAGE
        # ----------------------------------------------------

        predicted_person, confidence = (

            predict_person(image)

        )


        # ----------------------------------------------------
        # CHECK THE ACTUAL PREDICTED IDENTITY
        # ----------------------------------------------------

        facial_removed = (

            is_facial_unlearned(

                predicted_person

            )

        )

        personal_removed = (

            is_personal_unlearned(

                predicted_person

            )

        )

        same_person = (

            predicted_person == target_person

        )


        # ----------------------------------------------------
        # CASE 1 - FACIAL RECOGNITION IS DISABLED
        # ----------------------------------------------------

        if facial_removed:

            if personal_removed:

                message = (

                    "Facial recognition and personal "
                    "information access are disabled."

                )

            else:

                message = (

                    "Facial recognition is disabled. "
                    "Personal information remains available."

                )

            return jsonify({

                "success": True,

                "forgotten": True,

                "same_person": same_person,

                "prediction": "Not Recognizable",

                "confidence": 0.0,

                "facial_data": "Suppressed",

                "personal_data": (

                    "Restricted"

                    if personal_removed

                    else "Available"

                ),

                "message": message

            })


        # ----------------------------------------------------
        # CASE 2 - ONLY PERSONAL INFORMATION DISABLED
        # ----------------------------------------------------

        if personal_removed:

            return jsonify({

                "success": True,

                "forgotten": False,

                "same_person": same_person,

                "person": predicted_person,

                "prediction": predicted_person,

                "confidence": round(confidence, 2),

                "facial_data": "Available",

                "personal_data": "Restricted",

                "message": (

                    "Facial recognition remains active. "
                    "Personal information access is disabled."

                )

            })


        # ----------------------------------------------------
        # CASE 3 - NORMAL RECOGNITION
        # ----------------------------------------------------

        if same_person:

            message = (

                "The selected person is recognizable."

            )

        else:

            message = (

                "A different person has been recognized."

            )

        return jsonify({

            "success": True,

            "forgotten": False,

            "same_person": same_person,

            "person": predicted_person,

            "prediction": predicted_person,

            "confidence": round(confidence, 2),

            "facial_data": "Available",

            "personal_data": "Available",

            "message": message

        })


    # --------------------------------------------------------
    # UNCERTAIN VERIFICATION
    # --------------------------------------------------------

    except UncertainPrediction:

        return jsonify({

            "success": False,

            "forgotten": False,

            "uncertain": True,

            "message": (

                "Unable to verify this photograph "
                "with sufficient confidence."

            )

        })

    except ValueError as error:

        return jsonify({

            "success": False,

            "message": str(error)

        })

    except Exception as error:

        print("Verification error:", error)

        return jsonify({

            "success": False,

            "message": (

                "Verification could not be completed."

            )

        })


# ============================================================
# RESET CURRENT SESSION
# ============================================================

@app.route(
    "/reset",
    methods=["POST"]
)
def reset():

    session.clear()

    return redirect(

        url_for("home")

    )


# ============================================================
# RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)

    print("MACHINE UNLEARNING FRAMEWORK")

    print("=" * 60)

    print("Dataset:", DATASET_DIR)

    print("Model:", MODEL_PATH)

    print("Classes:", len(CLASS_NAMES))

    print("Device:", DEVICE)

    print("Server: http://127.0.0.1:5000")

    print("=" * 60)

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False

    )