import os
import csv
import json
import torch
import secrets
import argparse
import tempfile

from pathlib import Path, PureWindowsPath
from datetime import datetime
from collections import Counter
from copy import deepcopy
from io import BytesIO

from PIL import Image

import torch.nn as nn
import torch.nn.functional as F

from torchvision import transforms
from torchvision.models import resnet50


# ============================================================
# PROJECT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "dataset" / "lfw_subset"

MODEL_PATH = ROOT / "models" / "resnet_lfw.pth"

EPOCHS = 10

LEARNING_RATE = 0.0001

BATCH_SIZE = 16

TRAIN_BATCH_SIZE = 64

CONFIDENCE_THRESHOLD = 0.90

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ============================================================
# READ TRAINING AND TESTING FILES
# ============================================================

def read_split(split):

    rows = []

    file_path = ROOT / (split + "_images.txt")

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing file: {file_path}"
        )

    lines = file_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line in lines:

        if not line.strip():
            continue

        path = PureWindowsPath(line.strip())

        if (
            path.parent.parent.name != "lfw_subset"
            or ".." in path.parts
        ):

            raise ValueError(
                "Unexpected dataset path: " + line
            )

        person = path.parent.name

        image_path = DATA / person / path.name

        rows.append(
            (split, person, image_path)
        )

    if not rows:

        raise ValueError(
            "Empty image list: " + split
        )

    return rows


# ============================================================
# LOAD ALL 100 CLASS NAMES
# ============================================================

def manifest():

    train_rows = read_split("train")

    test_rows = read_split("test")

    rows = train_rows + test_rows

    paths = [path for _, _, path in rows]

    if len(set(paths)) != len(paths):

        raise ValueError(
            "Duplicate images or train/test overlap detected."
        )

    labels = sorted({
        person for _, person, _ in rows
    })

    print("=" * 60)

    print("DATASET INFORMATION")

    print("=" * 60)

    print("Total Classes:", len(labels))

    print("Training Images:", len(train_rows))

    print("Testing Images:", len(test_rows))

    print("Total Images:", len(rows))

    print("Device:", DEVICE)

    print("=" * 60)

    if len(labels) != 100:

        raise RuntimeError(
            "Expected 100 classes. Check your dataset."
        )

    return labels, rows


# ============================================================
# LOAD ORIGINAL RESNET-50 MODEL
# ============================================================

def load_original_model(labels):

    print("\nLoading original ResNet-50 model...")

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = resnet50(
        weights=None,
        num_classes=len(labels)
    )

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(DEVICE)

    model.eval()

    print("Original model loaded successfully.")

    return model


# ============================================================
# EXTRACT FACIAL FEATURES
# ============================================================

def extract_features(model, labels, rows, split):

    print("\n" + "=" * 60)

    print("Extracting", split.upper(), "features")

    print("=" * 60)

    features = []

    targets = []

    batch = []

    filenames = []

    skipped = []

    class_to_index = {
        name: index
        for index, name in enumerate(labels)
    }

    model.eval()

    with torch.no_grad():

        for part, person, path in rows:

            if part != split:
                continue

            try:

                with Image.open(path) as image:

                    image = image.convert("RGB")

                    photo = transform(image)

            except (OSError, ValueError) as error:

                print("Skipped:", path.name)

                skipped.append(
                    (str(path), str(error))
                )

                continue

            batch.append(photo)

            targets.append(
                class_to_index[person]
            )

            filenames.append(path.name)

            if len(batch) == BATCH_SIZE:

                images = torch.stack(batch).to(DEVICE)

                output = model(images)

                features.append(output.cpu())

                batch = []

                if len(targets) % 160 == 0:

                    print(
                        split,
                        "images processed:",
                        len(targets),
                        flush=True
                    )

        if batch:

            images = torch.stack(batch).to(DEVICE)

            output = model(images)

            features.append(output.cpu())

    if not features:

        raise RuntimeError(
            "No readable images found for " + split
        )

    X = torch.cat(features)

    Y = torch.tensor(
        targets,
        dtype=torch.long
    )

    print("Successfully processed:", len(Y))

    print("Skipped images:", len(skipped))

    return X, Y, filenames, skipped


# ============================================================
# TRAINING IMAGE AUGMENTATION
# ============================================================

def extract_augmented_features(model, labels, rows):

    print("\n" + "=" * 60)

    print("Generating augmented training features")

    print("=" * 60)

    features = []

    targets = []

    batch = []

    class_to_index = {
        name: index
        for index, name in enumerate(labels)
    }

    model.eval()

    with torch.no_grad():

        for part, person, path in rows:

            if part != "train":
                continue

            try:

                with Image.open(path) as image:

                    image = image.convert("RGB")

                    photo = transform(image)

                    # Horizontal flipping
                    photo = torch.flip(
                        photo,
                        dims=[2]
                    )

            except (OSError, ValueError):

                continue

            batch.append(photo)

            targets.append(
                class_to_index[person]
            )

            if len(batch) == BATCH_SIZE:

                images = torch.stack(batch).to(DEVICE)

                output = model(images)

                features.append(output.cpu())

                batch = []

                if len(targets) % 160 == 0:

                    print(
                        "Augmented images:",
                        len(targets),
                        flush=True
                    )

        if batch:

            images = torch.stack(batch).to(DEVICE)

            output = model(images)

            features.append(output.cpu())

    if not features:

        raise RuntimeError(
            "No augmented training images available."
        )

    return (
        torch.cat(features),
        torch.tensor(targets, dtype=torch.long)
    )


# ============================================================
# ACCURACY CALCULATION
# ============================================================

def calculate_accuracy(predictions, actual):

    correct = (
        predictions == actual
    ).sum().item()

    total = len(actual)

    accuracy = (
        100.0 * correct / total
        if total > 0
        else 0.0
    )

    return correct, total, accuracy


# ============================================================
# RETRAIN ALL 100 CLASSIFIERS
# ============================================================

def train(model, labels, rows):

    torch.manual_seed(42)

    print("\n" + "=" * 60)

    print("RETRAINING ALL 100 PEOPLE")

    print("=" * 60)

    print("Epochs:", EPOCHS)

    print("Learning Rate:", LEARNING_RATE)

    print("Optimizer: Adam")

    print("Loss Function: Cross Entropy")

    print("Trainable Classes:", len(labels))

    print("=" * 60)

    output_dir = ROOT / (
        "relearn_all_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    output_dir.mkdir()

    # Save the existing classification layer
    classifier = model.fc

    # Keep original classifier for comparison
    original_classifier = deepcopy(
        classifier
    ).to(DEVICE)

    original_classifier.eval()

    # Remove classification layer temporarily
    # to extract ResNet-50 facial features.
    model.fc = nn.Identity()

    model.eval()

    # --------------------------------------------------------
    # Extract original training features
    # --------------------------------------------------------

    X_train, Y_train, _, skipped_train = (
        extract_features(
            model,
            labels,
            rows,
            "train"
        )
    )

    training_counts = Counter(
        Y_train.tolist()
    )

    missing_classes = [

        name

        for index, name in enumerate(labels)

        if training_counts[index] == 0

    ]

    if missing_classes:

        raise RuntimeError(
            "No training images available for: "
            + str(missing_classes)
        )

    # --------------------------------------------------------
    # Extract augmented training features
    # --------------------------------------------------------

    X_augmented, Y_augmented = (
        extract_augmented_features(
            model,
            labels,
            rows
        )
    )

    # Combine original and augmented features

    X_train = torch.cat(
        [X_train, X_augmented],
        dim=0
    )

    Y_train = torch.cat(
        [Y_train, Y_augmented],
        dim=0
    )

    print("\nTotal training samples after augmentation:")

    print(len(Y_train))

    # --------------------------------------------------------
    # Train all 100 classifier outputs
    # --------------------------------------------------------

    classifier = classifier.to(DEVICE)

    classifier.train()

    for parameter in classifier.parameters():

        parameter.requires_grad = True

    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=LEARNING_RATE
    )

    print("\nTraining started...\n")

    for epoch in range(EPOCHS):

        running_loss = 0.0

        correct = 0

        total = 0

        indices = torch.randperm(
            len(Y_train)
        )

        for index in indices.split(TRAIN_BATCH_SIZE):

            inputs = X_train[index].to(DEVICE)

            targets = Y_train[index].to(DEVICE)

            optimizer.zero_grad()

            outputs = classifier(inputs)

            loss = F.cross_entropy(
                outputs,
                targets
            )

            loss.backward()

            # All 100 classes are updated.
            # No class-specific gradient restrictions.

            optimizer.step()

            running_loss += (
                loss.item() * len(targets)
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == targets
            ).sum().item()

            total += len(targets)

        epoch_loss = running_loss / total

        epoch_accuracy = (
            100.0 * correct / total
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f} "
            f"Training Accuracy: {epoch_accuracy:.2f}%"
        )

    print("\nTraining completed successfully.")

    classifier.eval()

    # --------------------------------------------------------
    # Extract test features
    # --------------------------------------------------------

    X_test, Y_test, filenames, skipped_test = (
        extract_features(
            model,
            labels,
            rows,
            "test"
        )
    )

    # --------------------------------------------------------
    # Compare original and updated models
    # --------------------------------------------------------

    print("\nEvaluating both models...")

    X_test = X_test.to(DEVICE)

    Y_test = Y_test.to(DEVICE)

    with torch.no_grad():

        original_outputs = original_classifier(
            X_test
        )

        updated_outputs = classifier(
            X_test
        )

        original_predictions = (
            original_outputs.argmax(dim=1)
        )

        updated_predictions = (
            updated_outputs.argmax(dim=1)
        )

        probabilities = torch.softmax(
            updated_outputs,
            dim=1
        )

        confidence = probabilities.max(
            dim=1
        ).values

    old_correct, total, old_accuracy = (
        calculate_accuracy(
            original_predictions,
            Y_test
        )
    )

    new_correct, _, new_accuracy = (
        calculate_accuracy(
            updated_predictions,
            Y_test
        )
    )

    print("\n" + "=" * 60)

    print("FINAL MODEL EVALUATION")

    print("=" * 60)

    print("Total classes trained:", len(labels))

    print("Total readable test images:", total)

    print("\nORIGINAL MODEL")

    print("Correct predictions:", old_correct)

    print("Wrong predictions:", total - old_correct)

    print(f"Accuracy: {old_accuracy:.2f}%")

    print("\nRETRAINED MODEL")

    print("Correct predictions:", new_correct)

    print("Wrong predictions:", total - new_correct)

    print(f"Accuracy: {new_accuracy:.2f}%")

    improvement = new_accuracy - old_accuracy

    print(
        f"\nAccuracy change: {improvement:+.2f} "
        "percentage points"
    )

    # --------------------------------------------------------
    # Evaluate confidence threshold
    # --------------------------------------------------------

    accepted = (
        confidence >= CONFIDENCE_THRESHOLD
    )

    accepted_correct = int(
        (
            (updated_predictions == Y_test)
            & accepted
        ).sum().item()
    )

    accepted_total = int(
        accepted.sum().item()
    )

    accepted_wrong = (
        accepted_total - accepted_correct
    )

    uncertain = total - accepted_total

    print("\nCONFIDENCE THRESHOLD RESULTS")

    print("Accepted predictions:", accepted_total)

    print("Accepted correct:", accepted_correct)

    print("Accepted wrong:", accepted_wrong)

    print("Uncertain predictions:", uncertain)

    if accepted_total > 0:

        accepted_accuracy = (
            100.0
            * accepted_correct
            / accepted_total
        )

        print(
            f"Accepted accuracy: "
            f"{accepted_accuracy:.2f}%"
        )

    print("=" * 60)

    # --------------------------------------------------------
    # Save individual person performance
    # --------------------------------------------------------

    comparison_file = (
        output_dir / "comparison.csv"
    )

    with comparison_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Person",
            "Training Images",
            "Testing Images",
            "Original Correct",
            "Updated Correct",
            "Original Accuracy",
            "Updated Accuracy"
        ])

        for index, name in enumerate(labels):

            mask = Y_test == index

            count = int(mask.sum().item())

            old_count = int(
                (
                    (original_predictions == Y_test)
                    & mask
                ).sum().item()
            )

            new_count = int(
                (
                    (updated_predictions == Y_test)
                    & mask
                ).sum().item()
            )

            old_percent = (
                round(100 * old_count / count, 2)
                if count else "N/A"
            )

            new_percent = (
                round(100 * new_count / count, 2)
                if count else "N/A"
            )

            writer.writerow([
                name,
                training_counts[index],
                count,
                old_count,
                new_count,
                old_percent,
                new_percent
            ])

    # --------------------------------------------------------
    # Save image-by-image test results
    # --------------------------------------------------------

    results_file = (
        output_dir / "test_results.csv"
    )

    with results_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Image",
            "Actual Person",
            "Original Prediction",
            "Updated Prediction",
            "Confidence",
            "Result",
            "Demo Decision"
        ])

        for i, filename in enumerate(filenames):

            actual = labels[
                Y_test[i].item()
            ]

            old_prediction = labels[
                original_predictions[i].item()
            ]

            new_prediction = labels[
                updated_predictions[i].item()
            ]

            score = confidence[i].item()

            result = (
                "Correct"
                if actual == new_prediction
                else "Wrong"
            )

            decision = (
                "Accepted"
                if score >= CONFIDENCE_THRESHOLD
                else "Uncertain"
            )

            writer.writerow([
                filename,
                actual,
                old_prediction,
                new_prediction,
                round(score * 100, 2),
                result,
                decision
            ])

    # --------------------------------------------------------
    # Save missing image information
    # --------------------------------------------------------

    skipped_file = (
        output_dir / "skipped_images.csv"
    )

    with skipped_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Image Path",
            "Error"
        ])

        writer.writerows(
            skipped_train + skipped_test
        )

    # --------------------------------------------------------
    # Save newly trained model
    # --------------------------------------------------------

    model.fc = classifier

    model.eval()

    model_file = (
        output_dir / "candidate.pth"
    )

    torch.save(
        {
            "labels": labels,
            "state": model.cpu().state_dict(),
            "accuracy": new_accuracy,
            "epochs": EPOCHS
        },
        model_file
    )

    print("\nModel saved successfully.")

    print("Location:", output_dir)

    print("\nOriginal model is preserved.")

    if new_accuracy > old_accuracy:

        print("Overall test accuracy improved.")

    elif new_accuracy == old_accuracy:

        print("Overall test accuracy is unchanged.")

    else:

        print(
            "Warning: Original model has higher accuracy."
        )

    print("\nTo launch the updated model, run:")

    print(
        f"python relearn_faces.py --demo "
        f"{output_dir.name}"
    )

    print("=" * 60)


# ============================================================
# LOAD RETRAINED MODEL
# ============================================================

def load_retrained_model(folder, labels):

    model_file = Path(folder) / "candidate.pth"

    if not model_file.exists():

        raise FileNotFoundError(
            f"Model not found: {model_file}"
        )

    saved = torch.load(
        model_file,
        map_location="cpu",
        weights_only=True
    )

    if saved["labels"] != labels:

        raise RuntimeError(
            "Class mapping has changed."
        )

    model = resnet50(
        weights=None,
        num_classes=len(labels)
    )

    model.load_state_dict(
        saved["state"],
        strict=True
    )

    model = model.to(DEVICE)

    model.eval()

    print("\nRetrained model loaded successfully.")

    if "accuracy" in saved:

        print(
            f"Testing Accuracy: "
            f"{saved['accuracy']:.2f}%"
        )

    return model


# ============================================================
# FLASK APPLICATION
# ============================================================

def launch_demo(model, labels, folder):

    import appp as web

    from flask import (
        session,
        request,
        jsonify,
        g
    )

    if not hasattr(web, "UNLEARNING_FILE"):

        raise RuntimeError(
            "UNLEARNING_FILE is missing in appp.py"
        )

    if not hasattr(web, "predict_person"):

        raise RuntimeError(
            "predict_person is missing in appp.py"
        )

    # --------------------------------------------------------
    # Load existing unlearning status
    # --------------------------------------------------------

    original_status = Path(
        web.UNLEARNING_FILE
    )

    if original_status.exists():

        status = json.loads(
            original_status.read_text(
                encoding="utf-8-sig"
            )
        )

    else:

        status = {
            "facial": [],
            "personal": []
        }

    if isinstance(status, list):

        status = {
            "facial": status,
            "personal": []
        }

    # Reset facial flags in temporary demonstration only.
    # Preserve existing personal-data settings.

    status["facial"] = []

    status.setdefault(
        "personal",
        []
    )

    # --------------------------------------------------------
    # Recognition
    # --------------------------------------------------------

    class UncertainPrediction(Exception):
        pass

    @torch.inference_mode()
    def predict(image):

        image = image.convert("RGB")

        image = transform(image)

        image = image.unsqueeze(0)

        image = image.to(DEVICE)

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

        confidence = confidence.item()

        person = labels[
            predicted.item()
        ]

        print(
            "Prediction confidence:",
            round(confidence * 100, 2),
            "%"
        )

        if confidence < CONFIDENCE_THRESHOLD:

            raise UncertainPrediction()

        return person, confidence * 100

    # --------------------------------------------------------
    # Check uploaded image before recognition
    # --------------------------------------------------------

    @web.app.before_request
    def check_upload():

        if request.path not in (
            "/recognize",
            "/verify-forgetting"
        ):

            return None

        if request.method != "POST":

            return None

        if request.path == "/recognize":

            session.clear()

        if "image" not in request.files:

            return None

        file = request.files["image"]

        if not file.filename:

            return None

        try:

            with Image.open(
                BytesIO(file.read())
            ) as image:

                g.face_result = predict(image)

        except UncertainPrediction:

            return jsonify({

                "success": False,

                "forgotten": False,

                "message": (
                    "Unable to confirm identity. "
                    "Please upload another clear image."
                )

            })

        except (OSError, ValueError):

            return jsonify({

                "success": False,

                "message": (
                    "Unable to read the uploaded image."
                )

            })

        finally:

            file.stream.seek(0)

        return None

    # --------------------------------------------------------
    # Avoid duplicate prediction
    # --------------------------------------------------------

    def cached_predict(image):

        if hasattr(g, "face_result"):

            return g.face_result

        return predict(image)

    # --------------------------------------------------------
    # Connect updated model to existing Flask application
    # --------------------------------------------------------

    web.predict_person = cached_predict

    web.model = model

    web.CLASS_NAMES = labels

    web.transform = transform

    web.app.secret_key = secrets.token_hex(32)

    # --------------------------------------------------------
    # Temporary demonstration environment
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as temp:

        web.UNLEARNING_FILE = (
            Path(temp) / "unlearning_status.json"
        )

        web.UNLEARNING_FILE.write_text(
            json.dumps(status, indent=4),
            encoding="utf-8"
        )

        print("\n" + "=" * 60)

        print("MACHINE UNLEARNING FRAMEWORK")

        print("=" * 60)

        print("Active model:", folder)

        print("Total classes:", len(labels))

        print("Facial demo flags reset successfully.")

        print("Personal-data settings preserved.")

        print("Server: http://127.0.0.1:5000")

        print("=" * 60)

        web.app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            use_reloader=False
        )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    os.chdir(ROOT)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--demo",
        metavar="FOLDER"
    )

    args = parser.parse_args()

    labels, rows = manifest()

    if not DATA.exists():

        raise FileNotFoundError(
            f"Dataset folder not found: {DATA}"
        )

    current_classes = {

        path.name

        for path in DATA.iterdir()

        if path.is_dir()

    }

    if current_classes != set(labels):

        print(
            "Warning: Dataset folder differences detected."
        )

        print(
            sorted(
                current_classes.symmetric_difference(
                    set(labels)
                )
            )
        )

    # Training mode
    if not args.demo:

        model = load_original_model(labels)

        train(
            model,
            labels,
            rows
        )

    # Original model demonstration
    elif args.demo == "original":

        model = load_original_model(labels)

        launch_demo(
            model,
            labels,
            "original"
        )

    # Retrained model demonstration
    else:

        model = load_retrained_model(
            args.demo,
            labels
        )

        launch_demo(
            model,
            labels,
            args.demo
        )


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()