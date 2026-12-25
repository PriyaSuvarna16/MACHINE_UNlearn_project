import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torchvision.models import resnet50


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "dataset/lfw_subset"

ORIGINAL_MODEL = "resnet_lfw.pth"

UNLEARNED_MODEL = (
    "models/unlearned/"
    "unlearned_George_W_Bush.pth"
)

TARGET_PERSON = "George_W_Bush"

DEVICE = torch.device("cpu")


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ============================================================
# DATASET
# ============================================================

dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=transform
)

class_names = dataset.classes

target_index = class_names.index(
    TARGET_PERSON
)


# ============================================================
# MODEL LOADER
# ============================================================

def load_model(path):

    model = resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    model.load_state_dict(
        torch.load(
            path,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# EVALUATE
# ============================================================

def evaluate(model):

    target_correct = 0
    target_total = 0

    retain_correct = 0
    retain_total = 0

    with torch.no_grad():

        for image, label in dataset:

            image = image.unsqueeze(0).to(
                DEVICE
            )

            output = model(image)

            prediction = torch.argmax(
                output,
                dim=1
            ).item()


            # Target person

            if label == target_index:

                target_total += 1

                if prediction == label:
                    target_correct += 1


            # Everyone else

            else:

                retain_total += 1

                if prediction == label:
                    retain_correct += 1


    target_accuracy = (
        target_correct / target_total * 100
        if target_total > 0
        else 0
    )

    retain_accuracy = (
        retain_correct / retain_total * 100
        if retain_total > 0
        else 0
    )

    return (
        target_accuracy,
        retain_accuracy
    )


# ============================================================
# ORIGINAL MODEL
# ============================================================

print("=" * 60)
print("FACIAL UNLEARNING EVALUATION")
print("=" * 60)

print(
    "Target Person:",
    TARGET_PERSON
)

print(
    "Total Images:",
    len(dataset)
)


print("\nLoading original model...")

original_model = load_model(
    ORIGINAL_MODEL
)

original_target, original_retain = evaluate(
    original_model
)


# ============================================================
# UNLEARNED MODEL
# ============================================================

print("Loading unlearned model...")

unlearned_model = load_model(
    UNLEARNED_MODEL
)

unlearned_target, unlearned_retain = evaluate(
    unlearned_model
)


# ============================================================
# RESULTS
# ============================================================

target_change = (
    unlearned_target -
    original_target
)

retain_change = (
    unlearned_retain -
    original_retain
)


print("\n")
print("=" * 60)
print("RESULT")
print("=" * 60)

print("\nBEFORE UNLEARNING")

print(
    f"Target Accuracy : "
    f"{original_target:.2f}%"
)

print(
    f"Retain Accuracy : "
    f"{original_retain:.2f}%"
)


print("\nAFTER UNLEARNING")

print(
    f"Target Accuracy : "
    f"{unlearned_target:.2f}%"
)

print(
    f"Retain Accuracy : "
    f"{unlearned_retain:.2f}%"
)


print("\nCHANGES")

print(
    f"Target Change : "
    f"{target_change:+.2f}%"
)

print(
    f"Retain Change : "
    f"{retain_change:+.2f}%"
)

print("=" * 60)