import sys
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet50


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "lfw_subset"
MODEL_PATH = BASE_DIR / "models" / "resnet_lfw.pth"
OUTPUT_DIR = BASE_DIR / "models" / "unlearned"


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")


# ============================================================
# FAST DEMO SETTINGS
# ============================================================

# VERY IMPORTANT:
# These values are intentionally small so that the
# Streamlit demonstration finishes quickly on CPU.

BATCH_SIZE = 16

# Only a few images of the requested person
MAX_FORGET_IMAGES = 10

# Small representative retain set
MAX_RETAIN_IMAGES = 30

# One pass for forgetting
ASCENT_EPOCHS = 1

# One pass for retaining
DESCENT_EPOCHS = 1

# Learning rates
ASCENT_LR = 0.001
DESCENT_LR = 0.001


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")

dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=transform
)

class_names = dataset.classes

print("Total Classes :", len(class_names))
print("Total Images  :", len(dataset))


# ============================================================
# LOAD ORIGINAL MODEL
# ============================================================

def load_model():

    model = resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    model.load_state_dict(
        torch.load(
            str(MODEL_PATH),
            map_location=DEVICE
        )
    )

    model.to(DEVICE)

    return model


# ============================================================
# FIND PERSON
# ============================================================

def find_person_index(person_name):

    if person_name not in class_names:

        raise ValueError(
            f"Person '{person_name}' not found "
            f"in the dataset."
        )

    return class_names.index(person_name)


# ============================================================
# CREATE FORGET / RETAIN INDICES
# ============================================================

def create_data_indices(person_name):

    person_index = find_person_index(
        person_name
    )

    forget_indices = []
    retain_indices = []

    for index, (_, label) in enumerate(
        dataset.samples
    ):

        if label == person_index:

            forget_indices.append(index)

        else:

            retain_indices.append(index)

    return (
        forget_indices,
        retain_indices
    )


# ============================================================
# FAST FACIAL UNLEARNING
# ============================================================

def unlearn_person(
    person_name,
    ascent_steps=ASCENT_EPOCHS,
    descent_steps=DESCENT_EPOCHS,
    ascent_lr=ASCENT_LR,
    descent_lr=DESCENT_LR
):

    print("\n")
    print("=" * 60)
    print("FAST FACIAL MACHINE UNLEARNING")
    print("=" * 60)

    print(
        "Target Person :",
        person_name
    )

    print(
        "Total Classes :",
        len(class_names)
    )

    print(
        "Total Images  :",
        len(dataset)
    )

    # ========================================================
    # FIND PERSON
    # ========================================================

    person_index = find_person_index(
        person_name
    )

    print(
        "Person Index  :",
        person_index
    )

    # ========================================================
    # CREATE DATASETS
    # ========================================================

    forget_indices, retain_indices = (
        create_data_indices(
            person_name
        )
    )

    print(
        "Available Forget Images :",
        len(forget_indices)
    )

    print(
        "Available Retain Images :",
        len(retain_indices)
    )

    if len(forget_indices) == 0:

        raise ValueError(
            f"No images found for {person_name}"
        )

    # ========================================================
    # LIMIT DATA FOR FAST DEMO
    # ========================================================

    forget_indices = forget_indices[
        :MAX_FORGET_IMAGES
    ]

    retain_indices = retain_indices[
        :MAX_RETAIN_IMAGES
    ]

    print(
        "Images Used for Forgetting :",
        len(forget_indices)
    )

    print(
        "Images Used for Retaining  :",
        len(retain_indices)
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print("\nLoading original model...")

    model = load_model()

    # ========================================================
    # FREEZE RESNET BACKBONE
    # ========================================================
    #
    # Only the final classification layer is updated.
    #
    # This is the BIG speed improvement.
    #
    # ResNet-50 backbone:
    #        FROZEN
    #
    # Classification layer:
    #        TRAINABLE
    #
    # ========================================================

    for parameter in model.parameters():

        parameter.requires_grad = False

    for parameter in model.fc.parameters():

        parameter.requires_grad = True

    model.train()

    criterion = nn.CrossEntropyLoss()

    # ========================================================
    # DATA LOADERS
    # ========================================================

    forget_dataset = Subset(
        dataset,
        forget_indices
    )

    retain_dataset = Subset(
        dataset,
        retain_indices
    )

    forget_loader = DataLoader(
        forget_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    retain_loader = DataLoader(
        retain_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    # ========================================================
    # PHASE 1
    # GRADIENT ASCENT
    # ========================================================

    print("\n")
    print("-" * 60)
    print("PHASE 1: GRADIENT ASCENT")
    print("-" * 60)

    print(
        "Forgetting:",
        person_name
    )

    optimizer = optim.SGD(
        model.fc.parameters(),
        lr=ascent_lr
    )

    for epoch in range(ascent_steps):

        total_loss = 0.0
        batches = 0

        for images, labels in forget_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            # ------------------------------------------------
            # GRADIENT ASCENT
            # ------------------------------------------------

            (-loss).backward()

            optimizer.step()

            total_loss += loss.item()
            batches += 1

        if batches > 0:

            average_loss = (
                total_loss / batches
            )

        else:

            average_loss = 0.0

        print(
            f"Ascent Step "
            f"[{epoch + 1}/{ascent_steps}] "
            f"Loss: {average_loss:.4f}"
        )

    # ========================================================
    # PHASE 2
    # GRADIENT DESCENT
    # ========================================================

    print("\n")
    print("-" * 60)
    print("PHASE 2: GRADIENT DESCENT")
    print("-" * 60)

    print(
        "Retaining other people..."
    )

    optimizer = optim.SGD(
        model.fc.parameters(),
        lr=descent_lr
    )

    for epoch in range(descent_steps):

        total_loss = 0.0
        batches = 0

        for images, labels in retain_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()
            batches += 1

        if batches > 0:

            average_loss = (
                total_loss / batches
            )

        else:

            average_loss = 0.0

        print(
            f"Descent Step "
            f"[{epoch + 1}/{descent_steps}] "
            f"Loss: {average_loss:.4f}"
        )

    # ========================================================
    # SAVE UNLEARNED MODEL
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    safe_name = person_name.replace(
        " ",
        "_"
    )

    output_path = (
        OUTPUT_DIR
        / f"unlearned_{safe_name}.pth"
    )

    torch.save(
        model.state_dict(),
        str(output_path)
    )

    # ========================================================
    # RESULT
    # ========================================================

    print("\n")
    print("=" * 60)
    print("FACIAL UNLEARNING COMPLETED")
    print("=" * 60)

    print(
        "Forgotten Person :",
        person_name
    )

    print(
        "Forget Images Used :",
        len(forget_indices)
    )

    print(
        "Retain Images Used :",
        len(retain_indices)
    )

    print(
        "Unlearned Model :",
        output_path
    )

    print("=" * 60)

    return str(output_path)


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            "python unlearn.py <person_name>"
        )

        sys.exit(1)

    person_to_forget = sys.argv[1]

    try:

        unlearn_person(
            person_to_forget
        )

    except Exception as e:

        print("\n")
        print("=" * 60)
        print("FACIAL UNLEARNING FAILED")
        print("=" * 60)

        print(
            "Error:",
            e
        )

        sys.exit(1)