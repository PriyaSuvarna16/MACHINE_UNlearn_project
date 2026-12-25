import csv
import random
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

LFW_PATH = BASE_DIR / "dataset" / "lfw_subset"

BERT_DATA_PATH = (
    BASE_DIR /
    "dataset" /
    "bert_data"
)

BERT_DATA_PATH.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# GET THE SAME 100 PEOPLE USED BY RESNET
# ============================================================

people = sorted([
    folder.name
    for folder in LFW_PATH.iterdir()
    if folder.is_dir()
])


print("=" * 60)
print("CREATING BERT PERSONAL INFORMATION DATASET")
print("=" * 60)

print("Total People Found:", len(people))


if len(people) != 100:

    raise ValueError(
        f"Expected 100 people, but found {len(people)}."
    )


# ============================================================
# GENERATE PROJECT DATA
# ============================================================

records = []


for index, person in enumerate(
    people,
    start=1
):

    # Convert LFW format:
    # George_W_Bush
    #
    # into:
    # George W Bush

    display_name = person.replace(
        "_",
        " "
    )

    # --------------------------------------------------------
    # Synthetic phone number
    # --------------------------------------------------------
    #
    # This is NOT a real person's phone number.
    # It is only project/demo data.
    #

    phone = (
        f"DEMO-{index:03d}"
    )


    # --------------------------------------------------------
    # Generic project classification
    # --------------------------------------------------------

    category = "Public Figure"


    # --------------------------------------------------------
    # Text description
    # --------------------------------------------------------

    description = (
        f"{display_name} is a person represented "
        f"in the personal information dataset used "
        f"for the machine unlearning experiment."
    )


    # --------------------------------------------------------
    # Combined text for BERT
    # --------------------------------------------------------

    text = (
        f"Name: {display_name}. "
        f"Phone Number: {phone}. "
        f"Category: {category}. "
        f"Personal Description: {description}"
    )


    records.append({

        "person": person,

        "name": display_name,

        "phone": phone,

        "category": category,

        "description": description,

        "text": text

    })


# ============================================================
# SAVE COMPLETE DATASET
# ============================================================

all_data_file = (
    BERT_DATA_PATH /
    "personal_details.csv"
)


with open(
    all_data_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "person",
        "name",
        "phone",
        "category",
        "description",
        "text"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(records)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

random.seed(42)

shuffled_records = records.copy()

random.shuffle(
    shuffled_records
)


train_size = int(
    0.8 * len(shuffled_records)
)


train_records = (
    shuffled_records[:train_size]
)

test_records = (
    shuffled_records[train_size:]
)


# ============================================================
# SAVE TRAIN DATA
# ============================================================

train_file = (
    BERT_DATA_PATH /
    "train.csv"
)


with open(
    train_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "person",
        "name",
        "phone",
        "category",
        "description",
        "text"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        train_records
    )


# ============================================================
# SAVE TEST DATA
# ============================================================

test_file = (
    BERT_DATA_PATH /
    "test.csv"
)


with open(
    test_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "person",
        "name",
        "phone",
        "category",
        "description",
        "text"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        test_records
    )


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 60)
print("BERT DATASET CREATED SUCCESSFULLY")
print("=" * 60)

print(
    "Total People :",
    len(records)
)

print(
    "Training Data:",
    len(train_records)
)

print(
    "Testing Data :",
    len(test_records)
)

print(
    "Missing Text :",
    sum(
        1
        for record in records
        if not record["text"].strip()
    )
)

print()
print(
    "Main Dataset:"
)

print(
    all_data_file
)

print()
print(
    "Training Dataset:"
)

print(
    train_file
)

print()
print(
    "Testing Dataset:"
)

print(
    test_file
)

print("=" * 60)