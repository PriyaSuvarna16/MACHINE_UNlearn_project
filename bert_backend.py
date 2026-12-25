import pandas as pd
import torch

from transformers import (
    BertTokenizer,
    BertModel
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "bert-base-uncased"

DATA_FILE = (
    "dataset/bert_data/"
    "personal_details.csv"
)

MAX_LENGTH = 128


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD BERT
# ============================================================

tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME
)

bert = BertModel.from_pretrained(
    MODEL_NAME
)

bert = bert.to(device)

bert.eval()


# ============================================================
# LOAD PERSONAL DATA
# ============================================================

data = pd.read_csv(
    DATA_FILE
)


# ============================================================
# GET PERSON DETAILS
# ============================================================

def get_person_details(person):

    result = data[
        data["person"] == person
    ]

    if result.empty:

        return None

    row = result.iloc[0]

    return {

        "person": row["person"],

        "name": row["name"],

        "phone": row["phone"],

        "category": row["category"],

        "description":
            row["description"],

        "text": row["text"]

    }


# ============================================================
# CREATE BERT EMBEDDING
# ============================================================

def get_embedding(text):

    encoded = tokenizer(
        str(text),

        padding=True,

        truncation=True,

        max_length=MAX_LENGTH,

        return_tensors="pt"
    )


    input_ids = encoded[
        "input_ids"
    ].to(device)


    attention_mask = encoded[
        "attention_mask"
    ].to(device)


    with torch.no_grad():

        outputs = bert(
            input_ids=input_ids,

            attention_mask=attention_mask
        )


    # CLS representation

    embedding = (
        outputs
        .last_hidden_state[:, 0, :]
    )


    return embedding


# ============================================================
# SEARCH PERSON
# ============================================================

def search_person(person):

    details = get_person_details(
        person
    )

    if details is None:

        return None


    embedding = get_embedding(
        details["text"]
    )


    return {

        "details": details,

        "embedding": embedding

    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "BERT PERSONAL INFORMATION BACKEND"
    )

    print("=" * 60)

    print(
        "Total records:",
        len(data)
    )

    print(
        "Device:",
        device
    )


    # Test with one person

    person = data.iloc[0]["person"]


    result = search_person(
        person
    )


    if result:

        print("\nPerson:")

        print(
            result["details"]["name"]
        )

        print("\nPhone:")

        print(
            result["details"]["phone"]
        )

        print("\nCategory:")

        print(
            result["details"]["category"]
        )

        print("\nDescription:")

        print(
            result["details"]["description"]
        )

        print(
            "\nBERT Embedding Shape:"
        )

        print(
            result["embedding"].shape
        )

        print(
            "\nBackend working successfully!"
        )

    else:

        print(
            "Person not found."
        )