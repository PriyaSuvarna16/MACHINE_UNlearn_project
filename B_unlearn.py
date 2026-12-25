import copy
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
    "dataset/bert_data/personal_details.csv"
)

MAX_LENGTH = 128

LEARNING_RATE = 1e-5

UNLEARNING_STEPS = 5


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print("=" * 60)
print("TEXT UNLEARNING EXPERIMENT")
print("=" * 60)

print("Device:", device)


# ============================================================
# LOAD DATA
# ============================================================

data = pd.read_csv(DATA_FILE)

print(
    "Total records:",
    len(data)
)


# ============================================================
# LOAD TOKENIZER
# ============================================================

tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME
)


# ============================================================
# LOAD BERT
# ============================================================

bert = BertModel.from_pretrained(
    MODEL_NAME
)

bert = bert.to(device)


# ============================================================
# EMBEDDING FUNCTION
# ============================================================

def get_embedding(model, text):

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

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    embedding = (
        outputs.last_hidden_state[:, 0, :]
    )

    return embedding


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    embedding1,
    embedding2
):

    return torch.nn.functional.cosine_similarity(
        embedding1,
        embedding2
    ).item()


# ============================================================
# SELECT PERSON
# ============================================================

person = input(
    "\nEnter person to forget: "
).strip()


# ============================================================
# CHECK PERSON
# ============================================================

target_rows = data[
    data["person"] == person
]

if target_rows.empty:

    print(
        "\nPerson not found."
    )

    print(
        "\nAvailable people:"
    )

    for name in data["person"].tolist():

        print(name)

    raise SystemExit


target_text = target_rows.iloc[0]["text"]


print(
    "\nTarget person:",
    person
)


# ============================================================
# SAVE ORIGINAL MODEL
# ============================================================

original_model = copy.deepcopy(
    bert.state_dict()
)


# ============================================================
# ORIGINAL EMBEDDING
# ============================================================

bert.eval()

with torch.no_grad():

    original_embedding = get_embedding(
        bert,
        target_text
    ).detach()


print(
    "\nOriginal embedding generated."
)


# ============================================================
# CREATE UNLEARNING COPY
# ============================================================

unlearn_model = BertModel.from_pretrained(
    MODEL_NAME
)

unlearn_model.load_state_dict(
    original_model
)

unlearn_model = unlearn_model.to(device)

unlearn_model.train()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    unlearn_model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# GRADIENT ASCENT UNLEARNING
# ============================================================

print(
    "\nStarting gradient-ascent forgetting..."
)


for step in range(
    UNLEARNING_STEPS
):

    optimizer.zero_grad()


    current_embedding = get_embedding(
        unlearn_model,
        target_text
    )


    # We want to reduce similarity
    # between the original representation
    # and the current representation.

    similarity = torch.nn.functional.cosine_similarity(
        current_embedding,
        original_embedding
    ).mean()


    # Gradient ASCENT on negative similarity
    #
    # This pushes the representation
    # away from the original representation.

    loss = -similarity


    loss.backward()

    optimizer.step()


    print(
        f"Step [{step + 1}/{UNLEARNING_STEPS}] "
        f"Similarity: {similarity.item():.6f}"
    )


# ============================================================
# FINAL EMBEDDING
# ============================================================

unlearn_model.eval()

with torch.no_grad():

    final_embedding = get_embedding(
        unlearn_model,
        target_text
    )


# ============================================================
# FINAL SIMILARITY
# ============================================================

final_similarity = cosine_similarity(
    original_embedding,
    final_embedding
)


embedding_change = (
    1 - final_similarity
) * 100


# ============================================================
# RESULT
# ============================================================

print("\n")
print("=" * 60)
print("UNLEARNING RESULT")
print("=" * 60)

print(
    "Person:",
    person
)

print(
    f"Original vs Final Similarity: "
    f"{final_similarity:.6f}"
)

print(
    f"Representation Change: "
    f"{embedding_change:.2f}%"
)

print(
    "\nEmbedding size:",
    final_embedding.shape
)

print("=" * 60)

print(
    "\nText unlearning experiment completed."
)