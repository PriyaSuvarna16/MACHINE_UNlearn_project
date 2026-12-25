import os
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertModel
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "bert-base-uncased"

TRAIN_FILE = "dataset/bert_data/train.csv"

MODEL_DIR = "bert_unlearning_model"

BATCH_SIZE = 4

EPOCHS = 3

LEARNING_RATE = 2e-5

MAX_LENGTH = 128


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("BERT TRAINING")
print("=" * 60)

print("Device:", device)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(TRAIN_FILE)

print("Training records:", len(df))

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# CREATE PERSON LABELS
# ============================================================

people = sorted(
    df["person"].unique()
)

person_to_label = {
    person: index
    for index, person in enumerate(people)
}

df["label"] = df["person"].map(
    person_to_label
)

num_classes = len(
    person_to_label
)

print(
    "Number of classes:",
    num_classes
)


# ============================================================
# TOKENIZER
# ============================================================

tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME
)


# ============================================================
# DATASET CLASS
# ============================================================

class PersonalDataset(Dataset):

    def __init__(
        self,
        dataframe
    ):

        self.data = dataframe

    def __len__(self):

        return len(self.data)

    def __getitem__(
        self,
        index
    ):

        row = self.data.iloc[index]

        text = str(
            row["text"]
        )

        label = int(
            row["label"]
        )

        encoded = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {

            "input_ids":
                encoded["input_ids"].squeeze(0),

            "attention_mask":
                encoded["attention_mask"].squeeze(0),

            "label":
                torch.tensor(
                    label,
                    dtype=torch.long
                )
        }


# ============================================================
# DATALOADER
# ============================================================

dataset = PersonalDataset(df)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# ============================================================
# BERT MODEL
# ============================================================

bert = BertModel.from_pretrained(
    MODEL_NAME
)


# ============================================================
# CLASSIFICATION MODEL
# ============================================================

class BertClassifier(
    torch.nn.Module
):

    def __init__(
        self,
        bert_model,
        num_classes
    ):

        super().__init__()

        self.bert = bert_model

        self.dropout = torch.nn.Dropout(
            0.3
        )

        self.classifier = torch.nn.Linear(
            768,
            num_classes
        )


    def forward(
        self,
        input_ids,
        attention_mask
    ):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # CLS token representation

        cls_output = outputs.last_hidden_state[
            :, 0, :
        ]

        cls_output = self.dropout(
            cls_output
        )

        logits = self.classifier(
            cls_output
        )

        return logits


# ============================================================
# INITIALIZE MODEL
# ============================================================

model = BertClassifier(
    bert,
    num_classes
)

model = model.to(device)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

model.train()

print("\nStarting training...\n")


for epoch in range(EPOCHS):

    total_loss = 0

    correct = 0

    total = 0


    for batch in loader:

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch[
            "label"
        ].to(device)


        # Clear gradients

        optimizer.zero_grad()


        # Forward pass

        outputs = model(
            input_ids,
            attention_mask
        )


        # Calculate loss

        loss = criterion(
            outputs,
            labels
        )


        # Backpropagation

        loss.backward()


        # Update weights

        optimizer.step()


        # Statistics

        total_loss += loss.item()


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)


    average_loss = (
        total_loss /
        len(loader)
    )

    accuracy = (
        correct / total
    ) * 100


    print(
        f"Epoch [{epoch + 1}/{EPOCHS}]"
    )

    print(
        f"Loss     : {average_loss:.4f}"
    )

    print(
        f"Accuracy : {accuracy:.2f}%"
    )

    print()


# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


torch.save(
    model.state_dict(),
    os.path.join(
        MODEL_DIR,
        "bert_personal_details.pth"
    )
)


# Save label mapping

import json

with open(
    os.path.join(
        MODEL_DIR,
        "label_mapping.json"
    ),
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        person_to_label,
        file,
        indent=4
    )


print("=" * 60)
print("BERT TRAINING FINISHED")
print("=" * 60)

print(
    "Model saved to:"
)

print(
    os.path.join(
        MODEL_DIR,
        "bert_personal_details.pth"
    )
)

print(
    "\nLabel mapping saved to:"
)

print(
    os.path.join(
        MODEL_DIR,
        "label_mapping.json"
    )
)

print("=" * 60)