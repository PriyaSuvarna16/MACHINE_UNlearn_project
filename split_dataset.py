import torch
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load dataset
dataset = datasets.ImageFolder(
    root="dataset/lfw/lfw-deepfunneled/lfw-deepfunneled",
    transform=transform
)

print("Total Images:", len(dataset))

# 80% Train, 20% Test
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size]
)

print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)

print("\nDataset split successful!")