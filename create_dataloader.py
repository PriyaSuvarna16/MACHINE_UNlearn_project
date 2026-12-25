from torchvision import datasets, transforms
from torch.utils.data import DataLoader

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

# Create DataLoader
train_loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)

print("Total Batches:", len(train_loader))

# Get one batch
images, labels = next(iter(train_loader))

print("Image Batch Shape:", images.shape)
print("Label Batch Shape:", labels.shape)

print("\nLabels:")
print(labels)