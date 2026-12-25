import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights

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
loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)

# Load pretrained ResNet
model = resnet50(weights=ResNet50_Weights.DEFAULT)

model.fc = torch.nn.Linear(
    model.fc.in_features,
    len(dataset.classes)
)

# Evaluation mode
model.eval()

# Get one batch
images, labels = next(iter(loader))

# Pass images through ResNet
with torch.no_grad():
    output = model(images)

print("Input Shape :", images.shape)
print("Output Shape:", output.shape)