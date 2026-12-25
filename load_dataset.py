from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load LFW dataset
dataset = datasets.ImageFolder(
    root="dataset/lfw/lfw-deepfunneled/lfw-deepfunneled",
    transform=transform
)

print("Total Images :", len(dataset))
print("Total Classes:", len(dataset.classes))

print("\nFirst 10 Classes:")
for person in dataset.classes[:10]:
    print(person)