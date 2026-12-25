import torch
import torch.nn as nn
from torchvision.models import resnet50

NUM_CLASSES = 5749

# Create the model
model = resnet50(weights=None)

# Replace the final layer
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

# Load saved weights
model.load_state_dict(torch.load("resnet_lfw.pth"))

# Evaluation mode
model.eval()

print("Model loaded successfully!")