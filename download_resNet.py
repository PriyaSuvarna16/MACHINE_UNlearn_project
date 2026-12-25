from torchvision.models import resnet50
from torchvision.models import ResNet50_Weights

model = resnet50(weights=ResNet50_Weights.DEFAULT)

print("ResNet Downloaded Successfully")