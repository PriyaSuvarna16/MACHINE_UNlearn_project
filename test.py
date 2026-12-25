from torchvision.models import resnet50
from torchvision.models import ResNet50_Weights

from transformers import BertTokenizer
from transformers import BertModel

resnet = resnet50(weights=ResNet50_Weights.DEFAULT)

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

bert = BertModel.from_pretrained("bert-base-uncased")

print("Everything Works Successfully!")