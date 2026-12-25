from transformers import BertTokenizer
from transformers import BertModel

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

model = BertModel.from_pretrained("bert-base-uncased")

print("BERT Downloaded Successfully")