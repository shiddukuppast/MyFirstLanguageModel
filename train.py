import pandas as pd
import torch
from torch.optim import AdamW
from transformers import AutoTokenizer , DataCollatorWithPadding, AutoModelForCausalLM
from sklearn.model_selection import train_test_split
model_name = "distilbert/distilgpt2"
checkpoint = "bert-base-uncased"


with open("Data/dataset.txt", "r", encoding="utf-8") as file:
    text = file.read()

def embedding(txt):
    return tokenizer(txt)

temp_train,test = train_test_split(text,test_size=0.2,random_state=42)
train,valid = train_test_split(temp_train,test_size=0.2,random_state=42)

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
encoded = embedding(train)
data_collector = DataCollatorWithPadding(tokenizer=tokenizer)

model = AutoModelForCausalLM.from_pretrained(model_name)
