import pandas as pd
import math
import torch
import evaluate
from datasets import Dataset
from torch.optim import AdamW
from transformers import AutoTokenizer , DataCollatorForLanguageModeling, AutoModelForCausalLM, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
model_name = "distilbert/distilgpt2"
checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

with open("Data/dataset.txt", "r", encoding="utf-8") as file:
    text = file.read()

paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

df = pd.DataFrame({"text": paragraphs})

def embedding(examples):
    return tokenizer(examples["text"],truncation=True,max_length=128    )

temp_train,test = train_test_split(df,test_size=0.2,random_state=42)
train,valid = train_test_split(temp_train,test_size=0.2,random_state=42)

train_dataset = Dataset.from_pandas(train, preserve_index=False)
valid_dataset = Dataset.from_pandas(valid, preserve_index=False)
test_dataset = Dataset.from_pandas(test, preserve_index=False)

train_dataset = train_dataset.map(embedding,batched=True,remove_columns=["text"])
valid_dataset = valid_dataset.map(embedding,batched=True,remove_columns=["text"])
test_dataset = test_dataset.map(embedding,batched=True,remove_columns=["text"])

tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)

model.config.pad_token_id = tokenizer.pad_token_id

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm=False)


train_args = TrainingArguments(
    output_dir = "./output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    learning_rate=5e-5,
    fp16=False,
    dataloader_pin_memory=False,
    eval_strategy="epoch",
    save_strategy="epoch"
) 
trainer = Trainer(
    model,
    train_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    data_collator=data_collator
)
trainer.train()

results = trainer.evaluate(eval_dataset=test_dataset)

print("Test Loss:", results["eval_loss"])
print("Test Perplexity:", math.exp(results["eval_loss"]))