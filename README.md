# MyFirstLanguageModel – Custom Text Generation Using GPT-2

MyFirstLanguageModel is a small Natural Language Processing (NLP) project that demonstrates how to fine-tune a pretrained GPT-2 language model on a custom text dataset to generate context-aware text continuations.

The project explores the complete Hugging Face fine-tuning workflow, from dataset preparation and tokenization to model training, evaluation, and text generation.

## Overview

The objective of MyFirstLanguageModel is to understand how pretrained language models can be adapted to domain-specific text using transfer learning and fine-tuning.

Instead of training a large language model from scratch, this project uses DistilGPT-2 and fine-tunes it on a custom Artificial Intelligence and Machine Learning text dataset.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face Evaluate
- Pandas
- Scikit-learn

## Model Information

| Parameter | Details |
|---|---|
| Base Model | DistilGPT-2 |
| Architecture | Decoder-only Transformer |
| Task | Causal Language Modeling |
| Training Method | Fine-tuning |
| Maximum Sequence Length | 128 |
| Epochs | 3 |
| Batch Size | 2 |
| Learning Rate | 5e-5 |
| Hardware | CPU |

## Project Workflow

1. **Dataset Loading:** Load custom text data from a TXT file.
2. **Data Preprocessing:** Extract paragraphs and organize them using Pandas.
3. **Dataset Splitting:** Divide the dataset into training, validation, and testing sets.
4. **Tokenization:** Convert text into numerical token IDs using the GPT-2 tokenizer.
5. **Dynamic Padding:** Use a data collator to dynamically pad sequences within batches.
6. **Model Loading:** Load pretrained DistilGPT-2 weights.
7. **Fine-tuning:** Train the model using the Hugging Face Trainer API.
8. **Evaluation:** Evaluate the model using loss and perplexity.
9. **Text Generation:** Generate text continuations using custom prompts.

## Dataset

The model was fine-tuned on a small custom text dataset covering topics such as:

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Natural Language Processing
- Transformers
- Tokenization
- Fine-tuning
- PyTorch
- Language Modeling

The dataset contains approximately 2,455 words and is intended for educational experimentation.

## Training Results

The model was trained for three epochs using CPU-based training.

| Metric | Result |
|---|---:|
| Training Loss | 3.778 |
| Validation Loss | 3.617 |
| Test Loss | 3.624 |
| Test Perplexity | 37.48 |
| Training Time | 73.4 seconds |

These results represent an initial experiment on a very small dataset and should not be interpreted as evidence of strong generalization.

## Text Generation Example

**Input Prompt:**

```text
Artificial intelligence is
```

**Generated Output:**

```text
Artificial intelligence is a network of artificial intelligence
algorithms that can predict a person's behavior, and perform
a task in a language...
```

The generated output demonstrates how a fine-tuned autoregressive language model predicts subsequent tokens based on the provided context.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd MyFirstLanguageModel
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Train the model

```bash
python train.py
```

### 6. Generate text

```bash
python generate.py
```

## Project Structure

```text
MyFirstLanguageModel/
│
├── Data/
│   └── dataset.txt
│
├── output/
│   └── Model checkpoints
│
├── train.py
├── generate.py
├── requirements.txt
└── README.md
```

## Key Learnings

Through this project, I explored:

- Pretrained language models and tokenizers.
- Causal Language Modeling.
- Hugging Face Datasets.
- Dynamic padding and data collators.
- Hugging Face Trainer API.
- Model fine-tuning using PyTorch.
- Training and evaluation workflows.
- Loss and perplexity.
- Autoregressive text generation.
- CPU-based model training.

## Future Improvements

- Experiment with larger and more diverse datasets.
- Improve generated text quality.
- Experiment with different training configurations.
- Implement a Transformer language model from scratch using PyTorch.
- Compare pretrained fine-tuning with training from scratch.

## Acknowledgements

- [Hugging Face](https://huggingface.co/)
- [PyTorch](https://pytorch.org/)
- [OpenAI GPT-2](https://huggingface.co/openai-community/gpt2)

---

**MyFirstLanguageModel** – Learning how language models work, one token at a time.