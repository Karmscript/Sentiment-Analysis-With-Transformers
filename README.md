# Sentiment Analysis Using a Transformer Built from Scratch

A PyTorch implementation of a Transformer-based binary sentiment classifier, trained from scratch on the IMDB movie reviews dataset.

## Overview

This project implements and trains a Transformer model from scratch to classify movie reviews as either positive or negative. Rather than fine-tuning an existing pretrained language model, I implemented the core Transformer components, including token and positional embeddings, scaled dot-product self-attention, multi-head attention, feed-forward networks, and stacked Transformer blocks.

The project explores how the Transformer architecture can be adapted from sequence modelling to text classification, using mean pooling to obtain a fixed-length representation of each review and a linear classification head to predict its sentiment.

The model was trained on the IMDB dataset, achieving **77.12% test accuracy** after five epochs.

## Project Objectives

- Explore and preprocess the IMDB movie reviews dataset.
- Implement a custom PyTorch Dataset and DataLoader for text processing.
- Understand and implement the core components of the Transformer architecture.
- Adapt a Transformer model for binary text classification.
- Train the model using backpropagation and evaluate its performance on unseen data.

## Model Architecture

The model is implemented using PyTorch and consists of the following components:

1. **Token Embeddings:** Maps token IDs to dense vector representations.
2. **Positional Embeddings:** Encodes token positions to provide the model with sequence-order information.
3. **Multi-Head Self-Attention:** Uses multiple attention heads to learn relationships between tokens.
4. **Feed-Forward Networks:** Applies nonlinear transformations to token representations using GELU activation.
5. **Transformer Blocks:** Stacks attention and feed-forward layers with residual connections and layer normalization.
6. **Mean Pooling:** Aggregates the final token representations into a single sequence-level representation.
7. **Classification Head:** Maps the pooled representation to two output logits corresponding to positive and negative sentiment.

### Architecture Configuration

| Parameter | Value |
|---|---:|
| Vocabulary size | 30,522 |
| Embedding dimension | 252 |
| Number of Transformer blocks | 6 |
| Number of attention heads | 6 |
| Attention head dimension | 42 |
| Maximum sequence length | 128 |
| Dropout | 0.1 |
| Number of output classes | 2 |

**Note:** The model uses the `bert-base-uncased` tokenizer for subword tokenization. Its pretrained weights are not used; the Transformer model's parameters are randomly initialized and learned during training.

## Dataset

The project uses the [IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/), which contains 50,000 labelled movie reviews.

| Dataset | Number of reviews |
|---|---:|
| Training set | 25,000 |
| Validation set | 2,500 |
| Test set | 25,000 |

The original training set was shuffled and divided into:
- 22,500 training reviews (90%).
- 2,500 validation reviews (10%).

The test set was kept separate for final model evaluation.

Each review was assigned a binary label:
- `1`: Positive sentiment.
- `0`: Negative sentiment.

### Data Preprocessing

- Loaded reviews from the dataset's positive and negative directories.
- Explored review distributions, class balance, and text lengths.
- Tokenized reviews using Hugging Face's `bert-base-uncased` tokenizer.
- Applied truncation and padding to a maximum sequence length of 128 tokens.
- Converted tokenized sequences and labels into PyTorch-compatible inputs.

## Training

The model was trained using the following configuration:

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Loss function | Cross-Entropy Loss |
| Batch size | 32 |
| Epochs | 5 |
| Hardware | GPU (CUDA), when available |

The training process involved:
1. Forward propagation to generate classification logits.
2. Computing cross-entropy loss against the true labels.
3. Backpropagation to calculate gradients.
4. Updating model parameters using AdamW.
5. Evaluating validation accuracy after each epoch.

The trained model's parameters were saved in `sentiment_analyzer.pth` using PyTorch's `state_dict`.

## Results

The trained Transformer achieved:

| Evaluation metric | Result |
|---|---:|
| Test accuracy | **77.12%** |

The result demonstrates that a Transformer architecture implemented and trained from randomly initialized parameters can learn useful representations for sentiment classification without relying on pretrained language-model weights.

## Technologies Used

- **Python:** Core programming language.
- **PyTorch:** Neural network implementation, model training, and tensor operations.
- **Hugging Face Transformers:** Tokenization using `AutoTokenizer`.
- **Pandas & NumPy:** Dataset manipulation and numerical operations.
- **Matplotlib & Plotly:** Exploratory data analysis and visualization.

## Repository Structure

```text
.
├── Sentiment_Analysis_Transformer.ipynb
├── sentiment_analyzer.pth
└── README.md
```

*The structure above is illustrative; adjust the filenames to match the actual repository.*

## Running the Project

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Install dependencies

```bash
pip install torch transformers pandas numpy matplotlib plotly
```

### 3. Download the dataset

Download the [IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) and extract `aclImdb_v1.tar.gz`.

Ensure that the extracted dataset follows this structure:

```text
aclImdb/
├── train/
│   ├── pos/
│   ├── neg/
│   └── unsup/
└── test/
    ├── pos/
    └── neg/
```

Update the dataset directory paths in the notebook to match your local environment.

### 4. Run the notebook

Open `Sentiment_Analysis_Transformer.ipynb` in Jupyter Notebook or Google Colab and execute the cells sequentially.

A CUDA-enabled GPU is recommended to reduce training time.

## Key Takeaways

This project provided practical experience implementing the Transformer architecture at the component level and adapting it for a downstream classification task. It also highlighted the computational demands of training Transformers from scratch and the importance of evaluating model performance on data not used during training.

