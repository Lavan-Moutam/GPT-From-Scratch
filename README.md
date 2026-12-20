# GPT From Scratch

I started this project to understand how GPT and other Large Language Models work internally, instead of just using pretrained models and APIs.

I implemented a decoder-only Transformer from scratch using PyTorch, starting with self-attention and gradually building the complete architecture, training pipeline and text generation.

I'm using the GPT-2 tokenizer from Hugging Face, but the model weights are randomly initialized and trained from scratch.

## What I Have Implemented

- Query, Key and Value projections
- Scaled dot-product attention
- Multi-head self-attention
- Causal masking
- Token and positional embeddings
- Residual connections and Layer Normalization
- Feed-forward neural networks (MLP)
- Multiple Transformer blocks
- Random batch selection
- Next-token prediction
- Loss calculation and backpropagation
- Autoregressive text generation
- Sliding-window context management

## Model Architecture

```text
Input Text
    |
GPT-2 Tokenizer
    |
Token IDs
    |
Token Embeddings + Positional Embeddings
    |
Transformer Block 1
    |
Transformer Block 2
    |
Final Layer Normalization
    |
Language Modeling Head
    |
Logits
    |
Next Token Prediction
```

## Model Configuration

| Parameter                  | Value                    |
| -------------------------- | ------------------------ |
| Architecture               | Decoder-only Transformer |
| Transformer blocks         | 2                        |
| Embedding dimension        | 32                       |
| Attention heads            | 4                        |
| Head dimension             | 8                        |
| MLP hidden dimension       | 128                      |
| Vocabulary size            | 50,257                   |
| Context length             | 8 tokens                 |
| Batch size                 | 4                        |
| Training steps             | 1,000                    |
| Learning rate              | 0.001                    |
| Optimizer                  | AdamW                    |
| Loss function              | Cross-Entropy            |
| Total trainable parameters | 3,242,112                |

The current model has approximately 3.24 million trainable parameters.

## Training

For now, I'm using a small English text corpus to understand and verify the entire training process before moving to a larger dataset.

The text is converted into token IDs using the GPT-2 tokenizer. Random sequences are selected from the dataset, and the target sequences are shifted by one token for next-token prediction.

The model is trained using cross-entropy loss, backpropagation and the AdamW optimizer.

## Text Generation

After training, the model generates text autoregressively by predicting one token at a time and appending it to the input sequence.

Currently, I'm using greedy decoding, which selects the token with the highest probability.

Since the context window is limited to 8 tokens, only the most recent 8 tokens are passed to the model during each forward pass.

## How to Run

Install the required libraries:


pip install -r requirements.txt


Run the Python file:

python dec_transformer.py


## Current Limitations

The model can generate meaningful sentences from the small training corpus, but it mainly memorizes the training data rather than generalizing to unseen English text.

The current context length and training dataset are intentionally small because my initial goal is to understand and implement the complete architecture.

## Future Plans

- [ ] Multinomial sampling
- [ ] Temperature scaling
- [ ] Top-k and top-p sampling
- [ ] Train on the TinyStories dataset
- [ ] Implement training and validation loss
- [ ] Increase context length and model dimensions
- [ ] GPU-accelerated training
- [ ] Save and load model weights
- [ ] Implement KV caching
- [ ] Improve context management
- [ ] Optimize inference performance

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Andrej Karpathy - Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- PyTorch Documentation

## Project Status

Currently under development. I'll keep updating this repository as I learn and implement more concepts related to LLM architecture, training and inference.
