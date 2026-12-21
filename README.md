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
- Greedy decoding
- Multinomial sampling
- Temperature scaling
- Top-k sampling
- Top-p (Nucleus) sampling
- Configurable token sampling strategies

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

| Parameter | Value |
|---|---|
| Architecture | Decoder-only Transformer |
| Transformer blocks | 2 |
| Embedding dimension | 32 |
| Attention heads | 4 |
| Head dimension | 8 |
| MLP hidden dimension | 128 |
| Vocabulary size | 50,257 |
| Context length | 8 tokens |
| Batch size | 4 |
| Training steps | 1,000 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Loss function | Cross-Entropy |
| Total trainable parameters | 3,241,920 |

The current model has approximately 3.24 million trainable parameters.

## Training

For now, I'm using a small English text corpus to understand and verify the entire training process before moving to a larger dataset.

The text is converted into token IDs using the GPT-2 tokenizer. Random sequences are selected from the dataset, and the target sequences are shifted by one token for next-token prediction.

The model is trained using cross-entropy loss, backpropagation and the AdamW optimizer.

## Text Generation

After training, the model generates text autoregressively by predicting one token at a time and appending it to the input sequence.

Initially, I implemented greedy decoding, which selects the token with the highest probability. I later extended the generation pipeline with configurable sampling techniques to control the randomness and diversity of generated text.

Since the context window is limited to 8 tokens, only the most recent 8 tokens are passed to the model during each forward pass.

### Sampling Techniques

| Technique : Description |

| Greedy decoding : Selects the token with the highest probability. |
| Multinomial sampling : Randomly selects a token based on its probability distribution. |
| Temperature scaling : Controls the sharpness of the probability distribution by scaling logits before softmax. |
| Top-k sampling : Restricts token selection to the k highest-scoring candidates, including any cutoff ties. |
| Top-p sampling : Dynamically selects candidates based on their cumulative probability. |

### Text Generation Pipeline

```text
Input Token IDs
    |
Sliding-Window Context
    |
Transformer Forward Pass
    |
Last-Token Logits
    |
Temperature Scaling (Optional)
    |
Top-k Filtering (Optional)
    |
Top-p Filtering (Optional)
    |
Softmax
    |
Multinomial Sampling
    |
Append Selected Token
    |
Repeat
```

### Configurable Sampling Parameters

I implemented the generation function so that sampling techniques can be enabled independently or combined without modifying the model architecture or retraining the model.

| Parameter | Default | Purpose |
|---|---|---|
| temperature | 1.0 | Controls randomness |
| top_k | None | Restricts the number of candidate tokens |
| top_p | 1.0 | Restricts cumulative probability |
| max_new_tokens | User-defined | Number of new tokens to generate |

By default, the current generation function uses multinomial sampling without additional filtering or temperature scaling.

### Example Usage

```python
# Multinomial sampling
generate(promptIDs, 30)

# Temperature scaling
generate(promptIDs, 30, temperature=0.7)

# Top-k sampling
generate(promptIDs, 30, top_k=10)

# Top-p sampling
generate(promptIDs, 30, top_p=0.9)

# Combined sampling techniques
generate(
    promptIDs,
    max_new_tokens=30,
    temperature=0.8,
    top_k=10,
    top_p=0.9
)
```

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Python file:

```bash
python dec_transformer.py
```

## Current Limitations

The model can generate meaningful sentences from the small training corpus, but it mainly memorizes the training data rather than generalizing to unseen English text.

The current context length and training dataset are intentionally small because my initial goal is to understand and implement the complete architecture.

Although the sampling techniques provide greater control over text generation, they do not improve the knowledge learned by the model during training.

The model currently recomputes attention for the active context during every generation step because KV caching has not yet been implemented.

## Future Plans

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
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

## Project Status

Currently under development.

I have completed the initial decoder-only Transformer architecture, training pipeline, autoregressive text generation and configurable token sampling strategies.

My next goal is to train the model on a larger English text dataset and evaluate its ability to generalize beyond the training data.

I'll keep updating this repository as I learn and implement more concepts related to LLM architecture, training and inference.