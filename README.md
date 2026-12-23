# GPT From Scratch

I started this project to understand how GPT and other Large Language Models work internally, instead of just using pretrained models and APIs.

I implemented a decoder-only Transformer from scratch using PyTorch, starting with self-attention and gradually building the complete architecture, training pipeline and text generation.

I'm using the GPT-2 tokenizer from Hugging Face, but the model weights are randomly initialized and trained from scratch. After verifying the architecture on a small English text corpus, I moved to the TinyStories dataset and implemented GPU-accelerated training and validation loss evaluation.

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
- TinyStories dataset streaming and tokenization
- End-of-story token handling
- Separate training and validation datasets
- GPU-accelerated training using CUDA
- Periodic training and validation loss evaluation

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
| Training steps per experiment | 1,000 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Loss function | Cross-Entropy |
| Evaluation interval | 100 steps |
| Evaluation batches per split | 100 |
| Total trainable parameters | 3,241,920 |

The current model has approximately 3.24 million trainable parameters.

## Dataset

Initially, I used a small English text corpus to verify the complete training and generation pipeline. I later moved to [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), a dataset of short stories written using simple English.

I used Hugging Face Datasets in streaming mode to load a subset of the dataset without downloading the entire corpus upfront.

| Dataset split | Stories selected | Total tokens (including EOS) |
|---|---:|---:|
| Training | 10,000 | 2,162,078 |
| Validation | 500 | 100,955 |

Each story is tokenized using the GPT-2 tokenizer, and an end-of-sequence (EOS) token is appended to mark its boundary. The token IDs are combined into separate one-dimensional training and validation tensors.

## Training

Random sequences are selected from the training tensor, and their target sequences are shifted by one token for next-token prediction. Both input and target batches have shape `(B, T)`.

The model is trained using cross-entropy loss, backpropagation and the AdamW optimizer.

### GPU-Accelerated Training

I extended the training pipeline to support CUDA using PyTorch. The model parameters and registered buffers are moved to the GPU, while the tokenized datasets remain in CPU memory. Input and target batches are transferred to the selected device as needed.

The code can fall back to the CPU when CUDA is unavailable.

### Training and Validation Loss

Every 100 training steps, I evaluate the model on 100 randomly selected batches from each dataset split and calculate their average cross-entropy losses.

During evaluation, the model is placed in evaluation mode and gradient tracking is disabled. No parameters are updated. The model is then returned to training mode to continue training.

Evaluating both splits using the same model weights helps me compare training performance with performance on unseen validation data and monitor potential overfitting or underfitting.

### Experimental Results

The following results are from a 1,000-step TinyStories training experiment.

| Step | Training loss | Validation loss |
|---:|---:|---:|
| 0 | 6.5537 | 6.3559 |
| 100 | 6.4831 | 6.3509 |
| 200 | 6.2052 | 6.2092 |
| 300 | 6.1265 | 6.0790 |
| 400 | 6.0446 | 5.8141 |
| 500 | 5.7620 | 5.8139 |
| 600 | 5.7497 | 5.6381 |
| 700 | 5.6662 | 5.5416 |
| 800 | 5.5625 | 5.3528 |
| 900 | 5.5020 | 5.3260 |

Both losses decreased during the experiment, with no clear evidence of overfitting in the recorded evaluations. However, these are estimates from random batches rather than measurements over the entire datasets.

The starting loss is lower than the expected loss of a freshly initialized model (approximately 10.825 for this vocabulary size), so this run should not be treated as a verified fresh-initialization baseline. The final recorded evaluation is at step 900, not step 1,000.

## Text Generation

After training, the model generates text autoregressively by predicting one token at a time and appending it to the input sequence.

Initially, I implemented greedy decoding, which selects the token with the highest probability. I later extended the generation pipeline with configurable sampling techniques to control the randomness and diversity of generated text.

Since the context window is limited to 8 tokens, only the most recent 8 tokens are passed to the model during each forward pass.

### Sampling Techniques

| Technique | Description |
|---|---|
| Greedy decoding | Selects the token with the highest probability. |
| Multinomial sampling | Randomly selects a token based on its probability distribution. |
| Temperature scaling | Controls the sharpness of the probability distribution by scaling logits before softmax. |
| Top-k sampling | Restricts token selection to the k highest-scoring candidates, including any cutoff ties. |
| Top-p sampling | Dynamically selects candidates based on their cumulative probability. |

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

### Sample Output After TinyStories Training

**Prompt:**

```text
'One day, a little girl named Lily
```

**Generated output (including the prompt):**

```text
'One day, a little girl named Lily. She was a wheel went was so through. Itmy there was a dog was but. She
```

The input contained 8 tokens, and the output contained 28 tokens, including 20 newly generated tokens.

The model has started producing common English words, punctuation and story-like patterns, but the generated sentences are not yet grammatically or logically coherent. This is an early experiment rather than a fully trained language model.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

For the TinyStories experiment, make sure Hugging Face Datasets is also installed:

```bash
pip install datasets
```

Run the original Python implementation:

```bash
python dec_transformer.py
```

For the TinyStories experiment, open the training notebook in Jupyter or Google Colab and run the cells in order. Enable a GPU runtime in Colab to use CUDA acceleration.

## Current Limitations

- The context window is limited to 8 tokens, which makes it difficult to maintain long-range context and story consistency.
- The model has a small embedding dimension and only two Transformer blocks.
- Only a subset of TinyStories has been used, and the training budget is limited.
- Generated text is not yet consistently grammatical or coherent.
- Sampling techniques control generation but do not improve the knowledge learned during training.
- The model recomputes attention for the active context during every generation step because KV caching has not yet been implemented.
- Model and optimizer checkpointing has not yet been implemented.

## Future Plans

- [ ] Save and load model and optimizer checkpoints
- [ ] Resume training from checkpoints
- [ ] Increase context length and model dimensions
- [ ] Train for more steps and compare model performance
- [ ] Implement KV caching
- [ ] Improve context management
- [ ] Optimize inference performance

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- CUDA
- Google Colab / Jupyter Notebook

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Andrej Karpathy - Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
- [TinyStories Dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

## Project Status

Currently under development.

I have completed the initial decoder-only Transformer architecture, training pipeline, autoregressive text generation and configurable token sampling strategies. I have also completed an initial TinyStories training experiment using GPU acceleration and periodic training and validation loss evaluation.

My next goal is to implement model checkpointing, preserve the current model for comparison, and then scale the architecture and training budget to improve text generation.

I'll keep updating this repository as I learn and implement more concepts related to LLM architecture, training and inference.
