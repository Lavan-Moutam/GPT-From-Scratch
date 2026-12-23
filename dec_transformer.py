
import torch
import torch.nn as nn
import torch.nn.functional as F

# transformers is a HuggingFace library
from transformers import GPT2TokenizerFast

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
print("Tokenizer vocab_size:", tokenizer.vocab_size)

# datasets is a huggingface's library
from datasets import load_dataset

class MHA(nn.Module):
  def __init__(self, C, n_heads, T):
    super().__init__()

    self.n_heads = n_heads
    self.head_size = C//self.n_heads

    # linear projections
    self.Wq = nn.Linear(C, self.n_heads*self.head_size, bias=False)
    self.Wk = nn.Linear(C, self.n_heads*self.head_size, bias=False)
    self.Wv = nn.Linear(C, self.n_heads*self.head_size, bias=False)

    # Wo linear projection
    self.proj = nn.Linear(C, C, bias=False)

    self.register_buffer(
        'tril',torch.tril(torch.ones(T,T))
    )

  def forward(self, x):
    B,T,C = x.shape


    Q = self.Wq(x)
    K = self.Wk(x)
    V = self.Wv(x)

    Q = Q.view(B, T, self.n_heads, self.head_size)
    K = K.view(B, T, self.n_heads, self.head_size)
    V = V.view(B, T, self.n_heads, self.head_size)

    Q = Q.transpose(1,2)
    K = K.transpose(1,2)
    V = V.transpose(1,2)

    wei = Q @ K.transpose(-2,-1)

    wei = wei * (self.head_size ** -0.5)

    wei = wei.masked_fill(self.tril[ :T, :T]==0, float('-inf'))     # Causal self-attention

    wei = F.softmax(wei, dim=-1)

    out = wei @ V

    out = out.transpose(1,2).contiguous()
    out = out.view(B,T,C)

    out = self.proj(out)

    return out

class Mlp(nn.Module):
  def __init__(self, C):
    super().__init__()

    self.net = nn.Sequential(
        nn.Linear(C, C*4),
        nn.ReLU(),
        nn.Linear(C*4, C)
    )

  def forward(self, x):
    return self.net(x)

class Transformer(nn.Module):
  def __init__(self, C, n_heads, T):
    super().__init__()

    self.sa = MHA(C, n_heads, T)

    self.mlp = Mlp(C)

    self.ln1 = nn.LayerNorm(C)

    self.ln2 = nn.LayerNorm(C)

  def forward(self, x):
    x = self.ln1(x + self.sa(x))

    x = self.ln2(x + self.mlp(x))

    return x

class Decoder(nn.Module):
  def __init__(self, C, n_heads, T, vocab_size):
    super().__init__()

    self.token_embeddings = nn.Embedding(vocab_size, C)
    self.position_embeddings = nn.Embedding(T, C)

    self.transformer = nn.Sequential(
        Transformer(C, n_heads, T),
        Transformer(C, n_heads, T)
    )

    self.final_ln = nn.LayerNorm(C)

    self.lm_head = nn.Linear(C, vocab_size, bias=False)

  def forward(self, tokenIDs):
    B,T = tokenIDs.shape

    x = self.token_embeddings(tokenIDs)

    pos = torch.arange(T, device=tokenIDs.device)
    pos_embs = self.position_embeddings(pos)

    x = x + pos_embs    # pos_embs are broadcasted to all the batches

    x = self.transformer(x)

    x = self.final_ln(x)

    logits = self.lm_head(x)

    return logits

print(torch.cuda.is_available())
print()
print(torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
  print(torch.cuda.get_device_name(i))

print()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # makes our code compatible with both GPU and CPU
print(device)

dataset = load_dataset("roneneldan/TinyStories", streaming=True)    # streaming allows us to progressively load data instead of loading whole
print(dataset)                                                      # streaming=True : returns iterable dictionary having train and test dicts

train_data = dataset["train"]                                       # returns train data iterable dictionary from dataset iterable dictionary
val_data = dataset["validation"]                                    # returns validation data iterable dictionary from dataset iterable dictionary

# TinyStories dataset has 22 lakh(2.2M) train stories and 22K validation stories but for now we experiment with 10000 train and 500 val stories
# we'll tokenize all 10000 stories into 1D tensor so that we can pass it to our get_batch(), which expects one dimensional tensor.

def tokenize_dataset(data, num_stories):
  all_token_ids = []

  for sample in data.take(num_stories):

    token_ids = tokenizer.encode(sample["text"])
    token_ids.append(tokenizer.eos_token_id)
    all_token_ids.extend(token_ids)

  return all_token_ids


train_IDs = torch.tensor(tokenize_dataset(train_data, 10000), dtype=torch.long)
val_IDs = torch.tensor(tokenize_dataset(val_data, 500), dtype=torch.long)
print("no of tokens in train_IDs:", len(train_IDs), train_IDs.shape)
print("no of tokens in val_IDs:", len(val_IDs), val_IDs.shape)

# let's initialize Decoder class

C = 32       # hidden_size or dimension
n_heads = 4
B=4   # sequences
T=8    # tokens or context length per sequence
training_steps = 1000

vocab_size = tokenizer.vocab_size

dec = Decoder(C, n_heads, T, vocab_size).to(device)

print(next(dec.parameters()).device)   # (for verify purpose)returns device where 1st tensor of dec.parameters() is residing, that's why next() used

print("Total parameters:", sum(p.numel() for p in dec.parameters()))  #"number of elements" returns the total count of individual values inside a tensor as a single integer.


optimizer = torch.optim.AdamW(
    dec.parameters(),
    lr = 0.001
)

def get_batch(IDs):

  ix = torch.randint(0, len(IDs)-T, (B,))   # gives (4,)

  x = torch.stack([IDs[i:i+T] for i in ix])   # gives (4,8)
  y = torch.stack([IDs[i+1:i+T+1] for i in ix])

  return x.to(device), y.to(device)


# PERIODIC TRAINING AND VALIDATION LOSS DURING TRAINING
'''At every 100 training steps, we temporarily stop updating the weights and evaluate the same model on:
- 100 random training batches to get avg loss.
- 100 random validation batches to get avg loss.
This gives us more stable and comparable estimates using the same model weights.'''

@torch.no_grad
def estimate_loss():
  dec.eval()    # ensures no dropouts
  out = {}      # dict that gonna filled up with avg of 100 random batches from train_IDs and similarly for val_IDs, after every 100 training steps.

  for split in ["train", "val"]:
    data = train_IDs if split == "train" else val_IDs
    losses = torch.zeros(100)

    for k in range(100):
      x, y = get_batch(data)

      logits = dec(x)
      loss = F.cross_entropy(
          logits.view(B*T, vocab_size),
          y.view(B*T)
      )
      losses[k] = loss.item()

    out[split] = losses.mean().item()

  dec.train()
  return out


#------------------------------------------------------------------------------------------

# TRAINING LOOP WITH RANDOM BATCH(SEQUENCE) SELECTION:

dec.train()
for step in range(training_steps):

  if step%100 == 0:
    out = estimate_loss()
    print("step:", step, "train_loss:", out['train'], "val_loss:", out["val"])

  x_train, y_train = get_batch(train_IDs)

  logits = dec(x_train)  # logits shape will be B,T,vocab_size that is 4,8,50257

  loss = F.cross_entropy(
      logits.view(B*T, vocab_size),
      y_train.view(B*T)
  )

  optimizer.zero_grad()

  loss.backward()

  optimizer.step()


# AUTOREGRESSIVE TEXT GENERATION

# max_context_window = 8. And we know our context length that our model can process is 8 tokens in single forward pass, it can pay attention to only 8 tokens.

def generate(promptIDs, max_new_tokens, temperature, top_k, top_p):
  dec.eval()

  IDs = promptIDs

  with torch.no_grad():

    for _ in range(max_new_tokens):

        # 1.restrict context length to T
        cond_IDs = IDs[ : ,-T: ]  # all batches but -8 to end which gives last 8 IDs, so that we send only 8 tokens to model

        # 2.Forward Pass
        logits = dec(cond_IDs)

        # 3.last token's logits
        last_token_logits = logits[ : ,-1, : ]  # all batches-last token-all dimensions(C) , we are doing sliding window for context management

        # 4.Implementing topk
        if top_k is not None:
          values, indices = torch.topk(last_token_logits, k=top_k)  # topk returns top-k values/logits and respective indices of shape (1,values) -> [[values]]
          last_token_logits = last_token_logits.masked_fill(
              last_token_logits < values[ : ,-1: ],
              float('-inf')
          )

        # 5.Implement top_p (cumulative probability sampling)
        if top_p < 1.0:
          sorted_logits, sorted_indices = torch.sort(last_token_logits, descending=True, dim=-1)
          sorted_probs = F.softmax(sorted_logits, dim=-1)
          cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

          mask = cumulative_probs >= top_p
          mask[:,1:] = mask[:,:-1].clone()    # right shift by one
          mask[:,0] = False                   # filling 0th index with False

          sorted_logits = sorted_logits.masked_fill(mask, float('-inf'))
          last_token_logits = last_token_logits.scatter(
              dim=-1,
              index=sorted_indices,
              src=sorted_logits
          )

        # 6.softmax with temperature scaling for probs
        probs = F.softmax(last_token_logits/temperature, dim=-1)  # first we divide logits with temp and then softmax applied to get prob distribution

        # 7.next_token prediction
        '''
        next_token = torch.argmax(probs, dim=-1, keepdim=True) # probs gives (1,50257). but this gives single index(1,) but we want (1,1) eg:[[index]] so keepdim=True.
        '''
        next_token = torch.multinomial(probs, num_samples=1)  # No need of keepdim BCZ multinomial by default keeps dimension as it is.

        # 8.Append this next token to IDs
        IDs = torch.cat((IDs, next_token), dim=1)  # dim=1 means append tokens(T) only eg:cat of [[22,36]] & [[index(56)]] -> [[22,36,56]]

  return IDs  # here we return all tokens (added new 20 tokens)

prompt = "One day, a little girl named Lily"

promptIDs = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0).to(device)  # unsqueeze(0) does is adds a 0 dimension to tensor of tokenIDs eg: tensor [promptIDs] to tensor [[prom]] - shape is (1,promptIDs)
print(promptIDs.shape)

temperature = 0.8
max_new_tokens = 20  # we will get next 20 tokens after prompt
top_k=None
top_p = 0.9

generated_IDs = generate(promptIDs, max_new_tokens, temperature, top_k, top_p)
print(generated_IDs.shape)
print()

print(repr(tokenizer.decode(generated_IDs[0].tolist())))    # generated[0] does is (1,20+prompt_IDs) -> tensor(20+prompt_IDs,)


