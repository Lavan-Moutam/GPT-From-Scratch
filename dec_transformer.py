import torch
import torch.nn as nn
import torch.nn.functional as F


from transformers import GPT2TokenizerFast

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

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
print(tokenizer.vocab_size)

text = """
Once upon a time, there was a little boy named Jack.
Jack loved playing in the garden.
One day, he found a small bird under a tree.
The bird was unable to fly.
Jack carefully picked up the bird and gave it some water.
After a few days, the bird became healthy and flew away.

The sun rises in the east.
People need food and water to survive.
Learning new things helps us understand the world.
Reading books improves our knowledge and imagination.
capital of India Delhi and capital of US is Washington.
"""

token_ids = tokenizer.encode(text)

print(token_ids)
print("\ntotal tokenIDs:", len(token_ids))

print(tokenizer.decode(token_ids))

data = torch.tensor(token_ids, dtype = torch.long)  # converting list of tokenIDs into tensor of tokenIDs

print("data shape:", data.shape)

# let's initialize Decoder class

C = 32       # hidden_size or dimension
n_heads = 4
vocab_size = tokenizer.vocab_size
B=4   # sequences
T=8    # tokens or context length per sequence

dec = Decoder(C, n_heads, T, vocab_size)


# TRAINING LOOP WITH RANDOM BATCH(SEQUENCE) SELECTION:

def get_batch(data):
  ix = torch.randint(0, len(data)-T, (B,))   # gives (4,)

  x = torch.stack([data[i:i+T] for i in ix])   # gives (4,8)
  y = torch.stack([data[i+1:i+T+1] for i in ix])

  return x,y


dec.train()
for step in range(1000):

  tokenIDs,targetIDs = get_batch(data)

  logits = dec(tokenIDs)  # logits shape will be B,T,vocab_size that is 4,8,50257

  loss = F.cross_entropy(
      logits.view(B*T, vocab_size),
      targetIDs.view(B*T)
  )

  optimizer = torch.optim.AdamW(
      dec.parameters(),
      lr = 0.001
  )

  optimizer.zero_grad()

  loss.backward()

  optimizer.step()

  if step%100 == 0:
    print("step:", step, "Loss:", loss.item())

# Next token prediction

dec.eval()

prompt = "capital of India"

tokenIDs = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0)  # bcuz tokenizer returns tokens as list we have to make that list into tensors.

print('prompt IDs:', tokenIDs, '\n', tokenIDs.shape )

with torch.no_grad():  # don't track weights and no gradient calculation cuz it is prediction not training
    logits=dec(tokenIDs)


last_token_logits = logits[ : ,-1, : ]

probs = F.softmax(last_token_logits, dim=-1)

print(probs.sum(dim=-1))

next_token = torch.argmax(probs, dim=-1)   # returns the index of the highest value in probabilities, where that index is tokenID We.K.that so o/p: tensor[index/tokenID]
print("Next TokenID:", next_token.item())   # extracts that index/tokenID from tensor to value
print("Next token:", repr(tokenizer.decode([next_token.item()])))   # that value put into list and decoded

# AUTOREGRESSIVE NEXT TOKEN PREDICTION
# max_context_window = 8. And we know our context length that our model can process
# is 8 tokens in single forward pass, it can pay attention to only 8 tokens.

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
          mask[:,1:] = mask[:,:-1].clone()
          mask[:,0] = False

          sorted_logits = sorted_logits.masked_fill(mask, float('-inf'))
          last_token_logits = last_token_logits.scatter(
              dim=-1,
              index=sorted_indices,
              src=sorted_logits
          )

        # 6.softmax for probs
        probs = F.softmax(last_token_logits/temperature, dim=-1)  # first we divide logits with temp and then softmax applied to get prob distribution

        # 7.next_token prediction
        '''
        next_token = torch.argmax(probs, dim=-1, keepdim=True) # probs gives (1,50257). but this gives single index(1,) but we want (1,1) eg:[[index]] so keepdim=True.
        '''
        next_token = torch.multinomial(probs, num_samples=1)  # No need of keepdim BCZ multinomial by default keeps dimension as it is.

        # 8.Append this next token to IDs
        IDs = torch.cat((IDs, next_token), dim=1)  # dim=1 means append tokens(T) only eg:cat of [[22,36]] & [[index(56)]] -> [[22,36,56]]

  return IDs  # here we return all tokens (added new 20 tokens)

prompt = "One day"

promptIDs = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0)  # unsqueeze(0) does is adds a 0 dimension to tensor of tokenIDs eg: tensor [promptIDs] to tensor [[prom]] - shape is (1,promptIDs)
print(promptIDs.shape)

temperature = 0.8
max_new_tokens = 20  # we will get next 20 tokens after prompt
top_k=3
top_p = 1.0

generated_IDs = generate(promptIDs, max_new_tokens, temperature, top_k, top_p)
print(generated_IDs.shape)
print()

print(repr(tokenizer.decode(generated_IDs[0].tolist())))    # generated[0] does is (1,20+prompt_IDs) -> tensor(20+prompt_IDs,)