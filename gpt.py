## A nano-GPT implementation in PyTorch, heavily inspired by Andrej Karpathy's minGPT.  
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import urllib.request
device = 'cuda' if torch.cuda.is_available() else 'cpu'

lr = 3e-4
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
block_size = 256
batch_size = 64
max_iters = 5000
eval_iters = 200
eval_interval = 500
data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
if not os.path.exists('input.txt'):
    urllib.request.urlretrieve(data_url, "input.txt")

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    m.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = m(xb, yb)
            losses[i] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, idx):
        return self.net(idx)

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones((block_size, block_size))))
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx):
        '''
            idx : [B, T, n_embd]
        '''
        B, T, C = idx.shape
        k = self.key(idx) # [B, T, head_size]
        q = self.query(idx)
        v = self.value(idx)

        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # we need to tril[:T, :T] because the tril ahs the dimension
                                                                     # has the dimension of block_size X block_size but it may happen that
                                                                     # idx doesn't have the block_size number of terms.
        wei = F.softmax(wei, dim = -1)
        wei = self.dropout(wei)
        out = wei @ v # (B, T, head_size)
        return out


class MulitHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList(Head(head_size) for _ in range(num_heads))
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx):
        out = torch.cat([h(idx) for h in self.heads], dim = -1) ## h(x) : [B, T, C/n_head]
        out = self.proj(out)
        out = self.dropout(out)
        return out

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa_heads = MulitHeadAttention(n_head, n_embd//n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa_heads(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class nanoGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        '''
            idx : [Batch, T, ],  T: data[i: i + block_size]
            target: Actual Output vector = data[i+1: i + block_size + 1]
        '''
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb ## (B, T, n_embd)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            lg = logits.clone()
            lg = lg.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(lg, targets)
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:,-block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:,-1,:]
            probs = F.softmax(logits, dim = -1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim = 1)
        return idx



if __name__ == '__main__':
    with open('input.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    print(f"Length of Vocab: {len(chars)}")

    stoi = {ch:i for i,ch in enumerate(chars)}
    itos = {i:ch for i,ch in enumerate(chars)}

    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    ## Generating Train and Validation Tensors
    data = torch.tensor(encode(text), dtype=torch.long, device=device)
    n = int(0.9*len(data))
    train_data = data[:n]
    val_data = data[n:] 

    print(f"Train data length: {len(train_data)}")
    print(f"Val data length: {len(val_data)}")

    m = nanoGPT(vocab_size)
    m = m.to(device)
    optimizer = torch.optim.AdamW(m.parameters(), lr = lr)

    for i in range(max_iters):
        if i % eval_interval == 0:
            out = estimate_loss()   ##  
            print(f"Training Loss: {out['train']}, Validation Loss: {out['val']}")
        xb, yb = get_batch('train')
        logits, loss = m(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(f"Final Loss: {loss.item()}")

    idx = torch.zeros((1,1), dtype = torch.long, device = device)
    print(decode(m.generate(idx, 1000)[0].tolist()))

    