# nanoGPT from scratch

A character-level GPT (decoder-only transformer) built from scratch in PyTorch to deeply understand how language models work — no high-level libraries, every component implemented by hand: self-attention, multi-head attention, positional embeddings, transformer blocks, LayerNorm, and the training/generation loop.

Trained on tiny-shakespeare. Built and trained on a free Colab GPU (originally prototyped on a CPU laptop).

> Inspired by Andrej Karpathy's "Let's build GPT" — rebuilt from a blank file from memory to actually own the concepts, then extended with LayerNorm, dropout, and a 4× feed-forward expansion.

## Results

| Model | Val loss |
|-------|----------|
| Bigram baseline | ~2.49 |
| + self-attention + transformer blocks | ~2.12 |
| + LayerNorm + dropout + 4× feed-forward | **~1.52** |

<!-- TODO: paste a real generated sample here from sample_output.txt -->
Sample generation after training:
```
Of bloody was time; for 'tis in time has mocked
to much sufficiently. Sir, unhalleus
imaginess
without like an actitud; some changely; there's agament-tches
apprehend: and it will be but think not of be
pleased so with a greatening ears; request that
the cattles that the hear is, of oble the officers, pray, but
shave beasts tainfy caased black but the body.
Man a world court?

ESCALUS:
Ay, good night.

POMPEY:
I'll desir.
Sir, he is chorses: see your last seldom out
To me open.

Clown:
'Twas my unright t'sy pity. Set deceitations, who child
stand upon his son: we have well almost bossoms us
Where more nobles. I'll nest the trumble.

DUCHESS:
Do you bring corse, go, altery!

All:Then, the neuveliar is foot within;
That which thu beast stir.

Provost:
Your belly, if he's a lord, madam, the neurable word,
We'll but that offer it, wet nor bond to yonder,
The girteeming 'she amendmention Marcius's sea,
Though being so once annoy'd in the heavens told
The chief thousand come.
Both these safe
```

## What I implemented (and understood)

- **Tokenization:** character-level encode/decode
- **Self-attention** with scaled dot-product (`/ sqrt(head_size)`) and a causal mask
- **Multi-head attention** with output projection
- **Transformer block:** pre-norm LayerNorm + residual connections + feed-forward (4× expansion)
- **Token + positional embeddings**
- **Training loop:** AdamW, cross-entropy, train/val loss estimation
- **Autoregressive generation:** softmax → sample → append → repeat

## Run it

```bash
pip install -r requirements.txt
# download the dataset:
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python gpt.py
```

## Things that clicked while building this

- Why attention scores are divided by √head_size (softmax saturation / vanishing gradients)
- Why the causal mask is mandatory (a decoder must not see future tokens it's trying to predict)
- Why every position produces a prediction during training, but only the last is used at generation (because for the input[:i], the output means next character appears at output[i], so input[:last_tokn] the next token to be happen will occur at output[last_tokn])
- Why this generation loop is wasteful and motivates the KV cache used in production serving (Each step re-feeds the whole sequence and recomputes attention for every token, but only the last position's prediction is used — O(T²) of mostly redundant work. Since past tokens' keys/values never change, production serving caches them and only computes K/V for the new token, making generation ~linear. This is the core idea behind vLLM/PagedAttention.)

## Files

- `gpt.py` — clean, runnable model + training script
- `nano_GPT.ipynb` — annotated build journey (the step-by-step version)
- `requirements.txt` — dependencies

## What's next

This is the foundation. Building toward production AI/agent infrastructure: inference optimization (KV cache, batching, quantization), RAG, and agent systems.
