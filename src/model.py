from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Decoder-only transformer for symbolic music token sequences. Reads a token sequence and, at
every position, scores every vocabulary token as the possible next one

This is the frozen "target" model that both speculative decoding and Medusa
are built on, so it is written to expose what those methods need:
  - a normal forward pass that returns logits at every position (used for
    parallel verification of draft tokens)
  - optional access to the final hidden states (the input Medusa heads read).
"""

@dataclass
class ModelConfig:
    # baseline model has 6 layers, 4 heads, and is 256 neurons wide
    vocab_size: int
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        # initialize nn.Module
        super().__init__()

        # we want to divide the token embedding evenly across the attention heads (each head operates on a different portion of the embedding dimension)
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head

        # query (what am I looking for?), key (what info can I offer?), value (what info do I actually provide?) layers
        self.q = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.k = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.v = nn.Linear(cfg.n_embd, cfg.n_embd)

        # takes the output of attention and transforms it so it can be used by the rest of the neural network
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)

        # apply the dropout rate specified in ModelConfig to attention connections and resulting representation (attention projection)
        # ensures model isn't overly dependent on particular attention connections, representations aren't overly dependent on particular activations
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # batch size (# musical sequences processed simultaneously), # tokens in a sequence, embedding size
        B, T, C = x.shape
        head_size = C // self.n_head

        # arrange the 256 numbers into the separate attention heads, and swap the token and head dimensions so it's easier for PyTorch to perform attention per head
        q = self.q(x).view(B, T, self.n_head, head_size).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, head_size).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, head_size).transpose(1, 2)

        # takes dot product of Query with the Keys of all other tokens, converts the scores to probabilities, then takes a weight sum of the Values of the tokens
        # is_causal=True so each position can only look at earlier positions
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.attn_drop if self.training else 0.0,
        )

        # glue the heads back together, concatenating the outputs from all attention heads into one (n_head x head_size)-dimensional representation per token
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # applies the learned projection and applies residual dropout
        return self.resid_drop(self.proj(y))

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # create a linear layer that expands the embedding size by a factor of 4 
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        # learn a projection back down to original embedding size
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # apply linear transformation, apply GELU activation function, then compress back down and apply dropout
        return self.drop(self.proj(F.gelu(self.fc(x))))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # normalize each token's feature vector independently for stable training, once before attention and once before the MLP
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        # residual connections, so a block just needs to learn an adjustment to the existing representation (not an entirely new representation every time)
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class MusicTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        # learned token embedding vector (turning the token id into a meaningful numerical representation of size n_embd)
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # learned positional embedding vector (so the model can understand where each token occurs in the sequence)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        # create n_layer Blocks, stacked
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        # normalize the final representations before the final prediction layer
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # turns the learned representation into an actual token prediction (a probability for each token in the vocabulary)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def num_params(self):
        # count number of parameters (tunable weights) in the model for reporting purposes
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, return_hidden=False):
        # input is batch size (# of sequences) x sequence length (# of tokens per sequence)
        B, T = idx.shape
        # ensure sequence length is equal to block size (since we only have that many positional embeddings)
        assert T <= self.cfg.block_size, f"sequence length {T} exceeds block_size {self.cfg.block_size}"

        # create a position id for each token
        pos = torch.arange(T, device=idx.device)
        # look up the embedding for each token id and the previously created positional embeddings, add them together (broadcasted across the batches), then apply dropout
        x = self.drop(self.wte(idx) + self.wpe(pos))
        # loop through all the Transformer blocks (each block reprocesses and updates the representations from the previous block)
        for block in self.blocks:
            x = block(x)
        # apply the final normalization and prediction layers, outputting next token probability distributions for every token in every batch
        hidden = self.ln_f(x)
        logits = self.lm_head(hidden)

        # calculate the cross entropy loss across the predictions
        loss = None
        if targets is not None:
            # targets equal to -100 (padding) are ignored by cross_entropy
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )

        if return_hidden:
            return logits, loss, hidden
        return logits, loss
