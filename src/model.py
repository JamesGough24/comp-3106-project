from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Decoder-only transformer for symbolic music token sequences.

This is the frozen "target" model that both speculative decoding and Medusa
are built on, so it is written to expose what those methods need:
  - a normal forward pass that returns logits at every position (used for
    parallel verification of draft tokens)
  - optional access to the final hidden states (the input Medusa heads read).
"""

@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        # query, key, value layers
        self.q = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.k = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.v = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape  # batch, tokens, numbers per token
        head_size = C // self.n_head

        # split the 256 numbers into n_head groups, one group per head
        q = self.q(x).view(B, T, self.n_head, head_size).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, head_size).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, head_size).transpose(1, 2)

        # is_causal=True: each position can only look at earlier positions
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.attn_drop if self.training else 0.0,
        )

        # glue the heads back together
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # residual connection
        x = x + self.mlp(self.ln2(x))   # residual connection
        return x


class MusicTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # token id -> numbers
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)   # position -> numbers
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, return_hidden=False):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} exceeds block_size {self.cfg.block_size}"

        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        hidden = self.ln_f(x)
        logits = self.lm_head(hidden)

        loss = None
        if targets is not None:
            # targets equal to -100 (padding) are ignored by cross_entropy
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )

        if return_hidden:
            return logits, loss, hidden
        return logits, loss
