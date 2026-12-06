import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from generate import sync, logits_to_probs, load_model, warm_up
from speculative import verify_proposals, _sample

"""
Medusa decoding: extra prediction heads on the FROZEN target model.

Instead of a separate draft model, K small heads read the target's own final hidden
state at the last position and each guess one token further ahead:
    base lm_head  -> token at t+1   (the model's normal output)
    head 1        -> token at t+2
    head 2        -> token at t+3   ...
The guesses are verified by the target in the next forward pass, using the same
rejection-sampling check as speculative decoding (so output stays equal in distribution
to plain generate()). One target pass per round, no draft model, no extra passes.

Simplification: each head proposes ONE token (a single chain of guesses), not a tree of
alternatives. Tree verification needs a custom attention mask inside the model; the chain
keeps the comparison with speculative decoding as controlled as possible.

Round structure (this is the part that differs from speculative decoding):
  pass input  = accepted tokens + K proposals made at the END of the previous round
  verify      = rejection sampling on the proposals (gives m accepted + 1 extra token e)
  next guesses = heads applied to the hidden state at the last accepted position,
                 which predict the tokens that follow e
"""

# --------------------------------------------------------------------------
# The heads
# --------------------------------------------------------------------------

class MedusaHeads(nn.Module):
    """
    K heads. Head k: hidden -> (optional residual layer) -> vocabulary logits.
    Every head starts as a copy of the target's own lm_head (a sensible starting guess
    for "next token"), and the residual layer starts as the identity, so training only
    has to learn how to look further ahead.
    """

    def __init__(self, n_embd, vocab_size, n_heads, res_block=True, lm_head_weight=None):
        super().__init__()
        self.n_heads = n_heads
        self.res_block = res_block
        self.res = nn.ModuleList([nn.Linear(n_embd, n_embd) for _ in range(n_heads)]) if res_block else None
        self.out = nn.ModuleList([nn.Linear(n_embd, vocab_size, bias=False) for _ in range(n_heads)])
        for k in range(n_heads):
            if res_block:
                nn.init.zeros_(self.res[k].weight)
                nn.init.zeros_(self.res[k].bias)
            if lm_head_weight is not None:
                with torch.no_grad():
                    self.out[k].weight.copy_(lm_head_weight)

    def forward(self, hidden):
        """hidden [..., n_embd] -> list of K logit tensors [..., vocab] (head 1 first)."""
        outputs = []
        for k in range(self.n_heads):
            h = hidden + F.silu(self.res[k](hidden)) if self.res_block else hidden
            outputs.append(self.out[k](h))
        return outputs

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def head_stats(logits_list, Y):
    """
    Per-head (nll_sum, n_tokens, n_correct). Y holds the NEXT-token targets (-100 = ignore).
    A head k reading position i must predict the token k steps beyond the usual next token,
    which is Y[:, i + k].
    """
    stats = []
    T = Y.size(1)
    for k, logits in enumerate(logits_list, start=1):
        if k >= T:
            stats.append((logits.sum() * 0, 0, 0))
            continue
        target = Y[:, k:]
        pred = logits[:, :T - k]
        nll = F.cross_entropy(pred.reshape(-1, pred.size(-1)), target.reshape(-1),
                              ignore_index=-100, reduction="sum")
        keep = target != -100
        correct = ((pred.argmax(-1) == target) & keep).sum().item()
        stats.append((nll, keep.sum().item(), correct))
    return stats


def load_medusa(path, device):
    """Load a trained set of heads (frozen) together with its target model."""
    ckpt = torch.load(path, map_location=device)
    target, token_to_id, id_to_token = load_model(ckpt["target_path"], device)
    heads = MedusaHeads(target.cfg.n_embd, target.cfg.vocab_size, ckpt["n_heads"], ckpt["res_block"])
    heads.load_state_dict(ckpt["heads_state"])
    heads.to(device).eval()
    for p in heads.parameters():
        p.requires_grad = False
    return target, heads, token_to_id, id_to_token


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------

@torch.no_grad()
def medusa_generate(target, heads, prompt_ids, token_to_id, gamma=5, max_new_tokens=500,
                    temperature=1.0, top_k=None, seed=0):
    """Returns (token_ids, stats). Same stats keys as speculative_generate()."""
    device = next(target.parameters()).device
    eos_id = token_to_id["EOS"]
    banned = [token_to_id["PAD"], token_to_id["BOS"]]
    max_len = target.cfg.block_size
    n_heads = min(gamma, heads.n_heads)

    rng = torch.Generator()
    rng.manual_seed(seed)

    tokens = list(prompt_ids)
    proposals, q_probs = [], []          # guesses made at the end of the previous round
    n_new = target_passes = proposed_total = accepted_total = 0
    time_to_first_token = None
    hit_eos = False

    sync(device)
    start = time.perf_counter()

    while len(tokens) < max_len and n_new < max_new_tokens and not hit_eos:
        L = len(tokens)
        g = max(min(len(proposals), max_len - L - 1, max_new_tokens - n_new - 1), 0)

        # ---- one target pass over accepted tokens + proposals ----
        x = torch.tensor([tokens + proposals[:g]], dtype=torch.long, device=device)
        logits, _, hidden = target(x, return_hidden=True)
        target_passes += 1
        p_probs = list(logits_to_probs(logits[0, L - 1:].cpu(), temperature, top_k, banned))

        # ---- verify (identical rule to speculative decoding) ----
        new_tokens, n_accepted = verify_proposals(proposals[:g], q_probs[:g], p_probs, rng)
        proposed_total += g
        accepted_total += n_accepted

        for t in new_tokens:
            tokens.append(t)
            n_new += 1
            if t == eos_id:
                hit_eos = True
                break
            if n_new >= max_new_tokens:
                break

        if time_to_first_token is None:
            sync(device)
            time_to_first_token = time.perf_counter() - start

        # ---- new guesses for the tokens that follow the last new token ----
        proposals, q_probs = [], []
        if not hit_eos and n_new < max_new_tokens and len(tokens) < max_len:
            last_accepted_position = L - 1 + n_accepted
            head_logits = torch.stack(heads(hidden[0, last_accepted_position])[:n_heads]).cpu()
            q_probs = list(logits_to_probs(head_logits, temperature, top_k, banned))
            proposals = [_sample(q, rng) for q in q_probs]

    sync(device)
    total_time = time.perf_counter() - start

    stats = {
        "n_new_tokens": n_new,
        "time_to_first_token": time_to_first_token,
        "total_time": total_time,
        "time_per_token": total_time / max(n_new, 1),
        "target_forward_passes": target_passes,
        "draft_forward_passes": 0,
        "proposed_tokens": proposed_total,
        "accepted_tokens": accepted_total,
        "acceptance_rate": accepted_total / max(proposed_total, 1),
        "tokens_per_target_pass": n_new / max(target_passes, 1),
        "hit_eos": hit_eos,
    }
    return tokens, stats


if __name__ == "__main__":
    # quick comparison; edit these values instead of using command-line options
    from train import pick_device
    from generate import generate

    MEDUSA_PATH = "medusa.pt"
    GAMMA = 5
    TEMPERATURE = 0.8
    TOP_K = 10
    N_SAMPLES = 10

    device = pick_device()
    target, heads, token_to_id, id_to_token = load_medusa(MEDUSA_PATH, device)
    prompt = [token_to_id["BOS"]]

    print("Warming up...")
    warm_up(target)

    base_t = med_t = base_n = med_n = passes = acc = prop = 0
    for i in range(N_SAMPLES):
        _, b = generate(target, prompt, token_to_id, 511, TEMPERATURE, TOP_K, seed=i)
        _, m = medusa_generate(target, heads, prompt, token_to_id, GAMMA, 511, TEMPERATURE, TOP_K, seed=i)
        base_t += b["total_time"]; base_n += b["n_new_tokens"]
        med_t += m["total_time"]; med_n += m["n_new_tokens"]
        passes += m["target_forward_passes"]; acc += m["accepted_tokens"]; prop += m["proposed_tokens"]

    print(f"baseline : {1000 * base_t / base_n:.2f} ms/token")
    print(f"medusa   : {1000 * med_t / med_n:.2f} ms/token  (gamma={GAMMA}, {heads.n_heads} heads)")
    print(f"speedup  : {(base_t / base_n) / (med_t / med_n):.2f}x")
    print(f"acceptance: {acc / prop:.1%}   tokens per target pass: {med_n / passes:.2f}")