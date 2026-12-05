import time

import torch
import torch.nn.functional as F

from model import MusicTransformer, ModelConfig
from tokenizer import event_to_tokens

"""
Plain autoregressive decoding with temperature / top-k sampling and timing.

This is the baseline decoder: one target-model forward pass per new token.
Speculative decoding and Medusa will be compared against this.

Design notes
  - logits_to_probs() is separate from the sampling step since speculative
    decoding needs the exact same "logits -> probabilities" rule for both the
    draft and the target model
  - No KV cache is used (the model recomputes the whole prefix every step)
"""

def sync(device):
    device = str(device)
    if "cuda" in device:
        torch.cuda.synchronize()
    elif "mps" in device:
        torch.mps.synchronize()

def load_model(path, device):
    # checkpoint loaded as frozen model, so eval mode, no gradients
    ckpt = torch.load(path, map_location=device)
    model = MusicTransformer(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    token_to_id = ckpt["token_to_id"]
    id_to_token = {i: t for t, i in token_to_id.items()}
    return model, token_to_id, id_to_token

def logits_to_probs(logits, temperature=1.0, top_k=None, banned_ids=()):
    """
    Turn raw model scores (logits) into a probability distribution.

    top_k  =>  keep only the k highest-scoring tokens, drop the rest
    banned_ids  =>  tokens that must never be generated (PAD, BOS)
    temperature <1 = safer / more repetitive, >1 = more random, 0 = always pick the best
    """
    logits = logits.clone()

    for i in banned_ids:
        logits[..., i] = float("-inf")

    if temperature == 0:
        # greedy, all probability on the single best token
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        return probs

    logits = logits / temperature

    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth_best = torch.topk(logits, k).values[..., -1:]   # score of the k-th best token
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    return F.softmax(logits, dim=-1)


def make_prompt(events, token_to_id, n_events):
    # BOS followed by the first n_events events of a real tune
    prompt = [token_to_id["BOS"]]
    for event in events[:n_events]:
        prompt.extend(event_to_tokens(event, token_to_id))
    return prompt


@torch.no_grad()
def generate(model, prompt_ids, token_to_id, max_new_tokens=500,
             temperature=1.0, top_k=None, seed=0):
    """
    Generate one sequence, one token per target-model forward pass.

    Returns (token_ids, stats)
    stats  =>  holds what the acceleration experiments need: 
        - time_to_first_token
        - total_time
        - time_per_token
        - target_forward_passes
    """
    device = next(model.parameters()).device
    eos_id = token_to_id["EOS"]
    banned = [token_to_id["PAD"], token_to_id["BOS"]]
    max_len = model.cfg.block_size      # model was trained on sequences up to this length

    # separate random generator so a given seed always gives the same output
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    n_new = 0
    n_passes = 0
    time_to_first_token = None
    hit_eos = False

    sync(device)
    start = time.perf_counter()

    while tokens.size(1) < max_len and n_new < max_new_tokens:
        logits, _ = model(tokens)                  # one full forward pass
        n_passes += 1

        probs = logits_to_probs(logits[0, -1], temperature, top_k, banned)
        next_id = torch.multinomial(probs, 1, generator=rng)

        tokens = torch.cat([tokens, next_id.view(1, 1)], dim=1)
        n_new += 1

        if time_to_first_token is None:
            sync(device)
            time_to_first_token = time.perf_counter() - start

        if next_id.item() == eos_id:
            hit_eos = True
            break

    sync(device)
    total_time = time.perf_counter() - start

    stats = {
        "n_new_tokens": n_new,
        "time_to_first_token": time_to_first_token,
        "total_time": total_time,
        "time_per_token": total_time / max(n_new, 1),
        "target_forward_passes": n_passes,
        "hit_eos": hit_eos,
    }
    return tokens[0].tolist(), stats


if __name__ == "__main__":
    ## CHANGE LATER JUST QUICK DEMO 
    ## edit these values instead of using command-line options
    from train import pick_device
    from tokenizer import decode_tune

    MODEL_PATH = "baseline.pt"
    TEMPERATURE = 1.0
    TOP_K = 10
    SEED = 0

    device = pick_device()
    model, token_to_id, id_to_token = load_model(MODEL_PATH, device)

    ids, stats = generate(model, [token_to_id["BOS"]], token_to_id,
                          temperature=TEMPERATURE, top_k=TOP_K, seed=SEED)

    print("Stats:", stats)
    print("First 40 tokens:", [id_to_token[i] for i in ids[:40]])
    try:
        events = decode_tune(ids, id_to_token)
        print(f"Decoded into {len(events)} events")
    except Exception as e:
        print("Could not decode (invalid sequence):", e)