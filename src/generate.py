import time
import torch
import torch.nn.functional as F
from model import MusicTransformer, ModelConfig
from tokenizer import event_to_tokens

"""
Plain autoregressive decoding with temperature, top-k sampling, and timing.

This is the baseline decoder: one target-model forward pass per new token.
Speculative decoding and Medusa are compared against this.

Design notes
  - logits_to_probs() is separate from the sampling step on purpose: speculative
    decoding needs the exact same "logits -> probabilities" rule for both the
    draft and the target model.
  - No KV cache is used (the model recomputes the whole prefix every step).
    The same rule applies to every method, so comparisons stay fair.
"""

def sync(device):
    # GPU work is asynchronous, need to wait for it to finish before reading the clock
    device = str(device)
    if "cuda" in device:
        torch.cuda.synchronize()
    elif "mps" in device:
        torch.mps.synchronize()

PAD_MULTIPLE = 32

def forward_padded(model, tokens, return_hidden=False):
    """
    Pad every input on the right with filler tokens up to the next multiple of PAD_MULTIPLE, run the model,
    and keep the real positions.

    Apple's MPS backend had a one-off setup cost every time it see a new input shape, which matters
    a lot for decoding because it feeds a sequence that's one token longer at every step. This
    massively impacts our timing, so if we feed padded versions, a lot of that setup is eliminated
    without much increase to computation. This is fair as it's used by all 3 methods (speculative
    decoding and medusa send slightly longer inputs due to proposals so may get up to PAD_MULTIPLE - 1
    extra filler tokens but again that will make negligible difference to inference speed).
    """
    # current sequence length
    T = tokens.size(1)

    # round T up to next multiple of PAD_MULTIPLE
    padded_len = min(-(-T // PAD_MULTIPLE) * PAD_MULTIPLE, model.cfg.block_size)

    # append zero filler tokens on the right if extra padding is needed
    if padded_len > T:
        filler = torch.zeros(1, padded_len - T, dtype=torch.long, device=tokens.device)
        tokens = torch.cat([tokens, filler], dim=1)

    # run model forward pass; out[0] holds logits and out[2] holds hidden states when requested
    out = model(tokens, return_hidden=return_hidden)

    # slice back to :T to drop outputs corresponding to right-padded filler positions
    if return_hidden:
        return out[0][:, :T], out[2][:, :T]
    return out[0][:, :T]

@torch.no_grad()
def warm_up(model):
    # run the model once at every input shape that forward_padded() can produce, so no timed run pays the one-off setup cost of a new shape on MPS (only takes a few seconds)
    # call once per model before any timed run
    device = next(model.parameters()).device
    block = model.cfg.block_size

    # collect all padded bucket lengths from PAD_MULTIPLE up to block_size
    lengths = list(range(PAD_MULTIPLE, block + 1, PAD_MULTIPLE))
    if not lengths or lengths[-1] != block:
        lengths.append(block)

    # execute one pass per bucket size using sample token IDs in range [3, 10)
    for n in lengths:
        forward_padded(model, torch.randint(3, 10, (1, n), device=device))

    # wait until all warm-up work on the device has been completed
    sync(device)

def load_model(path, device):
    # load a checkpoint as a frozen model (eval mode, no gradients)
    # map tensors directly to the target device while loading
    ckpt = torch.load(path, map_location=device)
    # rebuild architecture from saved config and restore learned weights
    model = MusicTransformer(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    # switch to inference mode (disables dropout) and freeze all weights
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # flip token_to_id mappings so decoded IDs can be mapped back to token strings
    token_to_id = ckpt["token_to_id"]
    id_to_token = {i: t for t, i in token_to_id.items()}
    return model, token_to_id, id_to_token

def logits_to_probs(logits, temperature=1.0, top_k=None, banned_ids=()):
    """
    Turn raw model scores (logits) into a probability distribution
        banned_ids      tokens that must never be generated (PAD, BOS)
        temperature     <1 = safer / more repetitive, >1 = more random, 0 = always pick the best
        top_k           keep only the k highest-scoring tokens, drop the rest
    """
    # clone to avoid changing logit tensor in place
    logits = logits.clone()

    # mask banned token ids to -inf so they're assigned 0 probability
    for i in banned_ids:
        logits[..., i] = float("-inf")

    if temperature == 0:
        # greedy so all probability on the single best token (this is deterministic)
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        return probs

    # scale logits by temperature before filtering and normalizing
    logits = logits / temperature

    # keep only the top k highest logits (rest are set to -inf)
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth_best = torch.topk(logits, k).values[..., -1:]   # score of the k-th best token
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    # convert final scores into probabililities that sum to 1
    return F.softmax(logits, dim=-1)

def make_prompt(events, token_to_id, n_events):
    # BOS followed by the first n_events events of a real tune (used as a seed)
    prompt = [token_to_id["BOS"]]
    for event in events[:n_events]:
        prompt.extend(event_to_tokens(event, token_to_id))
    return prompt

@torch.no_grad()
def generate(model, prompt_ids, token_to_id, max_new_tokens=500,
             temperature=1.0, top_k=None, seed=0):
    # generate one sequence, one token per target-model forward pass.
    device = next(model.parameters()).device
    eos_id = token_to_id["EOS"]
    # prevent generating padding or start-of-sequence markers mid-generation
    banned = [token_to_id["PAD"], token_to_id["BOS"]]
    max_len = model.cfg.block_size      # model was trained on sequences up to this length

    # sampling runs on the CPU, many tiny GPU ops (softmax, top-k, multinomial) are slow on MPS/CUDA
    # separate random generator so a given seed always gives the same output
    rng = torch.Generator()
    rng.manual_seed(seed)

    # batch of 1 sequence, shape (1, prompt_length)
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    n_new = 0
    n_passes = 0
    time_to_first_token = None
    hit_eos = False

    # flush pending device work before starting wall-clock timer
    sync(device)
    start = time.perf_counter()

    # stop if context window is full, token budget is reached, or EOS is emitted
    while tokens.size(1) < max_len and n_new < max_new_tokens:
        # one full forward pass
        logits = forward_padded(model, tokens)
        n_passes += 1

        # score next token from the final position in the sequence (index -1)
        probs = logits_to_probs(logits[0, -1].cpu(), temperature, top_k, banned)
        next_id = torch.multinomial(probs, 1, generator=rng)

        # append sampled token to sequence along the time/token dimension (dim=1)
        tokens = torch.cat([tokens, next_id.view(1, 1).to(device)], dim=1)
        n_new += 1

        # measure latency until the first token is produced (after device sync)
        if time_to_first_token is None:
            sync(device)
            time_to_first_token = time.perf_counter() - start

        if next_id.item() == eos_id:
            hit_eos = True
            break

    # wait for final device operations to finish before measuring total elapsed time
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
    from train import pick_device
    from tokenizer import decode_tune

    MODEL_PATH = "baseline.pt"
    TEMPERATURE = 0.8
    TOP_K = 10
    SEED = 0

    device = pick_device()
    model, token_to_id, id_to_token = load_model(MODEL_PATH, device)

    # run warm up iterations so setup doesn't inflate benchmark timing
    warm_up(model)
    ids, stats = generate(model, [token_to_id["BOS"]], token_to_id,
                          temperature=TEMPERATURE, top_k=TOP_K, seed=SEED)

    print("Stats:", stats)
    print("First 40 tokens:", [id_to_token[i] for i in ids[:40]])
    try:
        events = decode_tune(ids, id_to_token)
        print(f"Decoded into {len(events)} events")
    except Exception as e:
        print("Could not decode (invalid sequence):", e)