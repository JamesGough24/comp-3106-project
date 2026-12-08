import time
import torch
from generate import sync, logits_to_probs, load_model, warm_up, forward_padded

"""
Speculative decoding: a small draft model proposes tokens, the big target model
checks them all in one forward pass, and rejection sampling keeps the output
distribution exactly equal to the target's (thus the process is lossless).

One round:
    1.  Draft proposes `gamma` tokens, one by one (cheap), remembering its probabilities q_i.
    2.  Target runs once on prefix + proposals and gives its own probabilities p_0 .. p_gamma.
    3.  For each proposal x_i in order: accept with probability min(1, p_i(x_i) / q_i(x_i)).
        At the first rejection, sample a replacement from the "leftover" distribution
        normalize(max(p_i - q_i, 0)) and stop. If every proposal is accepted, sample one
        bonus token from p_gamma.

Every round yields between 1 and gamma + 1 new tokens for a single target pass.

Both models use the same logits_to_probs rule (temperature, top-k, banned tokens),
which is what makes the result equal in distribution to plain generate().
"""

def _sample(probs, rng):
    # sample a single token index as a Python int from probability vector `probs`
    return torch.multinomial(probs, 1, generator=rng).item()

def verify_proposals(proposals, q_probs, p_probs, rng):
    """
    Rejection-sampling check, shared by speculative decoding and Medusa.

        proposals  the g proposed token ids
        q_probs    the distribution each proposal was sampled from (g of them)
        p_probs    the target's distributions at those positions (g + 1 of them)
    
    Returns (new_tokens, n_accepted) which are the accepted proposals plus ONE extra token
    (a replacement at the first rejection, or a bonus token if all were accepted).

    The result is distributed exactly as if sampled one token at a time from p_probs.
    """
    new_tokens, n_accepted = [], 0

    for i, tok in enumerate(proposals):
        # target distribution p and draft distribution q at step i
        p, q = p_probs[i], q_probs[i]
        u = torch.rand(1, generator=rng).item()

        # accept with probability min(1, p[tok] / q[tok])
        if u < min(1.0, (p[tok] / q[tok]).item()):
            new_tokens.append(tok)
            n_accepted += 1
        else:
            # first mismatch: sample from excess target probability max(0, p - q)
            leftover = torch.clamp(p - q, min=0)
            total = leftover.sum()
            # guard against float edge case
            leftover = leftover / total if total > 0 else p
            new_tokens.append(_sample(leftover, rng))
            # discard later draft tokens since sequence diverged at step i
            break
    else:
        # all g proposals are accepted, so draw one bonus token from p_probs[g]
        new_tokens.append(_sample(p_probs[len(proposals)], rng))
    return new_tokens, n_accepted

@torch.no_grad()
def speculative_generate(target, draft, prompt_ids, token_to_id, gamma=5, max_new_tokens=500,
                         temperature=1.0, top_k=None, seed=0):
    # returns same stats keys as generate(), plus acceptance numbers
    device = next(target.parameters()).device
    eos_id = token_to_id["EOS"]
    banned = [token_to_id["PAD"], token_to_id["BOS"]]
    # maximum context length supported by target model
    max_len = target.cfg.block_size

    # sampling happens on the CPU
    rng = torch.Generator()
    rng.manual_seed(seed)

    tokens = list(prompt_ids)
    n_new = 0
    target_passes = draft_passes = 0
    proposed_total = accepted_total = 0
    time_to_first_token = None
    hit_eos = False

    def probs_of(model, seq_tensor):
        # run padded forward pass and return sequence logits of shape [sequence_length, vocab]
        return forward_padded(model, seq_tensor)[0]

    sync(device)
    start = time.perf_counter()

    while len(tokens) < max_len and n_new < max_new_tokens and not hit_eos:
        # never let prefix + proposals exceed the context window, or overshoot the token budget
        # keep -1 headroom so there is always room for at least one bonus/replacement token
        g = min(gamma, max_len - len(tokens) - 1, max_new_tokens - n_new - 1)
        g = max(g, 0)

        # 1. draft proposes g tokens
        proposals, q_probs = [], []
        seq = list(tokens)
        for _ in range(g):
            x = torch.tensor([seq], dtype=torch.long, device=device)
            # draft predicts next token from the last position (-1) of current sequence
            q = logits_to_probs(probs_of(draft, x)[-1].cpu(), temperature, top_k, banned)
            draft_passes += 1
            tok = _sample(q, rng)
            proposals.append(tok)
            q_probs.append(q)
            # feed proposed token into next draft step
            seq.append(tok)

        # 2. target scores everything in one pass
        x = torch.tensor([seq], dtype=torch.long, device=device)
        # slice starting at len(tokens) - 1 to get (g + 1) distributions:
        # index 0 predicts proposal 0, ..., index g-1 predicts proposal g-1, index g is bonus
        target_logits = probs_of(target, x)[len(tokens) - 1:].cpu()
        target_passes += 1
        # row i predicts the token that follows prefix + i proposals
        p_probs = list(logits_to_probs(target_logits, temperature, top_k, banned))

        # 3. accept/reject
        new_tokens, n_accepted = verify_proposals(proposals, q_probs, p_probs, rng)

        proposed_total += g
        accepted_total += n_accepted

        # keep tokens only up to EOS / budget
        for t in new_tokens:
            tokens.append(t)
            n_new += 1
            if t == eos_id:
                hit_eos = True
                break
            if n_new >= max_new_tokens:
                break

        # record time to first generated token once the initial batch of tokens arrives
        if time_to_first_token is None:
            sync(device)
            time_to_first_token = time.perf_counter() - start

    sync(device)
    total_time = time.perf_counter() - start

    stats = {
        "n_new_tokens": n_new,
        "time_to_first_token": time_to_first_token,
        "total_time": total_time,
        "time_per_token": total_time / max(n_new, 1),
        "target_forward_passes": target_passes,
        "draft_forward_passes": draft_passes,
        "proposed_tokens": proposed_total,
        "accepted_tokens": accepted_total,
        "acceptance_rate": accepted_total / max(proposed_total, 1),
        "tokens_per_target_pass": n_new / max(target_passes, 1),
        "hit_eos": hit_eos,
    }
    return tokens, stats

if __name__ == "__main__":
    from train import pick_device
    from generate import generate

    TARGET_PATH = "baseline.pt"
    DRAFT_PATH = "draft.pt"
    GAMMA = 5
    TEMPERATURE = 0.8
    TOP_K = 10
    N_SAMPLES = 10

    device = pick_device()
    target, token_to_id, id_to_token = load_model(TARGET_PATH, device)
    draft, _, _ = load_model(DRAFT_PATH, device)
    prompt = [token_to_id["BOS"]]

    # warm up every sequence length so first-visit GPU setup is not timed
    print("Warming up...")
    warm_up(target)
    warm_up(draft)

    base_t = spec_t = base_n = spec_n = passes = acc = prop = 0
    for i in range(N_SAMPLES):
        # run baseline and speculative decoding with matching seeds for paired comparison
        _, b = generate(target, prompt, token_to_id, 511, TEMPERATURE, TOP_K, seed=i)
        _, s = speculative_generate(target, draft, prompt, token_to_id, GAMMA, 511, TEMPERATURE, TOP_K, seed=i)
        base_t += b["total_time"]; base_n += b["n_new_tokens"]
        spec_t += s["total_time"]; spec_n += s["n_new_tokens"]
        passes += s["target_forward_passes"]; acc += s["accepted_tokens"]; prop += s["proposed_tokens"]

    print(f"baseline    : {1000 * base_t / base_n:.2f} ms/token")
    print(f"speculative : {1000 * spec_t / spec_n:.2f} ms/token  (gamma={GAMMA})")
    print(f"speedup     : {(base_t / base_n) / (spec_t / spec_n):.2f}x")
    print(f"acceptance  : {acc / prop:.1%}   tokens per target pass: {spec_n / passes:.2f}")