from collections import Counter
import torch
from model import ModelConfig, MusicTransformer
from generate import generate, forward_padded
from speculative import speculative_generate
from medusa import MedusaHeads, medusa_generate, head_stats

"""
Checks that the fast decoders do not change what the model generates.
Uses small random models, so it needs no data or checkpoints (about 2 minutes).

    1.  Padded forward pass == plain forward pass (padding on the right cannot change earlier outputs).
    2.  Greedy decoding (temperature 0): speculative and Medusa output is identical to the baseline's.
    3.  Sampling: the distribution of the first generated tokens matches the baseline's
    4.  Medusa heads are trained against the right future token (head k reads position i, predicts token i+1+k).
"""

VOCAB = 14
TOKEN_TO_ID = {"PAD": 0, "BOS": 1, "EOS": 2, **{f"T{i}": i for i in range(3, VOCAB)}}
PROMPT = [TOKEN_TO_ID["BOS"]]

def make_model(seed, n_layer, n_embd, sharpness=6.0, block_size=64):
    ##small random target/draft model, no training needed
    torch.manual_seed(seed)
    model = MusicTransformer(ModelConfig(vocab_size=VOCAB, block_size=block_size, n_layer=n_layer,
                                         n_head=2, n_embd=n_embd, dropout=0.0))
    with torch.no_grad():
        # scale up the logits so the model is confident and greedy argmax has no near-ties
        model.lm_head.weight *= sharpness
    return model.eval()

def make_heads(target, n_heads, seed):
    # random Medusa heads that disagree with the target, so many guesses get rejected
    torch.manual_seed(seed)
    heads = MedusaHeads(target.cfg.n_embd, VOCAB, n_heads, res_block=True)
    with torch.no_grad():
        for out in heads.out:
            out.weight *= 6.0
        for res in heads.res:
            res.weight.normal_(0, 0.5)
    return heads.eval()

def distance(a, b):
    # total variation distance between two sets of samples (0 = same distribution, 1 = disjoint)
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))

def first_two_tokens(run, n_samples, seed_offset):
    # histogram of the first two generated tokens over many seeds
    return Counter(tuple(run(seed_offset + i)[0][1:3]) for i in range(n_samples))

def main():
    # target is bigger than the draft, like in the real project
    target = make_model(0, n_layer=3, n_embd=32)
    draft = make_model(1, n_layer=1, n_embd=16)
    heads = make_heads(target, n_heads=5, seed=1)

    # 1. padding
    for length in (1, 31, 32, 33, 50, 64):
        x = torch.randint(3, VOCAB, (1, length))
        with torch.no_grad():
            # padding on the right must not change earlier outputs
            assert torch.allclose(forward_padded(target, x), target(x)[0], atol=1e-5), length
    print("1. padded == unpadded forward pass  OK")

    # 2. greedy equality
    for gamma in (1, 5):
        for seed in range(5):
            base, _ = generate(target, PROMPT, TOKEN_TO_ID, 40, temperature=0, seed=seed)
            spec, _ = speculative_generate(target, draft, PROMPT, TOKEN_TO_ID, gamma, 40, temperature=0, seed=seed)
            med, _ = medusa_generate(target, heads, PROMPT, TOKEN_TO_ID, gamma, 40, temperature=0, seed=seed)
            # with temperature 0 all three decoders must produce the exact same tokens
            assert base == spec == med, (gamma, seed)
    print("2. greedy: speculative and Medusa output == baseline output  OK")

    # 3. sampling distribution
    # number of sampled runs per method
    n = 3000
    base = lambda s: generate(target, PROMPT, TOKEN_TO_ID, 2, 1.0, 8, seed=s)
    spec = lambda s: speculative_generate(target, draft, PROMPT, TOKEN_TO_ID, 4, 2, 1.0, 8, seed=s)
    med = lambda s: medusa_generate(target, heads, PROMPT, TOKEN_TO_ID, 4, 2, 1.0, 8, seed=s)
    base_a, base_b = first_two_tokens(base, n, 0), first_two_tokens(base, n, 100000)
    # noise floor (two independent baseline runs also differ a little by chance)
    floor = distance(base_a, base_b)
    d_spec = distance(base_a, first_two_tokens(spec, n, 200000))
    d_med = distance(base_a, first_two_tokens(med, n, 300000))
    # the draft model alone must be clearly different, otherwise the test could not detect anything
    d_wrong = distance(base_a, first_two_tokens(lambda s: generate(draft, PROMPT, TOKEN_TO_ID, 2, 1.0, 8, seed=s), n, 400000))
    print(f"3. distance to baseline: baseline {floor:.3f} | speculative {d_spec:.3f} | Medusa {d_med:.3f} "
          f"| (control: draft alone {d_wrong:.3f})")
    # fast decoders must stay at the noise floor and the control must be far above it
    assert d_spec < floor + 0.03 and d_med < floor + 0.03 and d_wrong > floor + 0.2

    # 4. Medusa head targets
    # a sequence where every token is known, so the right answer for each head is known
    seq = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
    Y = seq[:, 1:]
    # perfect logits, head k puts all its probability on the token k steps further ahead
    oracle = []
    for k in range(1, 4):
        logits = torch.zeros(1, Y.size(1), VOCAB)
        for i in range(Y.size(1) - k):
            logits[0, i, Y[0, i + k]] = 10.0
        oracle.append(logits)
    for k, (nll, count, correct) in enumerate(head_stats(oracle, Y), start=1):
        # head k has k fewer usable positions and must be 100% correct with ~0 loss
        assert count == Y.size(1) - k and correct == count and float(nll) / count < 0.01
    print("4. Medusa head targets aligned  OK")
    print("\nALL DECODER TESTS PASSED")

if __name__ == "__main__":
    main()
